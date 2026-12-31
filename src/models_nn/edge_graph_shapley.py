"""2B. Edge-Biased Graph Attention Transformer + Monte-Carlo Shapley credit.

The 10 players are nodes of a complete graph.  Every pair ``(i, j)`` carries
an edge feature vector (kills, assists, lane opponent, same team, 0..15m
proximity, self-loop).  Each attention layer biases attention logits with
``edge_bias(E_ij)`` and enriches messages with ``edge_value(E_ij)``.

Monte-Carlo Shapley: a coalition value ``v(S)`` is the model's P(Blue Win)
when only nodes in ``S`` are active (attention keys and team pooling are
masked).  With ``v(empty) = 0.5`` and ``M=32`` random permutations, the
estimator is exactly efficient per permutation::

    sum_i phi_i = P(Blue Win) - 0.5

so the average over permutations keeps this identity to floating precision.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .deep_vaep import _roc_auc, resolve_device, set_torch_seed

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


class _EdgeGraphAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, ff_mult: int = 2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.edge_bias = nn.Linear(self.d_model, self.n_heads)
        self.edge_value = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model * ff_mult, self.d_model),
        )
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

    def forward(
        self, x: torch.Tensor, edge_h: torch.Tensor, active_mask: torch.Tensor
    ) -> torch.Tensor:
        b, n, d = x.shape
        h = self.n_heads
        hd = self.head_dim
        qkv = self.qkv(x).reshape(b, n, 3, h, hd)
        q = qkv[:, :, 0]  # (B, N, H, Hd)
        k = qkv[:, :, 1]
        v = qkv[:, :, 2]
        attn_logits = torch.einsum("bihd,bjhd->bhij", q, k) * self.scale
        bias = self.edge_bias(edge_h).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn_logits = attn_logits + bias
        key_mask = active_mask[:, None, None, :]  # (B, 1, 1, N)
        attn_logits = attn_logits.masked_fill(~key_mask, -1.0e9)
        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.attn_drop(attn)
        edge_msg = self.edge_value(edge_h).reshape(b, n, n, h, hd).permute(0, 3, 1, 2, 4)
        v_h = v.permute(0, 2, 1, 3).unsqueeze(2)  # (B, H, 1, N_k, Hd)
        messages = v_h + edge_msg  # (B, H, N_q, N_k, Hd)
        out = torch.einsum("bhij,bhijd->bihd", attn, messages).reshape(b, n, d)
        out = self.out_proj(out)
        x = self.norm1(x + self.drop(out))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class EdgeBiasedGraphTransformer(nn.Module):
    """Graph attention transformer whose attention is biased by pair edges."""

    def __init__(
        self,
        n_features: int,
        n_champs: int,
        *,
        edge_dim: int = 7,
        n_roles: int = 5,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        role_dim: int = 8,
        champ_dim: int = 12,
        champ_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.edge_dim = int(edge_dim)
        self.n_champs = max(int(n_champs), 2)
        self.d_model = int(d_model)
        self.role_embedding = nn.Embedding(int(n_roles), int(role_dim))
        self.champ_embedding = nn.Embedding(self.n_champs, int(champ_dim))
        self.champ_dropout = nn.Dropout(float(champ_dropout))
        self.team_embedding = nn.Embedding(2, int(d_model))
        nn.init.normal_(self.champ_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.role_embedding.weight, mean=0.0, std=0.02)
        self.node_in = nn.Sequential(
            nn.Linear(int(n_features) + int(role_dim) + int(champ_dim), int(d_model)),
            nn.LayerNorm(int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), int(d_model)),
        )
        self.edge_net = nn.Sequential(
            nn.Linear(int(edge_dim), int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), int(d_model)),
        )
        self.in_norm = nn.LayerNorm(int(d_model))
        self.blocks = nn.ModuleList(
            [
                _EdgeGraphAttentionBlock(int(d_model), int(n_heads), float(dropout))
                for _ in range(int(n_layers))
            ]
        )
        self.out_norm = nn.LayerNorm(2 * int(d_model))
        self.head = nn.Sequential(
            nn.Linear(2 * int(d_model), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        role_ids: torch.Tensor,
        champ_ids: torch.Tensor,
        edge_feats: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        if n != 10:
            raise ValueError("EdgeBiasedGraphTransformer expects 10 players")
        device = x.device
        if active_mask is None:
            active = torch.ones((b, n), dtype=torch.bool, device=device)
        else:
            active = active_mask.to(dtype=torch.bool)
        x = torch.where(active.unsqueeze(-1), x, torch.zeros_like(x))
        role_emb = self.role_embedding(
            role_ids.clamp(0, self.role_embedding.num_embeddings - 1)
        )
        champ_emb = self.champ_dropout(
            self.champ_embedding(champ_ids.clamp(0, self.n_champs - 1))
        )
        node = torch.cat([x, role_emb, champ_emb], dim=-1)
        h = self.node_in(node)
        team_idx = torch.zeros((b, n), dtype=torch.long, device=device)
        team_idx[:, 5:] = 1
        h = h + self.team_embedding(team_idx)
        h = self.in_norm(h)
        h = torch.where(active.unsqueeze(-1), h, torch.zeros_like(h))
        edge_h = self.edge_net(edge_feats)
        for block in self.blocks:
            h = block(h, edge_h, active)
            h = torch.where(active.unsqueeze(-1), h, torch.zeros_like(h))
        active_f = active.to(dtype=h.dtype).unsqueeze(-1)
        blue_sum = (h[:, :5] * active_f[:, :5]).sum(dim=1)
        blue_cnt = active[:, :5].to(dtype=h.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
        red_sum = (h[:, 5:] * active_f[:, 5:]).sum(dim=1)
        red_cnt = active[:, 5:].to(dtype=h.dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
        blue_mean = blue_sum / blue_cnt
        red_mean = red_sum / red_cnt
        pooled = self.out_norm(torch.cat([blue_mean, red_mean], dim=-1))
        logits = self.head(pooled).squeeze(-1)
        # Empty coalition is exactly 0.5 in probability (logit 0).
        has_any = active.any(dim=1)
        logits = torch.where(has_any, logits, torch.zeros_like(logits))
        return logits


def _forward_logits(
    model: EdgeBiasedGraphTransformer,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    edge_feats: np.ndarray,
    active_mask: np.ndarray | None,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            sl = slice(start, start + int(batch_size))
            am = None
            if active_mask is not None:
                am = torch.as_tensor(active_mask[sl], dtype=torch.bool, device=device)
            logits = model(
                torch.as_tensor(x[sl], dtype=torch.float32, device=device),
                torch.as_tensor(role_ids[sl], dtype=torch.long, device=device),
                torch.as_tensor(champ_ids[sl], dtype=torch.long, device=device),
                torch.as_tensor(edge_feats[sl], dtype=torch.float32, device=device),
                am,
            )
            out[sl] = logits.detach().cpu().numpy()
    return out


def predict_edge_graph_probs(
    model: EdgeBiasedGraphTransformer,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    edge_feats: np.ndarray,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    logits = _forward_logits(model, x, role_ids, champ_ids, edge_feats, None, dev, batch_size)
    if was_training:
        model.train()
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))).astype(np.float32)


def monte_carlo_shapley(
    model: EdgeBiasedGraphTransformer,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    edge_feats: np.ndarray,
    *,
    m_permutations: int = 32,
    seed: int = 42,
    device: str | torch.device = "auto",
    chunk_matches: int = 32,
    max_coalition_batch: int = 8192,
    baseline_x: np.ndarray | None = None,
    baseline_champ_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Monte-Carlo Shapley values for 10 players (M random permutations).

    Two coalition value conventions are supported:

    * **masked** (``baseline_x is None``) -- inactive nodes are zeroed and
      excluded from attention keys / team pooling; ``v(empty) = 0.5``.
    * **role-baseline** (``baseline_x`` shape ``(5, F)`` per role or
      ``(10, F)`` per node, sampled/averaged from AFK-clean ``train``) --
      inactive slots are filled with the role baseline profile while all 10
      nodes remain in the graph; the first marginal telescopes from
      ``v(empty) = 0.5`` to ``v(full) = P(Blue Win)``.

    Returns ``shapley`` ``(N, 10)`` and ``win_prob`` ``(N,)`` (P(Blue Win)).
    Efficiency: ``shapley.sum(axis=1) == win_prob - 0.5`` exactly (up to fp32).
    """
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    x = np.asarray(x, dtype=np.float32)
    role_ids = np.asarray(role_ids, dtype=np.int64)
    champ_ids = np.asarray(champ_ids, dtype=np.int64)
    edge_feats = np.asarray(edge_feats, dtype=np.float32)
    n = x.shape[0]
    m_perm = int(m_permutations)
    if m_perm < 1:
        raise ValueError("m_permutations must be >= 1")
    use_baseline = baseline_x is not None
    base_x_arr = None
    base_champ_arr = None
    if use_baseline:
        base_x_arr = np.asarray(baseline_x, dtype=np.float32)
        if base_x_arr.shape[0] not in (5, 10) or base_x_arr.shape[-1] != x.shape[-1]:
            raise ValueError("baseline_x must have shape (5, F) or (10, F)")
        if baseline_champ_ids is not None:
            base_champ_arr = np.asarray(baseline_champ_ids, dtype=np.int64).reshape(-1)
        else:
            base_champ_arr = np.zeros(10, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    perms = [rng.permutation(10).astype(np.int64) for _ in range(m_perm)]
    masks = np.zeros((m_perm, 10, 10), dtype=bool)
    player_order = np.zeros((m_perm, 10), dtype=np.int64)
    for pi, perm in enumerate(perms):
        active = np.zeros(10, dtype=bool)
        for k in range(10):
            active[perm[k]] = True
            masks[pi, k] = active
            player_order[pi, k] = perm[k]
    k_steps = m_perm * 10
    masks_flat = masks.reshape(k_steps, 10)  # prefix k+1 for token index pi*10+k
    order_flat = player_order.reshape(k_steps)

    shapley = np.zeros((n, 10), dtype=np.float32)
    win_prob = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, int(chunk_matches)):
            end = min(start + int(chunk_matches), n)
            b = end - start
            x_c = torch.as_tensor(x[start:end], dtype=torch.float32, device=dev)
            r_c = torch.as_tensor(role_ids[start:end], dtype=torch.long, device=dev)
            c_c = torch.as_tensor(champ_ids[start:end], dtype=torch.long, device=dev)
            e_c = torch.as_tensor(edge_feats[start:end], dtype=torch.float32, device=dev)
            # Inactive slots for the role-baseline convention.
            if use_baseline:
                if base_x_arr.shape[0] == 5:
                    bx = torch.as_tensor(base_x_arr, dtype=torch.float32, device=dev)[r_c]
                else:
                    bx = torch.as_tensor(base_x_arr, dtype=torch.float32, device=dev)[
                        torch.arange(10, device=dev)
                    ].unsqueeze(0).expand(b, -1, -1)
                if base_champ_arr.shape[0] == 5:
                    bc_t = torch.as_tensor(base_champ_arr, dtype=torch.long, device=dev)
                    bc = bc_t[r_c]
                else:
                    bc_t = torch.as_tensor(base_champ_arr, dtype=torch.long, device=dev)
                    bc = bc_t[torch.arange(10, device=dev) % bc_t.shape[0]].unsqueeze(0).expand(b, -1)
            # Evaluate coalitions in sub-chunks to respect max_coalition_batch.
            step_chunk = max(1, int(max_coalition_batch) // max(b, 1))
            probs_steps = torch.zeros((b, k_steps), dtype=torch.float32, device=dev)
            for s0 in range(0, k_steps, step_chunk):
                s1 = min(s0 + step_chunk, k_steps)
                kk = s1 - s0
                x_rep = x_c[:, None].expand(b, kk, 10, x.shape[-1]).reshape(b * kk, 10, -1)
                r_rep = r_c[:, None].expand(b, kk, 10).reshape(b * kk, 10)
                c_rep = c_c[:, None].expand(b, kk, 10).reshape(b * kk, 10)
                e_rep = e_c[:, None].expand(b, kk, 10, 10, edge_feats.shape[-1]).reshape(
                    b * kk, 10, 10, -1
                )
                mask_b = torch.as_tensor(
                    masks_flat[s0:s1], dtype=torch.bool, device=dev
                )[None, :, :].expand(b, kk, 10)
                if use_baseline:
                    m_flat = mask_b.reshape(b * kk, 10, 1)
                    x_base = bx[:, None].expand(b, kk, 10, x.shape[-1]).reshape(b * kk, 10, -1)
                    c_base = bc[:, None].expand(b, kk, 10).reshape(b * kk, 10)
                    x_mix = torch.where(m_flat, x_rep, x_base)
                    c_mix = torch.where(mask_b.reshape(b * kk, 10), c_rep, c_base)
                    logits = model(x_mix, r_rep, c_mix, e_rep, None)
                else:
                    m_rep = mask_b.reshape(b * kk, 10)
                    logits = model(x_rep, r_rep, c_rep, e_rep, m_rep)
                probs_steps[:, s0:s1] = torch.sigmoid(logits).reshape(b, kk)
            probs = probs_steps.reshape(b, m_perm, 10)
            prev = torch.cat(
                [
                    torch.full((b, m_perm, 1), 0.5, dtype=probs.dtype, device=dev),
                    probs[:, :, :-1],
                ],
                dim=2,
            )
            marginal = probs - prev  # (b, M, 10)
            idx = torch.as_tensor(player_order, dtype=torch.long, device=dev)
            idx = idx.unsqueeze(0).expand(b, m_perm, 10).reshape(b, -1)
            flat_marg = (marginal / float(m_perm)).reshape(b, -1)
            shap_chunk = torch.zeros((b, 10), dtype=probs.dtype, device=dev)
            shap_chunk = shap_chunk.scatter_add(1, idx, flat_marg)
            shapley[start:end] = shap_chunk.cpu().numpy()
            full = probs[:, :, -1].mean(dim=1)
            win_prob[start:end] = full.cpu().numpy()
    if was_training:
        model.train()
    return {"shapley": shapley, "win_prob": win_prob}


def train_edge_graph_transformer(
    train_x: np.ndarray,
    train_role: np.ndarray,
    train_champ: np.ndarray,
    train_edge: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_role: np.ndarray,
    val_champ: np.ndarray,
    val_edge: np.ndarray,
    val_y: np.ndarray,
    *,
    n_champs: int,
    edge_dim: int | None = None,
    epochs: int = 12,
    batch_size: int = 64,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.1,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 3,
    device: str | torch.device = "auto",
    seed: int = 42,
    verbose: bool = True,
    progress: bool = True,
    max_batches_per_epoch: int | None = None,
) -> dict[str, Any]:
    set_torch_seed(seed)
    dev = resolve_device(device)
    edge_dim = int(edge_dim) if edge_dim is not None else int(train_edge.shape[-1])
    model = EdgeBiasedGraphTransformer(
        n_features=train_x.shape[-1],
        n_champs=n_champs,
        edge_dim=edge_dim,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tx = torch.as_tensor(train_x, dtype=torch.float32, device=dev)
    tr = torch.as_tensor(train_role, dtype=torch.long, device=dev)
    tc = torch.as_tensor(train_champ, dtype=torch.long, device=dev)
    te = torch.as_tensor(train_edge, dtype=torch.float32, device=dev)
    ty = torch.as_tensor(train_y, dtype=torch.float32, device=dev)
    vx = torch.as_tensor(val_x, dtype=torch.float32, device=dev)
    vr = torch.as_tensor(val_role, dtype=torch.long, device=dev)
    vc = torch.as_tensor(val_champ, dtype=torch.long, device=dev)
    ve = torch.as_tensor(val_edge, dtype=torch.float32, device=dev)

    n_train = len(train_x)
    rng = np.random.default_rng(int(seed))
    history: list[dict[str, Any]] = []
    best_auc = -np.inf
    best_state = None
    stale = 0
    t0 = time.time()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = rng.permutation(n_train)
        n_batches = int(math.ceil(n_train / float(batch_size)))
        if max_batches_per_epoch is not None:
            n_batches = min(n_batches, int(max_batches_per_epoch))
        batches = [order[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]
        iterator: Any = batches
        if progress and _tqdm is not None:
            iterator = _tqdm(
                batches, desc=f"EdgeGraphTransformer epoch {epoch}/{epochs}", leave=False
            )
        total_loss = 0.0
        n_seen = 0
        for idx in iterator:
            idx_t = torch.as_tensor(np.asarray(idx, dtype=int), dtype=torch.long, device=dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx[idx_t], tr[idx_t], tc[idx_t], te[idx_t])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, ty[idx_t])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(idx)
            n_seen += len(idx)

        model.eval()
        with torch.no_grad():
            val_logits = model(vx, vr, vc, ve).cpu().numpy()
        val_auc = _roc_auc(val_y, val_logits)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_seen, 1),
            "val_auc": None if not np.isfinite(val_auc) else float(val_auc),
            "seconds": float(time.time() - t0),
        }
        history.append(row)
        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if verbose:
            print(
                f"[edge_graph_transformer] epoch {epoch:02d}/{epochs} "
                f"loss={row['train_loss']:.4f} val_auc={val_auc:.4f} ({row['seconds']:.1f}s)"
            )
        if stale >= int(patience) and epoch >= 2:
            if verbose:
                print(f"[edge_graph_transformer] early stop at epoch {epoch} (patience={patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "model": model,
        "history": history,
        "best_val_auc": float(best_auc) if np.isfinite(best_auc) else None,
        "train_seconds": float(time.time() - t0),
        "config": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "edge_dim": edge_dim,
            "dropout": float(dropout),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "patience": int(patience),
            "seed": int(seed),
        },
    }
