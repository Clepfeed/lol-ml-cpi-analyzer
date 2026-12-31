"""2A. Permutation-invariant Set-Transformer with Leave-One-Out CF masking.

Architecture per layer:

1. **Intra-Team Self-Attention** -- 5 blue players attend to blue teammates and
   5 red players attend to red teammates (teams processed independently).
2. **Cross-Team Attention** -- every blue player attends to the 5 red players
   and vice versa.

Team pooling is a mean over the 5 team members, so predictions are invariant
to permutations of players inside each team.

Counterfactual masking: for each player ``i`` we replace their flat feature
vector (and champion embedding) with ``K=20`` sampled same-role players from
``train`` and report own-team impacts:
``cf_prob_impact = sign_i * (P(actual) - mean_k P(replaced_i))`` and the logit
analogue.  ``sign_i = +1`` for blue, ``-1`` for red.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .deep_vaep import _roc_auc, resolve_device, set_torch_seed

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


class _IntraTeamBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, ff_mult: int = 2) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, 5, d) with team axis 0=blue, 1=red
        b, teams, players, d = x.shape
        flat = x.reshape(b * teams, players, d)
        attn_out, _ = self.attn(flat, flat, flat, need_weights=False)
        flat = self.norm1(flat + self.drop(attn_out))
        flat = self.norm2(flat + self.drop(self.ff(flat)))
        return flat.reshape(b, teams, players, d)


class _CrossTeamBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, ff_mult: int = 2) -> None:
        super().__init__()
        self.attn_blue_q = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_red_q = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, teams, players, d = x.shape
        blue = x[:, 0]  # (B, 5, d)
        red = x[:, 1]
        out_blue, _ = self.attn_blue_q(blue, red, red, need_weights=False)
        out_red, _ = self.attn_red_q(red, blue, blue, need_weights=False)
        out = torch.stack([out_blue, out_red], dim=1)
        x = self.norm1(x + self.drop(out))
        flat = x.reshape(b * teams, players, d)
        flat = self.norm2(flat + self.drop(self.ff(flat)))
        return flat.reshape(b, teams, players, d)


class SetTransformerCF(nn.Module):
    """Permutation-invariant intra/cross-team Set-Transformer for Blue win."""

    def __init__(
        self,
        n_features: int,
        n_champs: int,
        *,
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
        self.in_norm = nn.LayerNorm(int(d_model))
        self.blocks = nn.ModuleList()
        for _ in range(int(n_layers)):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "intra": _IntraTeamBlock(
                            int(d_model), int(n_heads), float(dropout)
                        ),
                        "cross": _CrossTeamBlock(
                            int(d_model), int(n_heads), float(dropout)
                        ),
                    }
                )
            )
        self.out_norm = nn.LayerNorm(3 * int(d_model))
        self.head = nn.Sequential(
            nn.Linear(3 * int(d_model), int(d_model)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_model), 1),
        )

    def forward(
        self, x: torch.Tensor, role_ids: torch.Tensor, champ_ids: torch.Tensor
    ) -> torch.Tensor:
        b, players, _ = x.shape
        if players != 10:
            raise ValueError("SetTransformerCF expects exactly 10 players")
        role_emb = self.role_embedding(role_ids.clamp(0, self.role_embedding.num_embeddings - 1))
        champ_emb = self.champ_dropout(
            self.champ_embedding(champ_ids.clamp(0, self.n_champs - 1))
        )
        node = torch.cat([x, role_emb, champ_emb], dim=-1)
        h = self.node_in(node)
        team_idx = torch.zeros((b, players), dtype=torch.long, device=x.device)
        team_idx[:, 5:] = 1
        h = h + self.team_embedding(team_idx)
        h = self.in_norm(h)
        h = h.reshape(b, 2, 5, self.d_model)
        for block in self.blocks:
            h = block["intra"](h)
            h = block["cross"](h)
        blue = h[:, 0].mean(dim=1)
        red = h[:, 1].mean(dim=1)
        pooled = torch.cat([blue, red, blue - red], dim=-1)
        pooled = self.out_norm(pooled)
        return self.head(pooled).squeeze(-1)


def _forward_logits(
    model: SetTransformerCF,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            sl = slice(start, start + int(batch_size))
            xt = torch.as_tensor(x[sl], dtype=torch.float32, device=device)
            rt = torch.as_tensor(role_ids[sl], dtype=torch.long, device=device)
            ct = torch.as_tensor(champ_ids[sl], dtype=torch.long, device=device)
            out[sl] = model(xt, rt, ct).detach().cpu().numpy()
    return out


def predict_set_transformer_probs(
    model: SetTransformerCF,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 1024,
) -> np.ndarray:
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    logits = _forward_logits(model, x, role_ids, champ_ids, dev, batch_size=batch_size)
    if was_training:
        model.train()
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))).astype(np.float32)


def compute_cf_impacts(
    model: SetTransformerCF,
    x: np.ndarray,
    role_ids: np.ndarray,
    champ_ids: np.ndarray,
    pools: Mapping[int, Mapping[str, np.ndarray]],
    *,
    k: int = 20,
    seed: int = 42,
    device: str | torch.device = "auto",
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Leave-One-Out counterfactual impacts for every player node.

    Returns ``cf_prob_impact`` and ``cf_logit_impact`` of shape ``(N, 10)``
    (own-team signed: positive = player helps their own team).
    """
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    x = np.asarray(x, dtype=np.float32)
    role_ids = np.asarray(role_ids, dtype=np.int64)
    champ_ids = np.asarray(champ_ids, dtype=np.int64)
    n = x.shape[0]

    base_logits = _forward_logits(model, x, role_ids, champ_ids, dev, batch_size=batch_size)
    base_probs = 1.0 / (1.0 + np.exp(-np.clip(base_logits.astype(np.float64), -40, 40)))
    rng = np.random.default_rng(int(seed))
    prob_impact = np.zeros((n, 10), dtype=np.float32)
    logit_impact = np.zeros((n, 10), dtype=np.float32)

    for pos in range(10):
        roles_pos = role_ids[:, pos]
        rep_x = np.zeros((n, int(k), x.shape[-1]), dtype=np.float32)
        rep_champ = np.zeros((n, int(k)), dtype=np.int64)
        for role in np.unique(roles_pos):
            rows = np.flatnonzero(roles_pos == role)
            pool = pools.get(int(role))
            if pool is None or len(pool["x"]) == 0:
                continue
            pool_x = np.asarray(pool["x"], dtype=np.float32)
            pool_champ = np.asarray(pool["champ"], dtype=np.int64)
            pool_n = len(pool_x)
            replace = pool_n < int(k)
            # Sample K replacements per match for this role.
            choices = np.stack(
                [rng.choice(pool_n, size=int(k), replace=replace) for _ in range(len(rows))]
            )
            rep_x[rows] = pool_x[choices]
            rep_champ[rows] = pool_champ[choices]
        sum_logits = np.zeros(n, dtype=np.float64)
        sum_probs = np.zeros(n, dtype=np.float64)
        x_mod = x.copy()
        c_mod = champ_ids.copy()
        for kk in range(int(k)):
            x_mod[:, pos, :] = rep_x[:, kk, :]
            c_mod[:, pos] = rep_champ[:, kk]
            logit_rep = _forward_logits(
                model, x_mod, role_ids, c_mod, dev, batch_size=batch_size
            ).astype(np.float64)
            sum_logits += logit_rep
            sum_probs += 1.0 / (1.0 + np.exp(-np.clip(logit_rep, -40, 40)))
            x_mod[:, pos, :] = x[:, pos, :]
            c_mod[:, pos] = champ_ids[:, pos]
        mean_logit = sum_logits / float(k)
        mean_prob = sum_probs / float(k)
        sign = 1.0 if pos < 5 else -1.0
        logit_impact[:, pos] = (sign * (base_logits - mean_logit)).astype(np.float32)
        prob_impact[:, pos] = (sign * (base_probs - mean_prob)).astype(np.float32)
    if was_training:
        model.train()
    return {
        "cf_prob_impact": prob_impact,
        "cf_logit_impact": logit_impact,
        "win_prob": base_probs.astype(np.float32),
        "logits": base_logits.astype(np.float32),
    }


def train_set_transformer(
    train_x: np.ndarray,
    train_role: np.ndarray,
    train_champ: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_role: np.ndarray,
    val_champ: np.ndarray,
    val_y: np.ndarray,
    *,
    n_champs: int,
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
    model = SetTransformerCF(
        n_features=train_x.shape[-1],
        n_champs=n_champs,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_x_t = torch.as_tensor(train_x, dtype=torch.float32, device=dev)
    train_r_t = torch.as_tensor(train_role, dtype=torch.long, device=dev)
    train_c_t = torch.as_tensor(train_champ, dtype=torch.long, device=dev)
    train_y_t = torch.as_tensor(train_y, dtype=torch.float32, device=dev)
    val_x_t = torch.as_tensor(val_x, dtype=torch.float32, device=dev)
    val_r_t = torch.as_tensor(val_role, dtype=torch.long, device=dev)
    val_c_t = torch.as_tensor(val_champ, dtype=torch.long, device=dev)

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
            iterator = _tqdm(batches, desc=f"SetTransformerCF epoch {epoch}/{epochs}", leave=False)
        total_loss = 0.0
        n_seen = 0
        for idx in iterator:
            idx_t = torch.as_tensor(np.asarray(idx, dtype=int), dtype=torch.long, device=dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x_t[idx_t], train_r_t[idx_t], train_c_t[idx_t])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, train_y_t[idx_t])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(idx)
            n_seen += len(idx)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x_t, val_r_t, val_c_t).cpu().numpy()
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
                f"[set_transformer_cf] epoch {epoch:02d}/{epochs} "
                f"loss={row['train_loss']:.4f} val_auc={val_auc:.4f} ({row['seconds']:.1f}s)"
            )
        if stale >= int(patience) and epoch >= 2:
            if verbose:
                print(f"[set_transformer_cf] early stop at epoch {epoch} (patience={patience})")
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
            "dropout": float(dropout),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "patience": int(patience),
            "seed": int(seed),
        },
    }
