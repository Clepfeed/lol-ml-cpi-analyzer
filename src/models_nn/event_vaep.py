"""1B. Causal Event Transformer VAEP with continuous time encoding.

Token sequence per match interleaves minute frame tokens ``(time = minute)``
and real event tokens from ``timeline_events`` (CHAMPION_KILL,
ELITE_MONSTER_KILL, BUILDING_KILL; ``time = timestamp_ms / 60000``).  Tokens
are sorted by continuous time and processed by a causal Transformer encoder
(lower-triangular attention mask), so logits for every token depend only on
tokens at time ``<= t``.  Each token receives continuous time features
``time_sin_cos(t_sec)`` plus ``delta_t_log`` (log gap to the previous token).
Event-level tokens give exact ``delta_P`` around
each event instead of mixing all events inside one minute.

All normalizations are pointwise/per-token; nothing mixes statistics across
time, so prefix probabilities are strictly causal.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .deep_vaep import (
    _roc_auc,
    fit_temperature,
    resolve_device,
    set_torch_seed,
)
from .temporal_data import (
    STATE_DIM,
    TemporalData,
    event_team_weights,
    quiet_role_shares,
)

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None

PADDING_TIME = 1.0e6


def time_sin_cos(
    t_sec: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """Continuous time encoding ``[sin(2π t_sec / P_j), cos(2π t_sec / P_j)]``."""
    angles = t_sec.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def delta_t_log(
    times_min: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """``log1p(delta_t)`` from the previous chronologically sorted token.

    Uses only earlier/equal tokens (causal by construction).  First token and
    padding/invalid tokens get 0.
    """
    dt = torch.zeros_like(times_min)
    if times_min.shape[1] > 1:
        step = (times_min[:, 1:] - times_min[:, :-1]).clamp(min=0.0)
        prev_valid = valid[:, :-1] if valid is not None else torch.ones_like(step, dtype=torch.bool)
        cur_valid = valid[:, 1:] if valid is not None else torch.ones_like(step, dtype=torch.bool)
        dt[:, 1:] = torch.where(prev_valid & cur_valid, step, torch.zeros_like(step))
    return torch.log1p(dt)


class ContinuousTimeEncoding(nn.Module):
    """Sinusoidal Fourier encoding of continuous time in seconds + projection."""

    def __init__(
        self,
        d_model: int,
        n_frequencies: int = 8,
        min_period_sec: float = 1.0,
        max_period_sec: float = 7200.0,
    ) -> None:
        super().__init__()
        self.n_frequencies = int(n_frequencies)
        periods = torch.as_tensor(
            np.geomspace(float(min_period_sec), float(max_period_sec), int(n_frequencies)),
            dtype=torch.float32,
        )
        self.register_buffer("freqs", 2.0 * math.pi / periods)
        self.proj = nn.Linear(2 * self.n_frequencies, int(d_model))
        self.activation = nn.GELU()

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        # times: (...,) minutes; uses only each token's own timestamp.
        t_sec = times * 60.0
        feats = time_sin_cos(t_sec, self.freqs)
        return self.activation(self.proj(feats))


class CausalEventTransformer(nn.Module):
    """Causal Transformer encoder over interleaved frame + event tokens."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        event_dim: int = 16,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        n_time_frequencies: int = 8,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.event_dim = int(event_dim)
        self.d_model = int(d_model)
        self.register_buffer("frame_mean", torch.zeros(self.state_dim))
        self.register_buffer("frame_scale", torch.ones(self.state_dim))
        self.register_buffer("event_mean", torch.zeros(self.event_dim))
        self.register_buffer("event_scale", torch.ones(self.event_dim))
        self.frame_proj = nn.Linear(self.state_dim, self.d_model)
        self.event_proj = nn.Linear(self.event_dim, self.d_model)
        self.time_encoding = ContinuousTimeEncoding(
            self.d_model, n_frequencies=n_time_frequencies
        )
        self.delta_t_proj = nn.Linear(1, self.d_model)
        self.kind_embedding = nn.Embedding(2, self.d_model)
        self.input_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        ff = int(dim_feedforward) if dim_feedforward is not None else 2 * self.d_model
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=ff,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))

    # -- normalizers --------------------------------------------------------
    def set_normalizers(
        self,
        frame_mean: np.ndarray,
        frame_scale: np.ndarray,
        event_mean: np.ndarray,
        event_scale: np.ndarray,
    ) -> None:
        def _t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x, dtype=np.float32), dtype=torch.float32)

        fscale = _t(frame_scale)
        escale = _t(event_scale)
        fscale = torch.where(torch.abs(fscale) < 1e-6, torch.ones_like(fscale), fscale)
        escale = torch.where(torch.abs(escale) < 1e-6, torch.ones_like(escale), escale)
        self.frame_mean.copy_(_t(frame_mean).to(self.frame_mean.device))
        self.frame_scale.copy_(fscale.to(self.frame_scale.device))
        self.event_mean.copy_(_t(event_mean).to(self.event_mean.device))
        self.event_scale.copy_(escale.to(self.event_scale.device))

    def _encode_sorted(
        self,
        token_inputs: torch.Tensor,
        times: torch.Tensor,
        kinds: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Run the causal encoder on already time-sorted tokens."""
        b, l = token_inputs.shape[:2]
        dev = token_inputs.device
        time_feat = self.time_encoding(times)
        delta_feat = torch.nn.functional.gelu(self.delta_t_proj(delta_t_log(times, valid).unsqueeze(-1)))
        kind_feat = self.kind_embedding(kinds)
        x = self.input_norm(token_inputs + time_feat + delta_feat + kind_feat)
        x = self.dropout(x)
        # Invalid tokens are zeroed and masked as keys.
        x = x * valid.to(dtype=x.dtype).unsqueeze(-1)
        causal_mask = torch.triu(
            torch.ones((l, l), dtype=torch.bool, device=dev), diagonal=1
        )
        key_padding_mask = ~valid
        memory = self.encoder(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        logits = self.head(memory).squeeze(-1)
        return logits

    def forward_sequence(
        self,
        frame_states: torch.Tensor,
        frame_times: torch.Tensor,
        frame_mask: torch.Tensor,
        event_feats: torch.Tensor,
        event_times: torch.Tensor,
        event_mask: torch.Tensor,
        *,
        return_order: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sort frame+event tokens by continuous time and run causal encoder."""
        dev = frame_states.device
        b, t, _ = frame_states.shape
        e = event_feats.shape[1]

        f_states = torch.nan_to_num(
            (frame_states - self.frame_mean) / self.frame_scale, nan=0.0, posinf=0.0, neginf=0.0
        )
        e_states = torch.nan_to_num(
            (event_feats - self.event_mean) / self.event_scale, nan=0.0, posinf=0.0, neginf=0.0
        )
        fmask = frame_mask.to(dtype=torch.bool)
        emask = event_mask.to(dtype=torch.bool)
        # Inactive token features are zeroed BEFORE any projection.
        f_states = f_states * fmask.to(dtype=f_states.dtype).unsqueeze(-1)
        e_states = e_states * emask.to(dtype=e_states.dtype).unsqueeze(-1)
        f_embed = self.frame_proj(f_states)
        e_embed = self.event_proj(e_states)

        token_inputs = torch.cat([f_embed, e_embed], dim=1)  # (B, T+E, d)
        times = torch.cat(
            [
                torch.where(fmask, frame_times, torch.full_like(frame_times, PADDING_TIME)),
                torch.where(emask, event_times, torch.full_like(event_times, PADDING_TIME)),
            ],
            dim=1,
        )
        kinds = torch.cat(
            [
                torch.zeros((b, t), dtype=torch.long, device=dev),
                torch.ones((b, e), dtype=torch.long, device=dev),
            ],
            dim=1,
        )
        valid = torch.cat([fmask, emask], dim=1)
        orig_index = torch.arange(t + e, device=dev).unsqueeze(0).expand(b, -1)

        # Sort by continuous time; events before frames at identical timestamps.
        sort_key = times + 1.0e-5 * kinds.to(times.dtype) + 1.0e-7 * orig_index.to(times.dtype)
        # Invalid tokens always go last (PADDING_TIME already pushes them there).
        order = torch.argsort(sort_key, dim=1, stable=True)
        gather_idx = order.unsqueeze(-1).expand(-1, -1, token_inputs.shape[-1])
        token_sorted = torch.gather(token_inputs, 1, gather_idx)
        times_sorted = torch.gather(times, 1, order)
        kinds_sorted = torch.gather(kinds, 1, order)
        valid_sorted = torch.gather(valid, 1, order)
        logits_sorted = self._encode_sorted(
            token_sorted, times_sorted, kinds_sorted, valid_sorted
        )
        result = {
            "logits": logits_sorted,
            "times": times_sorted,
            "kinds": kinds_sorted,
            "valid": valid_sorted,
            "order": order,
        }
        return result


def event_normalizer_stats(data: TemporalData) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(data.event_features, dtype=np.float64)[np.asarray(data.event_mask, dtype=bool)]
    if flat.size == 0:
        dim = data.event_features.shape[-1]
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    mean = np.nanmean(flat, axis=0)
    scale = np.nanstd(flat, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def frame_normalizer_stats(data: TemporalData) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(data.states, dtype=np.float64)[np.asarray(data.state_mask, dtype=bool)]
    if flat.size == 0:
        dim = data.states.shape[-1]
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    mean = np.nanmean(flat, axis=0)
    scale = np.nanstd(flat, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def _run_sequence_batches(
    model: CausalEventTransformer,
    data: TemporalData,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 256,
    need_full: bool = False,
) -> dict[str, Any]:
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    n = len(data.match_ids)
    l_total = data.states.shape[1] + data.event_features.shape[1]
    logits_all = np.zeros((n, l_total), dtype=np.float32)
    times_all = np.zeros((n, l_total), dtype=np.float32)
    kinds_all = np.zeros((n, l_total), dtype=np.int8)
    valid_all = np.zeros((n, l_total), dtype=bool)
    order_all = np.zeros((n, l_total), dtype=np.int32)
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            sl = slice(start, start + int(batch_size))
            out = model.forward_sequence(
                torch.as_tensor(data.states[sl], dtype=torch.float32, device=dev),
                torch.as_tensor(data.state_times[sl], dtype=torch.float32, device=dev),
                torch.as_tensor(data.state_mask[sl], dtype=torch.bool, device=dev),
                torch.as_tensor(data.event_features[sl], dtype=torch.float32, device=dev),
                torch.as_tensor(data.event_times[sl], dtype=torch.float32, device=dev),
                torch.as_tensor(data.event_mask[sl], dtype=torch.bool, device=dev),
            )
            logits_all[sl] = out["logits"].cpu().numpy()
            times_all[sl] = out["times"].cpu().numpy()
            kinds_all[sl] = out["kinds"].cpu().numpy().astype(np.int8)
            valid_all[sl] = out["valid"].cpu().numpy().astype(bool)
            order_all[sl] = out["order"].cpu().numpy().astype(np.int32)
    if was_training:
        model.train()
    return {
        "logits": logits_all,
        "times": times_all,
        "kinds": kinds_all,
        "valid": valid_all,
        "order": order_all,
    }


def predict_event_sequence(
    model: CausalEventTransformer,
    data: TemporalData,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 256,
) -> dict[str, Any]:
    return _run_sequence_batches(model, data, device=device, batch_size=batch_size, need_full=True)


def _last_valid_logits_from_seq(seq: dict[str, Any]) -> np.ndarray:
    valid = seq["valid"]
    logits = seq["logits"]
    idx = np.where(valid, np.arange(valid.shape[1])[None, :], -1).max(axis=1)
    idx = np.maximum(idx, 0)
    return logits[np.arange(valid.shape[0]), idx].astype(np.float64)


def prefix_probs_event(
    model: CausalEventTransformer,
    frame_states: torch.Tensor | np.ndarray,
    frame_times: torch.Tensor | np.ndarray,
    frame_mask: torch.Tensor | np.ndarray,
    event_feats: torch.Tensor | np.ndarray,
    event_times: torch.Tensor | np.ndarray,
    event_mask: torch.Tensor | np.ndarray,
    cutoff_minute: float,
    temperature: float = 1.0,
) -> torch.Tensor:
    """P(Blue Win | tokens with time <= cutoff); strictly causal."""
    dev = next(model.parameters()).device
    fs = torch.as_tensor(frame_states, dtype=torch.float32, device=dev)
    ft = torch.as_tensor(frame_times, dtype=torch.float32, device=dev)
    fm = torch.as_tensor(frame_mask, dtype=torch.bool, device=dev)
    ef = torch.as_tensor(event_feats, dtype=torch.float32, device=dev)
    et = torch.as_tensor(event_times, dtype=torch.float32, device=dev)
    em = torch.as_tensor(event_mask, dtype=torch.bool, device=dev)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.forward_sequence(fs, ft, fm, ef, et, em)
        valid = out["valid"] & (out["times"] <= float(cutoff_minute) + 1e-6)
        positions = torch.arange(out["logits"].shape[1], device=dev).unsqueeze(0)
        last_idx = torch.where(valid, positions, torch.full_like(positions, -1)).max(dim=1).values
        has = last_idx >= 0
        picked = out["logits"].gather(1, last_idx.clamp(min=0).unsqueeze(1)).squeeze(1)
        picked = torch.where(has, picked, torch.zeros_like(picked))
        probs = torch.sigmoid(picked / float(temperature))
    if was_training:
        model.train()
    return probs


def train_event_transformer(
    train_data: TemporalData,
    val_data: TemporalData,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.1,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    device: str | torch.device = "auto",
    seed: int = 42,
    verbose: bool = True,
    progress: bool = True,
    max_batches_per_epoch: int | None = None,
) -> dict[str, Any]:
    set_torch_seed(seed)
    dev = resolve_device(device)
    f_mean, f_scale = frame_normalizer_stats(train_data)
    e_mean, e_scale = event_normalizer_stats(train_data)
    model = CausalEventTransformer(
        state_dim=train_data.states.shape[-1],
        event_dim=train_data.event_features.shape[-1],
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(dev)
    model.set_normalizers(f_mean, f_scale, e_mean, e_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Keep training tensors on device only if dataset fits comfortably.
    n_train = len(train_data.match_ids)
    rng = np.random.default_rng(int(seed))
    history: list[dict[str, Any]] = []
    best_auc = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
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
            iterator = _tqdm(batches, desc=f"Event-VAEP Transformer epoch {epoch}/{epochs}", leave=False)
        total_loss = 0.0
        n_seen = 0
        for idx in iterator:
            idx = np.asarray(idx, dtype=int)
            fs = torch.as_tensor(train_data.states[idx], dtype=torch.float32, device=dev)
            ft = torch.as_tensor(train_data.state_times[idx], dtype=torch.float32, device=dev)
            fm = torch.as_tensor(train_data.state_mask[idx], dtype=torch.bool, device=dev)
            ef = torch.as_tensor(train_data.event_features[idx], dtype=torch.float32, device=dev)
            et = torch.as_tensor(train_data.event_times[idx], dtype=torch.float32, device=dev)
            em = torch.as_tensor(train_data.event_mask[idx], dtype=torch.bool, device=dev)
            yb = torch.as_tensor(train_data.y[idx], dtype=torch.float32, device=dev)
            optimizer.zero_grad(set_to_none=True)
            out = model.forward_sequence(fs, ft, fm, ef, et, em)
            logits = out["logits"]
            valid = out["valid"]
            target = yb.unsqueeze(1).expand_as(logits)
            loss_all = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
            m = valid.to(dtype=loss_all.dtype)
            loss = (loss_all * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(idx)
            n_seen += len(idx)

        seq_val = _run_sequence_batches(model, val_data, device=dev, batch_size=512)
        val_last = _last_valid_logits_from_seq(seq_val)
        val_auc = _roc_auc(val_data.y, val_last)
        val_brier = (
            float(np.mean((1.0 / (1.0 + np.exp(-np.clip(val_last, -40, 40))) - val_data.y) ** 2))
            if len(val_last)
            else float("nan")
        )
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_seen, 1),
            "val_auc": None if not np.isfinite(val_auc) else float(val_auc),
            "val_brier": None if not np.isfinite(val_brier) else float(val_brier),
            "seconds": float(time.time() - t0),
        }
        history.append(row)
        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(
                f"[vaep_event_transformer] epoch {epoch:02d}/{epochs} "
                f"loss={row['train_loss']:.4f} val_auc={val_auc:.4f} "
                f"val_brier={val_brier:.4f} ({row['seconds']:.1f}s)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    val_seq = predict_event_sequence(model, val_data, device=dev, batch_size=512)
    val_last = _last_valid_logits_from_seq(val_seq)
    temperature = fit_temperature(val_last, val_data.y)
    if verbose:
        print(f"[vaep_event_transformer] selected temperature on val: T={temperature:.4f}")
    return {
        "model": model,
        "temperature": float(temperature),
        "history": history,
        "best_val_auc": float(best_auc) if np.isfinite(best_auc) else None,
        "frame_normalizer_mean": f_mean,
        "frame_normalizer_scale": f_scale,
        "event_normalizer_mean": e_mean,
        "event_normalizer_scale": e_scale,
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
            "seed": int(seed),
        },
    }


# ---------------------------------------------------------------------------
# Exact event-level attribution
# ---------------------------------------------------------------------------


def _events_lookup(events_long: pd.DataFrame | None) -> dict[tuple[int, int], dict[str, Any]]:
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    if events_long is None or events_long.empty:
        return lookup
    for row in events_long.itertuples(index=False):
        lookup[(int(row.match_idx), int(row.event_pos))] = {
            "event_type": str(row.event_type),
            "actor_node": int(row.actor_node),
            "victim_node": int(row.victim_node),
            "assist_nodes": tuple(int(x) for x in (row.assist_nodes or ())),
            "is_blue": float(row.is_blue),
            "time_min": float(row.time_min),
        }
    return lookup


def compute_event_transformer_attribution(
    data: TemporalData,
    model: CausalEventTransformer,
    temperature: float,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 256,
    early_minute: float = 15.0,
) -> dict[str, np.ndarray]:
    """Per-token VAEP attribution with exact ``delta_P`` around each event."""
    seq = predict_event_sequence(model, data, device=device, batch_size=batch_size)
    n = len(data.match_ids)
    t_frames = data.states.shape[1]
    probs = 1.0 / (
        1.0 + np.exp(-np.clip(seq["logits"].astype(np.float64) / float(temperature), -40.0, 40.0))
    )
    times = seq["times"]
    kinds = seq["kinds"]
    valid = seq["valid"]
    order = seq["order"]
    lookup = _events_lookup(data.events_long)
    states = np.asarray(data.states, dtype=np.float32)

    net = np.zeros((n, 10), dtype=np.float32)
    early = np.zeros((n, 10), dtype=np.float32)
    late = np.zeros((n, 10), dtype=np.float32)
    positive_plays = np.zeros((n, 10), dtype=np.float32)
    blunders = np.zeros((n, 10), dtype=np.float32)
    frame_probs = np.zeros((n, t_frames), dtype=np.float32)
    frame_seen = np.zeros((n, t_frames), dtype=bool)
    event_delta: dict[tuple[int, int], float] = {}
    event_blunder: dict[tuple[int, int], float] = {}
    play_threshold = 1e-3

    for m in range(n):
        prev_p = 0.5
        for j in range(seq["logits"].shape[1]):
            if not bool(valid[m, j]):
                continue
            p = float(probs[m, j])
            delta = p - prev_p
            prev_p = p
            t_val = float(times[m, j])
            orig = int(order[m, j])
            kind = int(kinds[m, j])
            if kind == 0 and orig < t_frames:
                minute = orig
                frame_probs[m, minute] = p
                frame_seen[m, minute] = True
                frame_idx = min(max(minute, 0), t_frames - 1)
                state_t = states[m, frame_idx]
                state_prev = states[m, frame_idx - 1] if frame_idx > 0 else np.zeros_like(state_t)
                share_blue, share_red = quiet_role_shares(state_t, state_prev)
            else:
                event_pos = orig - t_frames
                ev = lookup.get((m, event_pos))
                if ev is None:
                    frame_idx = min(max(int(math.floor(t_val)), 0), t_frames - 1)
                    state_t = states[m, frame_idx]
                    state_prev = states[m, frame_idx - 1] if frame_idx > 0 else np.zeros_like(state_t)
                    share_blue, share_red = quiet_role_shares(state_t, state_prev)
                else:
                    event_delta[(m, event_pos)] = float(delta)
                    frame_idx = min(max(int(math.floor(t_val)), 0), t_frames - 1)
                    state_t = states[m, frame_idx]
                    state_prev = states[m, frame_idx - 1] if frame_idx > 0 else np.zeros_like(state_t)
                    share_blue, share_red = quiet_role_shares(state_t, state_prev)
                    ew_b, ew_r, is_blue = event_team_weights(ev)
                    if is_blue > 0 and float(ew_b.sum()) > 0:
                        share_blue = (ew_b / float(ew_b.sum())).astype(np.float32)
                    elif is_blue < 0 and float(ew_r.sum()) > 0:
                        share_red = (ew_r / float(ew_r.sum())).astype(np.float32)
            if abs(delta) > 1e-12:
                contrib = np.concatenate([delta * share_blue, -delta * share_red]).astype(np.float32)
                net[m] += contrib
                positive_plays[m] += (contrib > play_threshold).astype(np.float32)
                blunders[m] += (contrib < -play_threshold).astype(np.float32)
                if kind == 1 and float(contrib.min()) < -play_threshold:
                    event_blunder[(m, orig - t_frames)] = float(delta)
                if t_val <= float(early_minute) + 1e-9:
                    early[m] += contrib
                else:
                    late[m] += contrib
    return {
        "net": net,
        "early_15": early,
        "mid_late": late,
        "positive_plays": positive_plays,
        "blunders": blunders,
        "frame_probs": frame_probs,
        "frame_seen": frame_seen,
        "event_delta": event_delta,
        "event_blunder": event_blunder,
    }


def build_event_eval_bar_examples(
    data: TemporalData,
    model: CausalEventTransformer,
    temperature: float,
    match_indices: Sequence[int],
    *,
    device: str | torch.device = "auto",
    title_prefix: str = "Event-VAEP Transformer",
) -> list[dict[str, Any]]:
    from .deep_vaep import select_eval_bar_events

    attr = compute_event_transformer_attribution(
        data, model, temperature, device=device
    )
    lookup = _events_lookup(data.events_long)
    examples: list[dict[str, Any]] = []
    for m in match_indices:
        m = int(m)
        minutes = np.flatnonzero(attr["frame_seen"][m])
        if len(minutes) == 0:
            continue
        timeline = pd.DataFrame(
            {"minute": minutes.astype(float), "win_prob": attr["frame_probs"][m, minutes]}
        )
        events = list(select_eval_bar_events(data.events_long, m))
        # Mark the event with the largest adverse own-team delta as "Blunder".
        blunder_candidates = [
            (pos, float(val))
            for (mm, pos), val in attr.get("event_blunder", {}).items()
            if int(mm) == m
        ]
        if blunder_candidates:
            pos, delta = max(blunder_candidates, key=lambda kv: abs(kv[1]))
            ev = lookup.get((m, int(pos)))
            if ev is not None:
                events.append(
                    {
                        "minute": float(ev["time_min"]),
                        "label": "Blunder",
                        "team": "blue" if delta < 0 else "red",
                    }
                )
                events.sort(key=lambda e: e["minute"])
        # Ensure final probability from the last token is visible at match end.
        examples.append(
            {
                "title": f"{title_prefix} · {data.match_ids[m]} (y={int(round(float(data.y[m])))})",
                "timeline": timeline,
                "events": events,
            }
        )
    return examples
