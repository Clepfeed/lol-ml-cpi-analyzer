"""1A. Causal Deep-VAEP GRU over minute states ``S_t``.

The GRU is strictly unidirectional.  Every normalization is pointwise (per
feature / per step), never across time or batch, so ``P(Win | S_{<=t})`` cannot
depend on steps ``> t``.  Temperature calibration is fitted on ``val`` only.
``delta_P_t`` is attributed to events from ``timeline_events`` (participant
weights) and, for quiet minutes, to the local per-role gold/xp growth.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .temporal_data import (
    STATE_DIM,
    TemporalData,
    event_team_weights,
    quiet_role_shares,
)

try:  # optional progress bar
    from tqdm.auto import tqdm as _tqdm
except Exception:  # pragma: no cover
    _tqdm = None


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


class CausalGRUVAEP(nn.Module):
    """Minute-level causal GRU producing P(Blue Win | S_{<=t}) at each step."""

    def __init__(
        self,
        input_dim: int = STATE_DIM,
        hidden_dim: int = 96,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.register_buffer("input_mean", torch.zeros(self.input_dim))
        self.register_buffer("input_scale", torch.ones(self.input_dim))
        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, 1),
        )

    def set_normalizer(self, mean: np.ndarray, scale: np.ndarray) -> None:
        mean_t = torch.as_tensor(np.asarray(mean, dtype=np.float32), dtype=torch.float32)
        scale_t = torch.as_tensor(np.asarray(scale, dtype=np.float32), dtype=torch.float32)
        scale_t = torch.where(torch.abs(scale_t) < 1e-6, torch.ones_like(scale_t), scale_t)
        self.input_mean.copy_(mean_t.to(self.input_mean.device))
        self.input_scale.copy_(scale_t.to(self.input_scale.device))

    def forward(
        self, states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return logits ``(B, T)``.  Pointwise normalization keeps causality."""
        x = (states - self.input_mean) / self.input_scale
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if mask is not None:
            m = mask.to(dtype=x.dtype).unsqueeze(-1)
            x = x * m
        proj = self.input_proj(x)
        out, _ = self.gru(proj)
        logits = self.head(out).squeeze(-1)
        return logits


def normalizer_stats(states: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(states, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    if flat.size == 0:
        return np.zeros(states.shape[-1], dtype=np.float32), np.ones(
            states.shape[-1], dtype=np.float32
        )
    mean = np.nanmean(flat, axis=0)
    scale = np.nanstd(flat, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def prefix_win_probs(
    model: CausalGRUVAEP,
    states: torch.Tensor | np.ndarray,
    state_times: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    cutoff_minute: float,
    temperature: float = 1.0,
) -> torch.Tensor:
    """P(Blue Win | S_{<= cutoff}) for every match (uses only prefix logits)."""
    device = next(model.parameters()).device
    st = torch.as_tensor(states, dtype=torch.float32, device=device)
    tm = torch.as_tensor(state_times, dtype=torch.float32, device=device)
    mk = torch.as_tensor(mask, dtype=torch.bool, device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(st, mk)
        valid = mk & (tm <= float(cutoff_minute) + 1e-6)
        # last valid index per row; rows without any valid token -> logit 0
        positions = torch.arange(logits.shape[1], device=device).unsqueeze(0)
        last_idx = torch.where(valid, positions, torch.full_like(positions, -1)).max(dim=1).values
        has = last_idx >= 0
        safe_idx = last_idx.clamp(min=0)
        picked = logits.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
        picked = torch.where(has, picked, torch.zeros_like(picked))
        probs = torch.sigmoid(picked / float(temperature))
    if was_training:
        model.train()
    return probs


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on val logits by minimizing BCE."""
    logits = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(logits) & np.isfinite(y)
    logits, y = logits[mask], (y[mask] > 0.5).astype(np.float64)
    if len(logits) < 2 or len(np.unique(y)) < 2:
        return 1.0

    def loss(log_t: float) -> float:
        t = math.exp(log_t)
        z = np.clip(logits / t, -40.0, 40.0)
        # numerically stable BCE with logits z
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    try:
        from scipy.optimize import minimize_scalar

        res = minimize_scalar(loss, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
        if np.isfinite(res.fun):
            return float(np.clip(math.exp(float(res.x)), 0.05, 20.0))
    except Exception:
        pass
    grid = np.exp(np.linspace(math.log(0.05), math.log(20.0), 121))
    best_t = float(grid[int(np.argmin([loss(math.log(t)) for t in grid]))])
    return best_t


def predict_minute_logits(
    model: CausalGRUVAEP,
    data: TemporalData,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    dev = resolve_device(device)
    model.to(dev)
    was_training = model.training
    model.eval()
    out = np.zeros(data.states.shape[:2], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(data.match_ids), int(batch_size)):
            sl = slice(start, start + int(batch_size))
            st = torch.as_tensor(data.states[sl], dtype=torch.float32, device=dev)
            mk = torch.as_tensor(data.state_mask[sl], dtype=torch.bool, device=dev)
            out[sl] = model(st, mk).cpu().numpy()
    if was_training:
        model.train()
    return out


def last_valid_logits(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    n, t = mask.shape
    last_idx = np.where(mask, np.arange(t)[None, :], -1).max(axis=1)
    last_idx = np.maximum(last_idx, 0)
    return np.asarray(logits, dtype=np.float64)[np.arange(n), last_idx]


def predict_minute_probs(
    model: CausalGRUVAEP,
    data: TemporalData,
    temperature: float = 1.0,
    *,
    device: str | torch.device = "auto",
    batch_size: int = 512,
) -> np.ndarray:
    logits = predict_minute_logits(model, data, device=device, batch_size=batch_size)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / float(temperature), -40.0, 40.0)))
    return probs.astype(np.float32)


def _train_summary_probs(
    model: CausalGRUVAEP, data: TemporalData, device: torch.device, batch_size: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    logits = predict_minute_logits(model, data, device=device, batch_size=batch_size)
    last = last_valid_logits(logits, data.state_mask)
    return logits, last


def _roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique((y > 0.5).astype(int))) < 2:
            return float("nan")
        return float(roc_auc_score((y > 0.5).astype(int), s))
    except Exception:
        return float("nan")


def train_deep_vaep(
    train_data: TemporalData,
    val_data: TemporalData,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    hidden_dim: int = 96,
    num_layers: int = 1,
    dropout: float = 0.1,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    device: str | torch.device = "auto",
    seed: int = 42,
    verbose: bool = True,
    progress: bool = True,
    max_batches_per_epoch: int | None = None,
) -> dict[str, Any]:
    """Train Deep-VAEP-GRU and calibrate temperature on val."""
    set_torch_seed(seed)
    dev = resolve_device(device)
    mean, scale = normalizer_stats(train_data.states, train_data.state_mask)
    model = CausalGRUVAEP(
        input_dim=train_data.states.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(dev)
    model.set_normalizer(mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_states = torch.as_tensor(train_data.states, dtype=torch.float32, device=dev)
    train_mask = torch.as_tensor(train_data.state_mask, dtype=torch.bool, device=dev)
    train_y = torch.as_tensor(train_data.y, dtype=torch.float32, device=dev)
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
        batch_indices = [order[i * batch_size : (i + 1) * batch_size] for i in range(n_batches)]
        iterator: Any = batch_indices
        if progress and _tqdm is not None:
            iterator = _tqdm(batch_indices, desc=f"Deep-VAEP-GRU epoch {epoch}/{epochs}", leave=False)
        total_loss = 0.0
        n_seen = 0
        for idx in iterator:
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
            st = train_states[idx_t]
            mk = train_mask[idx_t]
            yb = train_y[idx_t]
            optimizer.zero_grad(set_to_none=True)
            logits = model(st, mk)
            target = yb.unsqueeze(1).expand_as(logits)
            loss_all = nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            m = mk.to(dtype=loss_all.dtype)
            loss = (loss_all * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(idx)
            n_seen += len(idx)

        val_logits, val_last = _train_summary_probs(model, val_data, dev)
        val_auc = _roc_auc(val_data.y, val_last)
        val_brier = float(np.mean((1.0 / (1.0 + np.exp(-np.clip(val_last, -40, 40))) - val_data.y) ** 2)) if len(val_last) else float("nan")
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
                f"[deep_vaep_gru] epoch {epoch:02d}/{epochs} "
                f"loss={row['train_loss']:.4f} val_auc={val_auc:.4f} "
                f"val_brier={val_brier:.4f} ({row['seconds']:.1f}s)"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    val_logits = predict_minute_logits(model, val_data, device=dev)
    val_last = last_valid_logits(val_logits, val_data.state_mask)
    temperature = fit_temperature(val_last, val_data.y)
    if verbose:
        print(f"[deep_vaep_gru] selected temperature on val: T={temperature:.4f}")
    return {
        "model": model,
        "temperature": float(temperature),
        "history": history,
        "best_val_auc": float(best_auc) if np.isfinite(best_auc) else None,
        "normalizer_mean": mean,
        "normalizer_scale": scale,
        "train_seconds": float(time.time() - t0),
        "config": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
        },
    }


# ---------------------------------------------------------------------------
# VAEP attribution (GRU: minute deltas)
# ---------------------------------------------------------------------------


def _events_by_match_minute(events_long: pd.DataFrame | None) -> dict[tuple[int, int], list[dict[str, Any]]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    if events_long is None or events_long.empty:
        return grouped
    for row in events_long.itertuples(index=False):
        m = int(row.match_idx)
        t = int(min(60000, max(0, math.floor(float(row.time_min)))))
        grouped.setdefault((m, t), []).append(
            {
                "event_type": str(row.event_type),
                "actor_node": int(row.actor_node),
                "victim_node": int(row.victim_node),
                "assist_nodes": tuple(int(x) for x in (row.assist_nodes or ())),
                "is_blue": float(row.is_blue),
            }
        )
    return grouped


def compute_vaep_attribution_from_minute_probs(
    data: TemporalData,
    probs: np.ndarray,
    *,
    early_minute: int = 15,
    play_threshold: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Attribute calibrated minute ``delta_P_t`` to the 10 player nodes.

    Returns arrays of shape ``(N, 10)``:

    * ``net`` / ``early_15`` / ``mid_late`` -- own-team win-probability
      contributions (blue: +delta, red: -delta);
    * ``positive_plays`` -- count of minutes with own-team contribution
      ``> play_threshold`` (clutch kills/objectives/local growth);
    * ``blunders`` -- count of minutes with own-team contribution
      ``< -play_threshold`` (thrown shutdowns/objectives/lane losses).

    Within a team shares sum to 1 every minute (event participants first,
    quiet minutes: local per-role gold/xp growth, normalised inside team so a
    passive teammate never receives someone else's snowball).
    """
    n, t_max = probs.shape
    net = np.zeros((n, 10), dtype=np.float32)
    early = np.zeros((n, 10), dtype=np.float32)
    late = np.zeros((n, 10), dtype=np.float32)
    positive_plays = np.zeros((n, 10), dtype=np.float32)
    blunders = np.zeros((n, 10), dtype=np.float32)
    grouped = _events_by_match_minute(data.events_long)
    mask = np.asarray(data.state_mask, dtype=bool)
    probs = np.asarray(probs, dtype=np.float32)
    states = np.asarray(data.states, dtype=np.float32)

    for m in range(n):
        prev_p = 0.5
        for t in range(t_max):
            if not mask[m, t]:
                continue
            p = float(probs[m, t])
            delta = p - prev_p
            prev_p = p
            if abs(delta) < 1e-12:
                continue
            blue_ev = np.zeros(5, dtype=np.float32)
            red_ev = np.zeros(5, dtype=np.float32)
            has_blue_ev = False
            has_red_ev = False
            for ev in grouped.get((m, t), ()):  # events in minute t
                ew_b, ew_r, is_blue = event_team_weights(ev)
                if is_blue > 0 and ew_b.sum() > 0:
                    blue_ev += ew_b
                    has_blue_ev = True
                elif is_blue < 0 and ew_r.sum() > 0:
                    red_ev += ew_r
                    has_red_ev = True
            q_blue, q_red = quiet_role_shares(states[m, t], states[m, t - 1] if t > 0 else np.zeros_like(states[m, t]))
            if has_blue_ev:
                s = float(blue_ev.sum())
                share_blue = blue_ev / s if s > 1e-9 else q_blue
            else:
                share_blue = q_blue
            if has_red_ev:
                s = float(red_ev.sum())
                share_red = red_ev / s if s > 1e-9 else q_red
            else:
                share_red = q_red
            contrib = np.concatenate([delta * share_blue, -delta * share_red]).astype(np.float32)
            net[m] += contrib
            positive_plays[m] += (contrib > float(play_threshold)).astype(np.float32)
            blunders[m] += (contrib < -float(play_threshold)).astype(np.float32)
            if t <= int(early_minute):
                early[m] += contrib
            else:
                late[m] += contrib
    return {
        "net": net,
        "early_15": early,
        "mid_late": late,
        "positive_plays": positive_plays,
        "blunders": blunders,
    }


def compute_vaep_attribution(
    data: TemporalData,
    model: CausalGRUVAEP,
    temperature: float,
    *,
    device: str | torch.device = "auto",
    early_minute: int = 15,
) -> dict[str, np.ndarray]:
    probs = predict_minute_probs(model, data, temperature=temperature, device=device)
    return compute_vaep_attribution_from_minute_probs(data, probs, early_minute=early_minute)


# ---------------------------------------------------------------------------
# Eval Bar helpers
# ---------------------------------------------------------------------------


def select_eval_bar_events(
    events_long: pd.DataFrame | None,
    match_idx: int,
    *,
    max_events: int = 6,
) -> list[dict[str, Any]]:
    """Pick notable events for a compact Eval Bar annotation."""
    if events_long is None or events_long.empty:
        return []
    ev = events_long[events_long["match_idx"].astype(int) == int(match_idx)].copy()
    if ev.empty:
        return []
    ev = ev.sort_values("time_min", kind="mergesort")
    labels: list[tuple[str, str]] = []
    seen: set[str] = set()
    priority_types = [
        "CHAMPION_KILL",
        "ELITE_MONSTER_KILL",
        "BUILDING_KILL",
    ]
    for _, row in ev.iterrows():
        etype = str(row["event_type"])
        team = "blue" if float(row["is_blue"]) > 0 else ("red" if float(row["is_blue"]) < 0 else None)
        if etype == "CHAMPION_KILL":
            key = "kill"
            label = "Kill"
        elif etype == "ELITE_MONSTER_KILL":
            mtype = str(row.get("monster_type", ""))
            mapping = {
                "DRAGON": "Dragon",
                "BARON_NASHOR": "Baron",
                "RIFTHERALD": "Herald",
                "HORDE": "Voidgrubs",
            }
            label = mapping.get(mtype, "Epic")
            key = f"elite:{mtype}"
        else:
            btype = str(row.get("building_type", ""))
            if btype == "INHIBITOR_BUILDING":
                label = "Inhib"
                key = "inhib"
            else:
                label = "Tower"
                key = "tower"
        # Keep first kill, first of each epic type, and first tower/inhib.
        if key in seen and key in {"kill", "tower", "inhib"}:
            continue
        seen.add(key)
        labels.append((label, team))
        if len(labels) > 400:
            break
    picked: list[dict[str, Any]] = []
    # Prefer diversity: first kill, first epic of each type, first tower, first inhib.
    used_idx = set()
    for key_wanted in ("kill", "elite:DRAGON", "elite:RIFTHERALD", "elite:HORDE", "tower", "elite:BARON_NASHOR", "inhib"):
        sub = ev[
            ev.apply(
                lambda r: (
                    ("kill" if r["event_type"] == "CHAMPION_KILL" else
                     ("elite:" + str(r.get("monster_type", "")) if r["event_type"] == "ELITE_MONSTER_KILL" else
                      ("inhib" if str(r.get("building_type", "")) == "INHIBITOR_BUILDING" else "tower")))
                )
                == key_wanted,
                axis=1,
            )
        ]
        if sub.empty:
            continue
        row = sub.iloc[0]
        team = "blue" if float(row["is_blue"]) > 0 else ("red" if float(row["is_blue"]) < 0 else None)
        label = key_wanted.split(":")[-1].title() if key_wanted.startswith("elite:") else key_wanted.title()
        mapping_label = {"Kill": "Kill", "Dragon": "Dragon", "Riftherald": "Herald", "Horde": "Voidgrubs", "Tower": "Tower", "Baron_nashor": "Baron", "Inhib": "Inhib"}
        picked.append(
            {
                "minute": float(row["time_min"]),
                "label": mapping_label.get(label, label),
                "team": team,
            }
        )
        if len(picked) >= int(max_events):
            break
    picked.sort(key=lambda e: e["minute"])
    return picked


def plot_eval_bar_examples(
    examples: Sequence[dict[str, Any]],
    out_path: str | Path,
    *,
    title: str = "Stage 3 — Eval Bar examples (VAEP)",
) -> Path:
    """Combine 2-3 Eval Bar timelines into one figure using src.plotting style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.plotting import GRID, INK, MUTED, PRIMARY, DANGER, ACCENT, STYLE, _save

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(examples)
    if n == 0:
        raise ValueError("examples is empty")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n, 1, figsize=(12.0, 4.0 * n + 0.6), squeeze=False)
        for ax, item in zip(axes.ravel(), examples):
            tl = pd.DataFrame(item["timeline"]).sort_values("minute")
            minutes = tl["minute"].to_numpy(dtype=float)
            probs = np.clip(tl["win_prob"].to_numpy(dtype=float), 0.0, 1.0)
            ax.fill_between(minutes, 0.5, probs, where=probs >= 0.5, color=PRIMARY, alpha=0.20, interpolate=True)
            ax.fill_between(minutes, 0.5, probs, where=probs < 0.5, color=DANGER, alpha=0.18, interpolate=True)
            ax.plot(minutes, probs, color=INK, linewidth=2.2, label="Win probability (Blue)")
            ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1.1)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlim(min(minutes), max(max(minutes), 1.0))
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
            ax.set_ylabel("P(Blue win)")
            ax.grid(axis="x", visible=False)
            levels = [0.95, 0.82, 0.89, 0.74]
            for i, event in enumerate(item.get("events", []) or []):
                minute = float(np.clip(event["minute"], minutes.min(), minutes.max()))
                prob = float(np.interp(minute, minutes, probs))
                team = event.get("team")
                color = PRIMARY if team == "blue" else (DANGER if team == "red" else ACCENT)
                ax.axvline(minute, color=color, linestyle=":", linewidth=1.1, alpha=0.6)
                ax.scatter([minute], [prob], s=42, color=color, edgecolor="white", linewidth=1.0, zorder=6)
                ax.annotate(
                    f"{event['label']}\n{minute:.1f}′",
                    xy=(minute, prob),
                    xytext=(minute, levels[i % len(levels)]),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=1.0, alpha=0.8),
                    zorder=7,
                )
            ax.set_title(item.get("title", "Match"), loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("Match minute")
        fig.suptitle(title, x=0.02, y=0.995, ha="left", fontsize=15, fontweight="bold", color=INK)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        return _save(fig, out_path)


def build_gru_eval_bar_examples(
    data: TemporalData,
    probs: np.ndarray,
    match_indices: Sequence[int],
    *,
    title_prefix: str = "Deep-VAEP GRU",
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for m in match_indices:
        m = int(m)
        mask = np.asarray(data.state_mask[m], dtype=bool)
        times = np.asarray(data.state_times[m], dtype=np.float32)[mask]
        values = np.asarray(probs[m], dtype=np.float32)[mask]
        order = np.argsort(times, kind="mergesort")
        timeline = pd.DataFrame({"minute": times[order], "win_prob": values[order]})
        events = list(select_eval_bar_events(data.events_long, m))
        # Annotate the biggest adverse probability swing as a "Blunder".
        if len(values) >= 2:
            deltas = np.diff(values[order])
            worst = int(np.argmin(deltas))
            if float(deltas[worst]) < -0.03:
                bad_team = "blue" if float(deltas[worst]) < 0 else "red"
                events.append(
                    {
                        "minute": float(times[order][worst + 1]),
                        "label": "Blunder",
                        "team": bad_team,
                    }
                )
                events.sort(key=lambda e: e["minute"])
        examples.append(
            {
                "title": f"{title_prefix} · {data.match_ids[m]} (y={int(round(float(data.y[m])))})",
                "timeline": timeline,
                "events": events,
            }
        )
    return examples
