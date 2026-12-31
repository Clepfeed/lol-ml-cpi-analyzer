"""Lightweight Student MLP (2 hidden layers, 3 linear layers) with pure-NumPy export.

The Student sees ONLY flat per-player columns (no teammates, no timeline
sequences, no graph, no teacher internals).  Weights and preprocessing stats
are exported to JSON and evaluated with a dependency-free NumPy forward pass
that matches PyTorch to < 1e-5 and runs in well under 1 ms per player.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.features import (
    CLEAN_INDIVIDUAL_EARLY_NUMERIC,
    STAGE26_ROLE_Z_NUMERIC,
    STAGE26_SKILL_HEAD_NUMERIC,
    STAGE26_TIMELINE_NUMERIC,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    stage3_macro_feature_names,
)

from .deep_vaep import resolve_device, set_torch_seed
from .stage3_common import ROLE_ORDER, assert_no_leaky_feature_names

STUDENT_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *STAGE26_SKILL_HEAD_NUMERIC,
            *CLEAN_INDIVIDUAL_EARLY_NUMERIC,
            *STAGE26_TIMELINE_NUMERIC,
            *STAGE26_ROLE_Z_NUMERIC,
        ]
    )
)
STUDENT_ROLE_FEATURES: tuple[str, ...] = tuple(f"role_{r}" for r in ROLE_ORDER)
STUDENT_FEATURE_NAMES: tuple[str, ...] = STUDENT_NUMERIC_FEATURES + STUDENT_ROLE_FEATURES

assert_no_leaky_feature_names(STUDENT_NUMERIC_FEATURES)


def student_feature_columns(frame: pd.DataFrame | None = None) -> list[str]:
    """Flat single-player feature names, including optional present macros.

    Static columns are always kept; Stage 3 macro columns (raw and their role
    Z-score twins) are appended ONLY when present in ``frame`` -> safe fallback
    for older snapshots without them.
    """
    static = list(STUDENT_NUMERIC_FEATURES)
    extra = [
        c
        for c in stage3_macro_feature_names(frame)
        if c not in static
    ] if frame is not None else []
    return static + extra + list(STUDENT_ROLE_FEATURES)


def build_student_features(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Flat per-player matrix (numeric flat columns + one-hot role).

    Only flat columns from this single row are read; no teammates, no other
    matches, no raw timelines.  Optional Stage 3 macro columns are included
    dynamically when present in the frame.
    """
    names = student_feature_columns(frame)
    n = len(frame)
    out = np.zeros((n, len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        if name in STUDENT_ROLE_FEATURES or name not in frame.columns:
            continue
        out[:, j] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float32)
    if "position" in frame.columns:
        role = frame["position"].astype(str).str.strip().str.upper().to_numpy()
    else:
        role = np.full(n, "", dtype=object)
    offset = len(names) - len(STUDENT_ROLE_FEATURES)
    for k, name in enumerate(ROLE_ORDER):
        out[:, offset + k] = (role == name).astype(np.float32)
    return out, names


def fit_feature_preprocessor(X: Any) -> dict[str, np.ndarray]:
    x = np.asarray(X, dtype=np.float32)
    med = np.nanmedian(x, axis=0)
    med = np.nan_to_num(med, nan=0.0).astype(np.float32)
    filled = np.where(np.isnan(x), med[None, :], x)
    mean = np.nanmean(filled, axis=0).astype(np.float32)
    scale = np.nanstd(filled, axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return {"median": med, "mean": mean, "scale": scale}


def _apply_preprocess_numpy(x: np.ndarray, params: Mapping[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    med = np.asarray(params["median"], dtype=np.float32)
    mean = np.asarray(params["mean"], dtype=np.float32)
    scale = np.asarray(params["scale"], dtype=np.float32)
    x = np.where(np.isnan(x), med[None, :], x)
    return ((x - mean[None, :]) / scale[None, :]).astype(np.float32)


class TinyMLP(nn.Module):
    """2 hidden ReLU layers + linear output (3 linear layers total)."""

    def __init__(
        self,
        n_features: int,
        hidden_dims: Sequence[int] = (64, 32),
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation_name = str(activation).lower()
        if self.activation_name not in ("relu", "tanh"):
            raise ValueError("activation must be 'relu' or 'tanh'")
        dims = [self.n_features, *self.hidden_dims, 1]
        self.linears = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self._act = nn.ReLU() if self.activation_name == "relu" else nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < len(self.linears) - 1:
                h = self._act(h)
        return h.squeeze(-1)


def export_tiny_mlp_params(
    model: TinyMLP,
    preprocessor: Mapping[str, Any],
    feature_names: Sequence[str],
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    layers = list(model.linears)
    params: dict[str, Any] = {
        "format": "student_tiny_mlp_v1",
        "n_features": int(model.n_features),
        "hidden_dims": [int(h) for h in model.hidden_dims],
        "activation": str(model.activation_name),
        "feature_names": [str(x) for x in feature_names],
        "median": np.asarray(preprocessor["median"], dtype=np.float32).tolist(),
        "mean": np.asarray(preprocessor["mean"], dtype=np.float32).tolist(),
        "scale": np.asarray(preprocessor["scale"], dtype=np.float32).tolist(),
        "layer_weights": [layer.weight.detach().cpu().numpy().astype(np.float32).tolist() for layer in layers],
        "layer_biases": [layer.bias.detach().cpu().numpy().astype(np.float32).tolist() for layer in layers],
    }
    if extra:
        for key, value in extra.items():
            if key not in params:
                params[key] = value
    return params


def params_to_numpy_arrays(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "median": np.asarray(params["median"], dtype=np.float32),
        "mean": np.asarray(params["mean"], dtype=np.float32),
        "scale": np.asarray(params["scale"], dtype=np.float32),
        "weights": [np.asarray(w, dtype=np.float32) for w in params["layer_weights"]],
        "biases": [np.asarray(b, dtype=np.float32) for b in params["layer_biases"]],
        "activation": str(params.get("activation", "relu")).lower(),
    }


def _load_params(params: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(params, (str, Path)):
        return json.loads(Path(params).read_text(encoding="utf-8"))
    return params


def predict_tiny_mlp_numpy(params: Mapping[str, Any] | str | Path, X: Any) -> np.ndarray:
    """Pure-NumPy inference (float32, same op order as PyTorch)."""
    params = _load_params(params)
    arr = params_to_numpy_arrays(params)
    x = np.asarray(X, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    h = _apply_preprocess_numpy(x, arr)
    n_layers = len(arr["weights"])
    for i in range(n_layers):
        w = arr["weights"][i]  # (out, in)
        b = arr["biases"][i]  # (out,)
        h = (h @ w.T + b[None, :]).astype(np.float32)
        if i < n_layers - 1:
            if arr["activation"] == "relu":
                h = np.maximum(h, np.float32(0.0)).astype(np.float32)
            else:
                h = np.tanh(h).astype(np.float32)
    return h.reshape(-1).astype(np.float32)


def tiny_mlp_model_from_params(params: Mapping[str, Any] | str | Path) -> TinyMLP:
    params = _load_params(params)
    model = TinyMLP(
        int(params["n_features"]),
        hidden_dims=tuple(int(h) for h in params["hidden_dims"]),
        activation=str(params.get("activation", "relu")),
    )
    with torch.no_grad():
        for layer, w, b in zip(model.linears, params["layer_weights"], params["layer_biases"]):
            layer.weight.copy_(torch.as_tensor(w, dtype=torch.float32))
            layer.bias.copy_(torch.as_tensor(b, dtype=torch.float32))
    model.eval()
    return model


def predict_tiny_mlp_torch(
    params: Mapping[str, Any] | str | Path,
    X: Any,
    *,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Torch forward using the exported JSON parameters (for parity checks)."""
    params = _load_params(params)
    arr = params_to_numpy_arrays(params)
    dev = torch.device(device)
    model = tiny_mlp_model_from_params(params).to(dev)
    x = np.asarray(X, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    med = torch.as_tensor(arr["median"], dtype=torch.float32, device=dev)
    mean = torch.as_tensor(arr["mean"], dtype=torch.float32, device=dev)
    scale = torch.as_tensor(arr["scale"], dtype=torch.float32, device=dev)
    xt = torch.as_tensor(x, dtype=torch.float32, device=dev)
    xt = torch.where(torch.isnan(xt), med.unsqueeze(0), xt)
    xt = (xt - mean.unsqueeze(0)) / scale.unsqueeze(0)
    with torch.no_grad():
        out = model(xt)
    return out.detach().cpu().numpy().astype(np.float32)


def train_tiny_mlp_student(
    X_raw: Any,
    y: Any,
    *,
    feature_names: Sequence[str],
    hidden_dims: Sequence[int] = (64, 32),
    epochs: int = 150,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str | torch.device = "auto",
    val_fraction: float = 0.12,
    patience: int = 25,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Student TinyMLP on teacher scores and export JSON-ready params."""
    set_torch_seed(seed)
    dev = resolve_device(device)
    x_raw = np.asarray(X_raw, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32).ravel()
    if len(x_raw) != len(y_arr):
        raise ValueError("X and y length mismatch")
    preproc = fit_feature_preprocessor(x_raw)
    x_norm = _apply_preprocess_numpy(x_raw, preproc)
    y_mean = float(np.mean(y_arr))
    y_scale = float(np.std(y_arr))
    if not np.isfinite(y_scale) or y_scale < 1e-6:
        y_scale = 1.0
    y_norm = ((y_arr - y_mean) / y_scale).astype(np.float32)

    n = len(x_raw)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    n_val = int(round(float(val_fraction) * n)) if n >= 20 else 0
    val_idx = order[:n_val]
    train_idx = order[n_val:] if n_val > 0 else order
    model = TinyMLP(x_raw.shape[1], hidden_dims=tuple(hidden_dims)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    x_t = torch.as_tensor(x_norm, dtype=torch.float32, device=dev)
    y_t = torch.as_tensor(y_norm, dtype=torch.float32, device=dev)
    best_mse = np.inf
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    history: list[dict[str, Any]] = []
    t0 = time.time()
    for epoch in range(1, int(epochs) + 1):
        model.train()
        shuffled = rng.permutation(train_idx)
        total = 0.0
        for start in range(0, len(shuffled), int(batch_size)):
            idx = shuffled[start : start + int(batch_size)]
            if len(idx) == 0:
                continue
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_t[idx_t])
            loss = nn.functional.mse_loss(pred, y_t[idx_t])
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(idx)
        train_mse = total / max(len(train_idx), 1)
        model.eval()
        with torch.no_grad():
            if n_val > 0:
                val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=dev)
                val_mse = float(nn.functional.mse_loss(model(x_t[val_idx_t]), y_t[val_idx_t]).cpu())
            else:
                val_mse = train_mse
        history.append({"epoch": epoch, "train_mse_norm": train_mse, "val_mse_norm": val_mse})
        if val_mse < best_mse - 1e-7:
            best_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            print(
                f"[student_tiny_mlp] epoch {epoch:03d}/{epochs} "
                f"train_mse_norm={train_mse:.4f} val_mse_norm={val_mse:.4f}"
            )
        if stale >= int(patience):
            break
    model.load_state_dict(best_state)
    model.eval()
    params = export_tiny_mlp_params(
        model,
        preproc,
        feature_names,
        extra={
            "y_mean": float(y_mean),
            "y_scale": float(y_scale),
            "seed": int(seed),
            "epochs_run": int(len(history)),
        },
    )
    return {
        "params": params,
        "model": model,
        "history": history,
        "best_val_mse_norm": float(best_mse) if np.isfinite(best_mse) else None,
        "train_seconds": float(time.time() - t0),
    }


def predict_student_mlp_with_denorm(params: Mapping[str, Any], X: Any) -> np.ndarray:
    pred_norm = predict_tiny_mlp_numpy(params, X)
    y_mean = float(params.get("y_mean", 0.0))
    y_scale = float(params.get("y_scale", 1.0))
    return (pred_norm * y_scale + y_mean).astype(np.float32)


def tiny_mlp_torch_model_with_denorm(params: Mapping[str, Any]) -> TinyMLP:
    model = tiny_mlp_model_from_params(params)
    return model


def benchmark_numpy_inference(
    params: Mapping[str, Any], X_one: Any, *, repeats: int = 200
) -> float:
    """Median milliseconds per single-player NumPy forward pass."""
    x = np.asarray(X_one, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    x = x[:1].copy()
    _ = predict_tiny_mlp_numpy(params, x)
    times: list[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        _ = predict_tiny_mlp_numpy(params, x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))
