"""Dependency-free NumPy inference for exported Stage 3 Student TinyMLP.

This module deliberately imports **only** ``json`` / ``pathlib`` / ``numpy``
(no torch, no sklearn), so the final Student artefact
``artifacts/student_tiny_mlp_weights.json`` can be served in < 1 ms per player
anywhere (web backend, CPI explanation service, CI smoke checks).

The forward pass is bit-for-bit aligned with the PyTorch ``TinyMLP`` export
within ``1e-5`` (same preprocessing order, float32 ops, ReLU/SiLU/Tanh).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def load_student_weights(params: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Load JSON weights from a path (or pass a dict through)."""
    if isinstance(params, (str, Path)):
        return json.loads(Path(params).read_text(encoding="utf-8"))
    return dict(params)


def _numpy_arrays(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "median": np.asarray(params["median"], dtype=np.float32),
        "mean": np.asarray(params["mean"], dtype=np.float32),
        "scale": np.asarray(params["scale"], dtype=np.float32),
        "weights": [np.asarray(w, dtype=np.float32) for w in params["layer_weights"]],
        "biases": [np.asarray(b, dtype=np.float32) for b in params["layer_biases"]],
        "activation": str(params.get("activation", "relu")).lower(),
    }


def preprocess_student_numpy(
    x: Any,
    params: Mapping[str, Any] | str | Path,
) -> np.ndarray:
    """Median-impute + standardize exactly like the PyTorch preprocessing."""
    params = load_student_weights(params)
    arr = _numpy_arrays(params)
    out = np.asarray(x, dtype=np.float32)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    out = np.where(np.isnan(out), arr["median"][None, :], out)
    return ((out - arr["mean"][None, :]) / arr["scale"][None, :]).astype(np.float32)


def predict_tiny_mlp_numpy(
    params: Mapping[str, Any] | str | Path,
    X: Any,
) -> np.ndarray:
    """Pure-NumPy forward pass on preprocessed standardized signal."""
    params = load_student_weights(params)
    arr = _numpy_arrays(params)
    h = preprocess_student_numpy(X, params)
    n_layers = len(arr["weights"])
    activation = arr["activation"]
    for i in range(n_layers):
        w = arr["weights"][i]  # (out, in)
        b = arr["biases"][i]  # (out,)
        h = (h @ w.T + b[None, :]).astype(np.float32)
        if i < n_layers - 1:
            if activation == "relu":
                h = np.maximum(h, np.float32(0.0)).astype(np.float32)
            elif activation in ("silu", "swish"):
                h = (h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))).astype(np.float32)
            else:
                h = np.tanh(h).astype(np.float32)
    return h.reshape(-1).astype(np.float32)


def predict_student_mlp_with_denorm(
    params: Mapping[str, Any] | str | Path,
    X: Any,
) -> np.ndarray:
    """Predict teacher-scale (0..100) score using exported y_mean / y_scale."""
    params = load_student_weights(params)
    pred_norm = predict_tiny_mlp_numpy(params, X)
    y_mean = float(params.get("y_mean", 0.0))
    y_scale = float(params.get("y_scale", 1.0))
    return (pred_norm * y_scale + y_mean).astype(np.float32)


def predict_players_streaming(
    params: Mapping[str, Any] | str | Path,
    rows: Sequence[Sequence[float]],
) -> np.ndarray:
    """Row-by-row inference (models the online single-player API path)."""
    out = np.zeros(len(rows), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i] = float(predict_student_mlp_with_denorm(params, np.asarray([row], dtype=np.float32))[0])
    return out


def benchmark_numpy_inference(
    params: Mapping[str, Any] | str | Path,
    X_one: Any,
    *,
    repeats: int = 200,
) -> float:
    """Median milliseconds per single-player NumPy forward pass."""
    params = load_student_weights(params)
    x = np.asarray(X_one, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    x = x[:1].copy()
    _ = predict_tiny_mlp_numpy(params, x)
    times: list[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        _ = predict_student_mlp_with_denorm(params, x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))
