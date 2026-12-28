"""Compact pure-PyTorch TabM fallback (BatchEnsemble + PLE + periodic features).

``TabMLiteRegressor`` is a reliable dependency-light implementation of the
TabM idea:

* Piecewise-Linear Embeddings (PLE) -- per-feature quantile bins with learned
  embeddings linearly interpolated inside each bin;
* Periodic embeddings -- sin/cos Fourier features of standardized values;
* BatchEnsemble MLP -- ``k`` ensemble members sharing one weight matrix with
  rank-1 member-specific adapters (``W_i = W * r_i * s_i``) and per-member
  output heads; prediction is the mean of all ``k`` members.

If ``pytabkit`` is importable, :func:`fit_tabm_regressor` first tries the real
TabM implementation from ``pytabkit`` and falls back to ``TabMLiteRegressor``
on any import/API/runtime incompatibility.
"""

from __future__ import annotations

import inspect
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from .deep_vaep import resolve_device, set_torch_seed


class BatchEnsembleLinear(nn.Module):
    """BatchEnsemble layer: ``y_k = ((x * s_k) @ W.T) * r_k + b_k``."""

    def __init__(self, in_features: int, out_features: int, n_members: int = 8) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_members = int(n_members)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.n_members, self.out_features))
        self.alpha = nn.Parameter(1.0 + 0.1 * torch.randn(self.n_members, self.in_features))
        self.gamma = nn.Parameter(1.0 + 0.1 * torch.randn(self.n_members, self.out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in) or (B, K, in) -> (B, K, out)
        if x.dim() == 2:
            z = x.unsqueeze(1) * self.alpha.unsqueeze(0)  # (B, K, in)
        elif x.dim() == 3:
            z = x * self.alpha.unsqueeze(0)  # (B, K, in)
        else:
            raise ValueError("BatchEnsembleLinear expects a 2D or 3D input")
        y = torch.matmul(z, self.weight.t())  # (B, K, out)
        y = y * self.gamma.unsqueeze(0) + self.bias.unsqueeze(0)
        return y


class TabMLiteNet(nn.Module):
    """PLE + periodic embeddings followed by a BatchEnsemble MLP."""

    def __init__(
        self,
        n_features: int,
        *,
        hidden_dim: int = 128,
        n_members: int = 8,
        n_bins: int = 16,
        ple_dim: int = 4,
        n_freq: int = 4,
        dropout: float = 0.1,
        edges: np.ndarray | None = None,
        x_mean: np.ndarray | None = None,
        x_scale: np.ndarray | None = None,
        x_median: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.n_members = int(n_members)
        self.n_bins = int(n_bins)
        self.ple_dim = int(ple_dim)
        self.n_freq = int(n_freq)
        self.register_buffer("edges", torch.as_tensor(
            edges if edges is not None else np.zeros((self.n_features, self.n_bins + 1), dtype=np.float32),
            dtype=torch.float32,
        ))
        self.register_buffer("x_mean", torch.as_tensor(
            x_mean if x_mean is not None else np.zeros(self.n_features), dtype=torch.float32
        ))
        self.register_buffer("x_scale", torch.as_tensor(
            np.where(np.abs(x_scale if x_scale is not None else np.ones(self.n_features)) < 1e-6,
                     1.0, x_scale if x_scale is not None else np.ones(self.n_features)),
            dtype=torch.float32,
        ))
        self.register_buffer("x_median", torch.as_tensor(
            x_median if x_median is not None else np.zeros(self.n_features), dtype=torch.float32
        ))
        self.register_buffer("freqs", torch.as_tensor([float(2 ** j) for j in range(self.n_freq)]))
        self.ple_weight = nn.Parameter(
            0.05 * torch.randn(self.n_features, self.n_bins + 1, self.ple_dim)
        )
        expanded_dim = self.n_features * (self.ple_dim + 2 * self.n_freq)
        self.dropout = nn.Dropout(float(dropout))
        self.layer1 = BatchEnsembleLinear(expanded_dim, self.hidden_dim, self.n_members)
        self.layer2 = BatchEnsembleLinear(self.hidden_dim, self.hidden_dim // 2, self.n_members)
        self.layer3 = BatchEnsembleLinear(self.hidden_dim // 2, 1, self.n_members)
        self.act = nn.GELU()

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        # Median-impute NaNs pointwise.
        med = self.x_median.unsqueeze(0).expand_as(x)
        x = torch.where(torch.isnan(x), med, x)
        b, d = x.shape
        # ---- Piecewise-Linear Embeddings -------------------------------
        edges = self.edges.unsqueeze(0).expand(b, -1, -1)  # (B, D, B+1)
        idx = (x.unsqueeze(-1) > edges).sum(dim=-1) - 1
        idx = idx.clamp(0, self.n_bins - 1)
        lo = torch.gather(edges, 2, idx.unsqueeze(-1)).squeeze(-1)
        hi = torch.gather(edges, 2, (idx + 1).unsqueeze(-1)).squeeze(-1)
        frac = ((x - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0)
        table = self.ple_weight.unsqueeze(0).expand(b, -1, -1, -1)  # (B,D,B+1,E)
        idx_lo = idx.unsqueeze(-1).expand(-1, -1, self.ple_dim).unsqueeze(2)  # (B,D,1,E)
        idx_hi = (idx + 1).clamp(max=self.n_bins).unsqueeze(-1).expand(
            -1, -1, self.ple_dim
        ).unsqueeze(2)
        e_lo = torch.gather(table, 2, idx_lo).squeeze(2)
        e_hi = torch.gather(table, 2, idx_hi).squeeze(2)
        ple = (1.0 - frac.unsqueeze(-1)) * e_lo + frac.unsqueeze(-1) * e_hi
        ple = ple.reshape(b, d * self.ple_dim)
        # ---- Periodic embeddings --------------------------------------
        z = ((x - self.x_mean.unsqueeze(0)) / self.x_scale.unsqueeze(0)).clamp(-5.0, 5.0)
        angles = z.unsqueeze(-1) * self.freqs.unsqueeze(0).unsqueeze(0)  # (B,D,F)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(
            b, d * 2 * self.n_freq
        )
        return torch.cat([ple, periodic], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed(x)
        h = self.layer1(self.dropout(h))
        h = self.act(h)
        h = self.dropout(h)
        h = self.layer2(h)
        h = self.act(h)
        h = self.dropout(h)
        y = self.layer3(h).squeeze(-1)  # (B, K)
        return y


def _make_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[1]
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
    with np.errstate(all="ignore"):
        edges = np.nanquantile(x, qs, axis=0).T.copy()  # (D, B+1)
    edges = np.nan_to_num(edges, nan=0.0, posinf=0.0, neginf=0.0)
    for j in range(d):
        row = edges[j]
        if not np.all(np.isfinite(row)) or float(row[-1] - row[0]) < 1e-6:
            center = float(row[0]) if np.isfinite(row[0]) else 0.0
            edges[j] = np.linspace(center - 0.5, center + 0.5, int(n_bins) + 1)
        else:
            # Strictly increasing boundaries (tiny epsilon jitter).
            edges[j] = np.maximum.accumulate(row + 1e-6 * np.arange(len(row)))
    return edges.astype(np.float32)


class TabMLiteRegressor:
    """sklearn-like wrapper around :class:`TabMLiteNet`."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        n_members: int = 8,
        n_bins: int = 16,
        ple_dim: int = 4,
        n_freq: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 25,
        batch_size: int = 1024,
        seed: int = 42,
        device: str | torch.device = "auto",
        verbose: bool = False,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.n_members = int(n_members)
        self.n_bins = int(n_bins)
        self.ple_dim = int(ple_dim)
        self.n_freq = int(n_freq)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = resolve_device(device)
        self.verbose = bool(verbose)
        self.model_: TabMLiteNet | None = None
        self.y_mean_: float = 0.0
        self.y_scale_: float = 1.0
        self.n_features_in_: int = 0

    def _to_numpy(self, X: Any) -> np.ndarray:
        if isinstance(X, np.ndarray):
            arr = X
        elif hasattr(X, "to_numpy"):
            arr = X.to_numpy()
        else:
            arr = np.asarray(X)
        return np.asarray(arr, dtype=np.float32)

    def fit(self, X: Any, y: Any) -> "TabMLiteRegressor":
        set_torch_seed(self.seed)
        x = self._to_numpy(X)
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        if len(x) != len(y_arr):
            raise ValueError("X and y length mismatch")
        if x.ndim != 2:
            raise ValueError("X must be 2D")
        n, d = x.shape
        self.n_features_in_ = d
        med = np.nanmedian(x, axis=0)
        med = np.nan_to_num(med, nan=0.0).astype(np.float32)
        filled = np.where(np.isnan(x), med[None, :], x)
        mean = np.nanmean(filled, axis=0).astype(np.float32)
        scale = np.nanstd(filled, axis=0).astype(np.float32)
        scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
        edges = _make_edges(x, self.n_bins)
        self.y_mean_ = float(np.nanmean(y_arr))
        self.y_scale_ = float(np.nanstd(y_arr))
        if not np.isfinite(self.y_scale_) or self.y_scale_ < 1e-6:
            self.y_scale_ = 1.0
        y_norm = (y_arr - self.y_mean_) / self.y_scale_

        model = TabMLiteNet(
            d,
            hidden_dim=self.hidden_dim,
            n_members=self.n_members,
            n_bins=self.n_bins,
            ple_dim=self.ple_dim,
            n_freq=self.n_freq,
            dropout=self.dropout,
            edges=edges,
            x_mean=mean,
            x_scale=scale,
            x_median=med,
        ).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        x_t = torch.as_tensor(filled, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(y_norm, dtype=torch.float32, device=self.device)
        rng = np.random.default_rng(self.seed)
        n_batches = max(1, int(math.ceil(n / float(self.batch_size))))
        t0 = time.time()
        for epoch in range(1, self.epochs + 1):
            model.train()
            order = rng.permutation(n)
            total = 0.0
            for bi in range(n_batches):
                idx = order[bi * self.batch_size : (bi + 1) * self.batch_size]
                if len(idx) == 0:
                    continue
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                out = model(x_t[idx_t])  # (B, K)
                target = y_t[idx_t].unsqueeze(1).expand_as(out)
                loss = nn.functional.mse_loss(out, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach().cpu()) * len(idx)
            if self.verbose and (epoch == 1 or epoch == self.epochs or epoch % 5 == 0):
                print(
                    f"[tabm_lite] epoch {epoch:02d}/{self.epochs} "
                    f"mse_norm={total / max(n, 1):.4f} ({time.time() - t0:.1f}s)"
                )
        model.eval()
        self.model_ = model
        return self

    def predict_members(self, X: Any) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("TabMLiteRegressor is not fitted")
        x = self._to_numpy(X)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        self.model_.eval()
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                sl = slice(start, start + 4096)
                xt = torch.as_tensor(x[sl], dtype=torch.float32, device=self.device)
                y = self.model_(xt).cpu().numpy()
                outs.append(y)
        pred = np.concatenate(outs, axis=0) if outs else np.zeros((0, self.n_members))
        return (pred * self.y_scale_ + self.y_mean_).astype(np.float32)

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_members(X).mean(axis=1)


def _filter_kwargs(cls_or_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(cls_or_fn)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        return {}


def try_fit_pytabkit_tabm(
    X_train: Any,
    y_train: Any,
    *,
    seed: int = 42,
    epochs: int = 8,
    batch_size: int = 1024,
    device: str | None = None,
    verbose: bool = False,
) -> tuple[Any | None, dict[str, Any]]:
    """Best-effort pytabkit TabM regressor; returns ``(None, info)`` on fallback."""
    info: dict[str, Any] = {"available": False, "used": False, "error": None, "class": None}
    try:
        import pytabkit  # type: ignore
    except Exception as exc:
        info["error"] = f"import failed: {type(exc).__name__}: {exc}"
        return None, info
    info["available"] = True
    candidates = []
    for name in ("TabM_D_Regressor", "TabM_Regressor", "TabM"):
        if hasattr(pytabkit, name):
            candidates.append((name, getattr(pytabkit, name)))
    if not candidates:
        info["error"] = "pytabkit imported but no TabM regressor class found"
        return None, info
    for name, cls in candidates:
        try:
            kwargs = _filter_kwargs(
                cls,
                {
                    "random_state": int(seed),
                    "seed": int(seed),
                    "n_epochs": int(epochs),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "device": device or ("cuda" if torch.cuda.is_available() else "cpu"),
                    "verbose": 0,
                    "verbosity": 0,
                },
            )
            model = cls(**kwargs)
            model.fit(X_train, y_train)
            info["used"] = True
            info["class"] = name
            info["kwargs"] = sorted(kwargs.keys())
            return model, info
        except Exception as exc:
            info["error"] = f"{name}: {type(exc).__name__}: {exc}"
            continue
    return None, info


def fit_tabm_regressor(
    X_train: Any,
    y_train: Any,
    *,
    backend: str = "auto",
    seed: int = 42,
    epochs: int = 25,
    hidden_dim: int = 128,
    n_members: int = 8,
    batch_size: int = 1024,
    device: str | torch.device = "auto",
    verbose: bool = False,
) -> tuple[Any, str, dict[str, Any]]:
    """Fit TabM using pytabkit when requested/available, else TabMLite.

    ``backend``: ``"auto"`` (try pytabkit, fall back), ``"tabm_lite"`` (force
    fallback), ``"pytabkit"`` (try pytabkit only, raise on failure is avoided --
    falls back with a warning in info).
    """
    backend = str(backend).lower()
    info: dict[str, Any] = {"requested_backend": backend}
    if backend in ("auto", "pytabkit"):
        model, pk_info = try_fit_pytabkit_tabm(
            X_train,
            y_train,
            seed=seed,
            epochs=min(int(epochs), 10),
            batch_size=batch_size,
            device=None if str(device).lower() == "auto" else str(device),
        )
        info["pytabkit"] = pk_info
        if model is not None:
            return model, "pytabkit", info
    lite = TabMLiteRegressor(
        hidden_dim=hidden_dim,
        n_members=n_members,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=device,
        verbose=verbose,
    )
    lite.fit(X_train, y_train)
    info["tabm_lite"] = {
        "hidden_dim": hidden_dim,
        "n_members": n_members,
        "epochs": epochs,
        "batch_size": batch_size,
    }
    return lite, "tabm_lite", info
