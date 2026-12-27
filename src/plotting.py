"""Publication-style matplotlib plots for the ML lab.

All figures are saved under ``reports/figures/{experiment_name}/`` by the
Validation Harness.  Functions return the written ``Path``.

Available plots
---------------
* :func:`plot_score_distribution` -- violin + boxplot Iron -> Challenger
* :func:`plot_calibration_curve` -- reliability diagram with histogram
* :func:`plot_split_half_scatter` -- even vs odd games per stable player
* :func:`plot_leaderboard_comparison` -- multi-panel bar comparison
* :func:`plot_top_features` -- top-20 SHAP / EBM / gain / coefficient plot
* :func:`plot_win_probability_timeline` -- Eval Bar timeline template
* :func:`plot_timeline_template` -- ready-to-use timeline template figure
"""

from __future__ import annotations

import textwrap
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe; saved figures still display in notebooks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from .features import RANK_LABELS, resolve_player_rank

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

INK = "#172033"
MUTED = "#64748B"
GRID = "#E2E8F0"
BG = "#F7F8FC"
CARD = "#FFFFFF"
PRIMARY = "#3B6EF6"
SECONDARY = "#10B981"
ACCENT = "#F59E0B"
DANGER = "#EF4444"
VIOLET = "#8B5CF6"

MODEL_PALETTE = [
    "#3B6EF6",
    "#10B981",
    "#F59E0B",
    "#8B5CF6",
    "#EF4444",
    "#06B6D4",
    "#EC4899",
    "#84CC16",
    "#F97316",
    "#6366F1",
]

TIER_COLORS: dict[str, str] = {
    "Iron": "#64748B",
    "Bronze": "#A16207",
    "Silver": "#94A3B8",
    "Gold": "#D4A017",
    "Platinum": "#14B8A6",
    "Emerald": "#10B981",
    "Diamond": "#3B82F6",
    "Master": "#8B5CF6",
    "Grandmaster": "#E11D48",
    "Challenger": "#F59E0B",
}

STYLE: dict[str, Any] = {
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "legend.frameon": False,
}

GRADIENT_BLUE = LinearSegmentedColormap.from_list(
    "lab_blue", ["#93C5FD", "#3B6EF6", "#8B5CF6"]
)
GRADIENT_SCORE = LinearSegmentedColormap.from_list(
    "lab_score", ["#3B6EF6", "#10B981", "#F59E0B"]
)


def _style_context():
    return plt.rc_context(STYLE)


def _save(fig: plt.Figure, out_path: str | Path | None) -> Path:
    if out_path is None:
        raise ValueError("out_path is required for plotting functions")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _title(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", pad=24 if subtitle else 12, fontsize=14, fontweight="bold")
    if subtitle:
        ax.text(
            0.0,
            1.012,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.3,
            color=MUTED,
            va="bottom",
            ha="left",
        )


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = stats.pearsonr(x, y).statistic
    return float(value) if np.isfinite(value) else None


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = stats.spearmanr(x, y).statistic
    return float(value) if np.isfinite(value) else None


# ---------------------------------------------------------------------------
# 1. Score distribution by rank
# ---------------------------------------------------------------------------


def plot_score_distribution(
    df: pd.DataFrame,
    score_col: str = "score",
    rank_col: str | None = None,
    out_path: str | Path | None = None,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    max_rows: int = 20000,
    seed: int = 42,
) -> Path:
    """Violin + boxplot of model score across Iron -> Challenger tiers."""
    if score_col not in df.columns:
        raise ValueError(f"Column '{score_col}' not found in DataFrame")
    ranks = resolve_player_rank(df, rank_col)
    work = pd.DataFrame(
        {
            "score": pd.to_numeric(df[score_col], errors="coerce"),
            "rank": pd.to_numeric(ranks, errors="coerce"),
        }
    ).dropna()
    if work.empty:
        raise ValueError("No rows with both a valid score and player rank.")
    if len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=seed)
    work["tier"] = work["rank"].round().astype(int).clip(1, 10)
    tiers = sorted(work["tier"].unique().tolist())
    labels = [RANK_LABELS.get(t, str(t)) for t in tiers]
    data = [work.loc[work["tier"] == t, "score"].to_numpy(dtype=float) for t in tiers]
    colors = [TIER_COLORS.get(label, "#64748B") for label in labels]
    positions = np.arange(1, len(tiers) + 1)

    with _style_context():
        fig, ax = plt.subplots(figsize=(max(10.0, 0.95 * len(tiers) + 4.5), 6.3))

        violin_positions: list[int] = []
        violin_data: list[np.ndarray] = []
        violin_colors: list[str] = []
        for pos, values, color in zip(positions, data, colors):
            if len(values) >= 2 and np.std(values) > 0:
                violin_positions.append(int(pos))
                violin_data.append(values)
                violin_colors.append(color)
        if violin_data:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parts = ax.violinplot(
                    violin_data,
                    positions=violin_positions,
                    widths=0.84,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                )
            for body, color in zip(parts["bodies"], violin_colors):
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.27)
                body.set_linewidth(0.8)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            box = ax.boxplot(
                data,
                positions=positions,
                widths=0.20,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="#FFFFFF", linewidth=1.8),
                whiskerprops=dict(color="#475569", linewidth=1.1),
                capprops=dict(color="#475569", linewidth=1.1),
            )
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.88)
            patch.set_edgecolor("#FFFFFF")
            patch.set_linewidth(1.2)

        means = [float(np.mean(values)) for values in data]
        ax.scatter(
            positions,
            means,
            s=28,
            color=INK,
            marker="D",
            edgecolor="white",
            linewidth=0.8,
            zorder=6,
            label="Tier mean",
        )

        ymin, ymax = ax.get_ylim()
        span = ymax - ymin if ymax > ymin else 1.0
        for pos, values in zip(positions, data):
            ax.text(
                pos,
                ymax + span * 0.025,
                f"n={len(values)}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=MUTED,
            )
        ax.set_ylim(bottom=ymin - span * 0.02, top=ymax + span * 0.12)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=22 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center")
        ax.set_xlabel("Player rank (tier)")
        ax.set_ylabel(score_col.replace("_", " ").title() + " score")
        ax.grid(axis="x", visible=False)
        _title(
            ax,
            title or "Score distribution by rank",
            subtitle
            or "Violin + box = score distribution; diamond = tier mean; n = player-match rows",
        )
        ax.legend(loc="upper left")
        fig.tight_layout()
        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 2. Calibration curve / reliability diagram
# ---------------------------------------------------------------------------


def plot_calibration_curve(
    df: pd.DataFrame | None = None,
    y_true: Any = None,
    y_prob: Any = None,
    out_path: str | Path | None = None,
    *,
    n_bins: int = 10,
    title: str | None = None,
    subtitle: str | None = None,
) -> Path:
    """Reliability diagram: predicted win probability vs observed win rate."""
    if df is not None:
        if isinstance(y_true, str):
            if y_true not in df.columns:
                raise ValueError(f"Column '{y_true}' not found in DataFrame")
            y_true = df[y_true]
        if isinstance(y_prob, str):
            if y_prob not in df.columns:
                raise ValueError(f"Column '{y_prob}' not found in DataFrame")
            y_prob = df[y_prob]
    if y_true is None or y_prob is None:
        raise ValueError("Provide y_true / y_prob arrays or DataFrame column names")
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have the same length")
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) < 5:
        raise ValueError("Need at least 5 valid rows for a calibration curve")
    y_bin = (y > 0.5).astype(int)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)

    # Equal-count (quantile) bins, falling back to uniform if predictions tie.
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n_total = len(p)
    rows: list[dict[str, float]] = []
    for bin_id in range(len(edges) - 1):
        in_bin = bin_ids == bin_id
        count = int(in_bin.sum())
        if count == 0:
            continue
        pred_mean = float(np.mean(p[in_bin]))
        obs_mean = float(np.mean(y_bin[in_bin]))
        se = float(np.sqrt(max(obs_mean * (1.0 - obs_mean), 1e-9) / count))
        rows.append(
            {
                "pred": pred_mean,
                "obs": obs_mean,
                "count": count,
                "se": se,
            }
        )
    bins = pd.DataFrame(rows)
    ece = float(
        np.sum(bins["count"] / n_total * (bins["obs"] - bins["pred"]).abs())
    )
    brier = float(np.mean((p - y_bin) ** 2))
    logloss = float(-np.mean(y_bin * np.log(p) + (1 - y_bin) * np.log(1 - p)))

    with _style_context():
        fig, ax = plt.subplots(figsize=(7.9, 6.5))
        ax2 = ax.twinx()
        hist_counts, _, _ = ax2.hist(
            p, bins=20, range=(0.0, 1.0), color=ACCENT, alpha=0.16, edgecolor="none", zorder=0
        )
        max_hist = max(float(hist_counts.max()) if len(hist_counts) else 1.0, 1.0)
        ax2.set_ylim(0, max_hist * 4.6)
        ax2.set_yticks([])
        ax2.grid(False)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.set_ylabel("Predicted probability histogram", color=MUTED, fontsize=9)

        ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1.4, label="Perfect calibration", zorder=2)
        ax.errorbar(
            bins["pred"],
            bins["obs"],
            yerr=1.96 * bins["se"],
            fmt="o-",
            color=PRIMARY,
            ecolor=PRIMARY,
            elinewidth=1.2,
            capsize=3,
            markersize=6.5,
            markerfacecolor="white",
            markeredgewidth=1.8,
            linewidth=2.4,
            label="Model (binned)",
            zorder=5,
        )
        sizes = np.clip(bins["count"].to_numpy() / max(bins["count"].max(), 1) * 150 + 24, 24, 175)
        ax.scatter(bins["pred"], bins["obs"], s=sizes, color=PRIMARY, alpha=0.16, zorder=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Predicted probability of win")
        ax.set_ylabel("Observed win frequency")
        ax.text(
            0.03,
            0.97,
            f"ECE = {ece:.3f}\nBrier = {brier:.3f}\nLogLoss = {logloss:.3f}\nN = {n_total}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF", edgecolor=GRID, alpha=0.96),
        )
        ax.legend(loc="lower right")
        _title(
            ax,
            title or "Calibration curve (reliability diagram)",
            subtitle
            or "Points = equal-count probability bins with 95% CI; bars = predicted probability histogram",
        )
        fig.tight_layout()
        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 3. Split-Half stability scatter
# ---------------------------------------------------------------------------


def plot_split_half_scatter(
    split_half_means: pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    r: float | None = None,
    rho: float | None = None,
) -> Path:
    """Scatter of per-player mean score on even vs odd games."""
    frame = pd.DataFrame(split_half_means).copy()
    required = {"even_score", "odd_score"}
    if not required.issubset(frame.columns):
        raise ValueError(
            "split_half_means must contain columns even_score and odd_score"
        )
    frame["even_score"] = pd.to_numeric(frame["even_score"], errors="coerce")
    frame["odd_score"] = pd.to_numeric(frame["odd_score"], errors="coerce")
    frame = frame.dropna(subset=["even_score", "odd_score"])
    if len(frame) < 2:
        raise ValueError("Need at least 2 players with both even and odd scores")
    even = frame["even_score"].to_numpy(dtype=float)
    odd = frame["odd_score"].to_numpy(dtype=float)
    if r is None:
        r = _pearson(even, odd)
    if rho is None:
        rho = _spearman(even, odd)

    low = float(min(even.min(), odd.min()))
    high = float(max(even.max(), odd.max()))
    pad = (high - low) * 0.08 if high > low else 1.0
    low, high = low - pad, high + pad

    with _style_context():
        fig, ax = plt.subplots(figsize=(7.4, 6.6))
        point_colors = GRADIENT_SCORE(
            (np.clip((even + odd) / 2.0, low, high) - low) / max(high - low, 1e-9)
        )
        ax.scatter(
            even,
            odd,
            s=58,
            c=point_colors,
            edgecolors="white",
            linewidths=0.7,
            alpha=0.9,
            zorder=4,
        )
        ax.plot([low, high], [low, high], linestyle="--", color=MUTED, linewidth=1.4, label="Identity (y = x)", zorder=2)
        if len(frame) >= 3 and np.std(even) > 0:
            slope, intercept = np.polyfit(even, odd, 1)
            xs = np.linspace(low, high, 100)
            ax.plot(xs, slope * xs + intercept, color=PRIMARY, linewidth=2.1, alpha=0.9, label="Linear fit", zorder=3)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_xlabel("Even games mean score")
        ax.set_ylabel("Odd games mean score")
        ax.set_aspect("equal", adjustable="box")
        r_text = "—" if r is None or not np.isfinite(r) else f"{float(r):.3f}"
        rho_text = "—" if rho is None or not np.isfinite(rho) else f"{float(rho):.3f}"
        ax.text(
            0.03,
            0.97,
            f"Pearson r = {r_text}\nSpearman ρ = {rho_text}\nPlayers = {len(frame)}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.8,
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFFFF", edgecolor=GRID, alpha=0.96),
        )
        ax.legend(loc="lower right")
        _title(
            ax,
            title or "Split-Half stability (even vs odd games)",
            subtitle
            or "Each point = stability-cohort player (≥25 games), games split chronologically into even/odd halves",
        )
        fig.tight_layout()
        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 4. Leaderboard comparison (multi-panel bar chart)
# ---------------------------------------------------------------------------

_LEADERBOARD_PANELS: list[tuple[str, str, str]] = [
    ("win_roc_auc", "Win ROC-AUC  ↑", "higher"),
    ("win_logloss", "Win LogLoss  ↓", "lower"),
    ("win_brier", "Win Brier  ↓", "lower"),
    ("rank_spearman", "Rank Spearman ρ  ↑", "higher"),
    ("adjacent_tier_auc", "Adjacent-tier AUC  ↑", "higher"),
    ("split_half_r", "Split-Half r  ↑", "higher"),
    ("teammate_corr", "Teammate corr (≈ 0 honest)", "abs_zero"),
    ("teacher_fidelity_r2", "Teacher fidelity R²  ↑", "higher"),
]


def plot_leaderboard_comparison(
    leaderboard: pd.DataFrame | str | Path,
    out_path: str | Path | None = None,
    *,
    metrics: Sequence[str] | None = None,
    title: str = "Leaderboard: model comparison",
    subtitle: str | None = None,
) -> Path:
    """Multi-panel horizontal bar chart comparing all models in the leaderboard."""
    if not isinstance(leaderboard, pd.DataFrame):
        path = Path(leaderboard)
        if not path.exists():
            raise FileNotFoundError(f"Leaderboard not found: {path}")
        leaderboard = pd.read_csv(path)
    if leaderboard.empty or "model_name" not in leaderboard.columns:
        raise ValueError("Leaderboard is empty or missing 'model_name'")

    panels = list(_LEADERBOARD_PANELS)
    if metrics is not None:
        by_name = {name: (name, label, direction) for name, label, direction in panels}
        panels = [by_name.get(m, (m, m, "higher")) for m in metrics]

    models = leaderboard["model_name"].astype(str).tolist()
    color_map = {name: MODEL_PALETTE[i % len(MODEL_PALETTE)] for i, name in enumerate(models)}
    n_panels = len(panels)
    n_cols = 4 if n_panels > 4 else max(1, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))

    with _style_context():
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.35 * n_cols + 1.5, 3.9 * n_rows + 1.5),
            squeeze=False,
        )
        axes_flat = axes.ravel()
        for ax, (metric, label, direction) in zip(axes_flat, panels):
            if metric not in leaderboard.columns:
                values = pd.Series(np.nan, index=leaderboard.index)
            else:
                values = pd.to_numeric(leaderboard[metric], errors="coerce")
            work = pd.DataFrame({"model": models, "value": values.to_numpy()})
            valid = work.dropna(subset=["value"]).copy()
            if valid.empty:
                ax.set_axis_off()
                ax.text(
                    0.5,
                    0.56,
                    label,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=INK,
                )
                ax.text(
                    0.5,
                    0.38,
                    "No values yet\n(Student models with teacher scores\nwill appear here)",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color=MUTED,
                    linespacing=1.35,
                )
                continue
            if direction == "lower":
                valid = valid.sort_values("value", ascending=True, kind="mergesort")
            elif direction == "abs_zero":
                valid = valid.assign(_key=valid["value"].abs()).sort_values(
                    "_key", ascending=True, kind="mergesort"
                )
            else:
                valid = valid.sort_values("value", ascending=False, kind="mergesort")
            y = np.arange(len(valid))
            colors = [color_map.get(m, PRIMARY) for m in valid["model"]]
            if direction == "abs_zero":
                colors = [
                    SECONDARY
                    if abs(v) < 0.08
                    else (ACCENT if abs(v) < 0.18 else DANGER)
                    for v in valid["value"]
                ]
            bars = ax.barh(
                y,
                valid["value"].to_numpy(dtype=float),
                color=colors,
                alpha=0.9,
                height=0.62,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            ax.set_yticks(y)
            ax.set_yticklabels(
                [textwrap.fill(str(m), width=22) for m in valid["model"]],
                fontsize=8.6,
            )
            ax.invert_yaxis()
            vals = valid["value"].to_numpy(dtype=float)
            vmin, vmax = float(vals.min()), float(vals.max())
            if direction == "abs_zero":
                ax.axvline(0.0, color="#475569", linewidth=1.0, zorder=2)
                ax.axvspan(-0.08, 0.08, color=SECONDARY, alpha=0.08, zorder=0)
                lo = min(vmin, 0.0)
                hi = max(vmax, 0.0)
            else:
                lo, hi = min(0.0, vmin), max(0.0, vmax)
            span = hi - lo if hi > lo else 1.0
            ax.set_xlim(lo - span * 0.08, hi + span * 0.30)
            for bar, value in zip(bars, vals):
                offset = span * 0.015
                # Negative values are labelled just right of zero so they never
                # collide with model names on the y-axis.
                label_x = value + offset if value >= 0 else offset
                ax.text(
                    label_x,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{value:.3f}",
                    va="center",
                    ha="left",
                    fontsize=8.4,
                    color=INK,
                    fontweight="bold",
                )
            ax.set_title(label, loc="left", fontsize=10.5, fontweight="bold", pad=8)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=8.2)
        for ax in axes_flat[n_panels:]:
            ax.set_axis_off()
        fig.suptitle(title, x=0.02, y=0.995, ha="left", fontsize=17, fontweight="bold", color=INK)
        sub = subtitle or (
            "All models from reports/leaderboard.csv; best value on top. "
            "Win metrics on test; Split-Half on stability cohort; teammate corr near 0 is honest."
        )
        fig.text(0.02, 0.958, sub, ha="left", va="top", fontsize=9.5, color=MUTED)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935], h_pad=2.2, w_pad=1.8)
        return _save(fig, out_path)


# Backwards-friendly alias
plot_leaderboard_bars = plot_leaderboard_comparison


# ---------------------------------------------------------------------------
# 5. Top features (SHAP / EBM / gain / coefficients)
# ---------------------------------------------------------------------------


def plot_top_features(
    feature_importance: pd.DataFrame | pd.Series | Mapping[str, Any],
    out_path: str | Path | None = None,
    *,
    top_n: int = 20,
    title: str | None = None,
    subtitle: str | None = None,
    value_label: str | None = None,
) -> Path:
    """Horizontal bar chart of the top-N features (SHAP/EBM/tree/linear)."""
    attrs_label = None
    if isinstance(feature_importance, Mapping):
        frame = pd.DataFrame(
            {"feature": list(feature_importance.keys()), "importance": list(feature_importance.values())}
        )
    elif isinstance(feature_importance, pd.Series):
        attrs_label = getattr(feature_importance, "attrs", {}).get("importance_label")
        frame = feature_importance.rename("importance").reset_index()
        frame.columns = ["feature", "importance"]
    else:
        frame = pd.DataFrame(feature_importance).copy()
        attrs_label = getattr(feature_importance, "attrs", {}).get("importance_label")
    if frame.empty:
        raise ValueError("feature_importance is empty")
    lower_map = {str(c).lower(): c for c in frame.columns}
    feature_col = next(
        (lower_map[k] for k in ("feature", "name", "variable", "column") if k in lower_map),
        None,
    )
    if feature_col is None:
        # first non-numeric column
        candidates = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
        feature_col = candidates[0] if candidates else frame.columns[0]
    importance_col = next(
        (
            lower_map[k]
            for k in ("importance", "importance_mean", "mean_abs_shap", "mean_abs_shap_value", "shap", "gain", "value")
            if k in lower_map
        ),
        None,
    )
    if importance_col is None:
        numeric_cols = [
            c for c in frame.columns if c != feature_col and pd.api.types.is_numeric_dtype(frame[c])
        ]
        if not numeric_cols:
            raise ValueError("Could not find an importance column in feature_importance")
        importance_col = numeric_cols[0]
    frame["_importance"] = pd.to_numeric(frame[importance_col], errors="coerce")
    signed_col = next(
        (lower_map[k] for k in ("signed_importance", "sign", "shap_signed") if k in lower_map),
        None,
    )
    frame["_signed"] = (
        pd.to_numeric(frame[signed_col], errors="coerce") if signed_col else np.nan
    )
    frame["_feature"] = frame[feature_col].astype(str)
    frame = frame.dropna(subset=["_importance"])
    if frame.empty:
        raise ValueError("No numeric feature importance values")
    frame = frame.sort_values(["_importance", "_feature"], ascending=[False, True]).head(
        int(top_n)
    )
    frame = frame.iloc[::-1].reset_index(drop=True)  # smallest at bottom -> largest on top

    labels = [textwrap.shorten(f, width=46, placeholder="…") for f in frame["_feature"]]
    values = frame["_importance"].to_numpy(dtype=float)
    signed = frame["_signed"].to_numpy(dtype=float)
    use_signed = bool(np.isfinite(signed).any())
    max_val = float(np.max(np.abs(values))) if len(values) else 1.0
    norm = (values - values.min()) / (values.max() - values.min()) if values.max() > values.min() else np.ones_like(values) * 0.7
    if use_signed:
        bar_colors = [PRIMARY if np.isfinite(s) and s >= 0 else DANGER for s in signed]
    else:
        bar_colors = [GRADIENT_BLUE(float(t)) for t in norm]

    height = max(4.6, 0.34 * len(frame) + 1.9)
    with _style_context():
        fig, ax = plt.subplots(figsize=(10.8, height))
        y = np.arange(len(frame))
        bars = ax.barh(
            y,
            values,
            color=bar_colors,
            alpha=0.9,
            height=0.68,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.0)
        for bar, value in zip(bars, values):
            ax.text(
                value + max_val * 0.012,
                bar.get_y() + bar.get_height() / 2.0,
                f"{value:.4g}",
                va="center",
                ha="left",
                fontsize=8.2,
                color=INK,
                fontweight="bold",
            )
        ax.set_xlim(0.0, max_val * 1.20 if max_val > 0 else 1.0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(value_label or attrs_label or "Importance")
        if use_signed:
            ax.legend(
                handles=[
                    Patch(facecolor=PRIMARY, label="Positive contribution"),
                    Patch(facecolor=DANGER, label="Negative contribution"),
                ],
                loc="lower right",
            )
        _title(
            ax,
            title or f"Top {min(int(top_n), len(frame))} features",
            subtitle
            or f"Ranked by {value_label or attrs_label or importance_col}; largest at top",
        )
        fig.tight_layout()
        return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 6. Win probability timeline / Eval Bar template
# ---------------------------------------------------------------------------


def plot_win_probability_timeline(
    timeline: pd.DataFrame,
    out_path: str | Path | None = None,
    *,
    events: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    ylabel: str = "Win probability (Blue)",
) -> Path:
    """Eval-Bar style win-probability-by-minute timeline with event annotations.

    ``timeline`` needs columns ``minute`` and ``win_prob``.  ``events`` accepts
    dicts ``{"minute": 10.5, "label": "Dragon", "team": "blue"|"red"}`` or
    tuples ``(minute, label[, team])``.
    """
    frame = pd.DataFrame(timeline).copy()
    if "minute" not in frame.columns or "win_prob" not in frame.columns:
        raise ValueError("timeline must contain 'minute' and 'win_prob' columns")
    frame["minute"] = pd.to_numeric(frame["minute"], errors="coerce")
    frame["win_prob"] = pd.to_numeric(frame["win_prob"], errors="coerce")
    frame = frame.dropna(subset=["minute", "win_prob"]).sort_values("minute", kind="mergesort")
    if len(frame) < 2:
        raise ValueError("timeline needs at least 2 valid rows")
    minutes = frame["minute"].to_numpy(dtype=float)
    probs = np.clip(frame["win_prob"].to_numpy(dtype=float), 0.0, 1.0)

    parsed_events: list[dict[str, Any]] = []
    for event in events or []:
        if isinstance(event, Mapping):
            minute = float(event.get("minute", 0.0))
            label = str(event.get("label", "Event"))
            team = str(event.get("team", "")).lower() or None
        else:
            seq = list(event)
            minute = float(seq[0])
            label = str(seq[1]) if len(seq) > 1 else "Event"
            team = str(seq[2]).lower() if len(seq) > 2 and seq[2] else None
        parsed_events.append({"minute": minute, "label": label, "team": team})
    parsed_events.sort(key=lambda e: e["minute"])

    def event_color(team: str | None) -> str:
        if team == "blue":
            return PRIMARY
        if team == "red":
            return DANGER
        return ACCENT

    with _style_context():
        fig, ax = plt.subplots(figsize=(12.4, 5.9))
        ax.fill_between(
            minutes,
            0.5,
            probs,
            where=probs >= 0.5,
            interpolate=True,
            color=PRIMARY,
            alpha=0.20,
            label="Blue advantage",
            zorder=1,
        )
        ax.fill_between(
            minutes,
            0.5,
            probs,
            where=probs < 0.5,
            interpolate=True,
            color=DANGER,
            alpha=0.18,
            label="Red advantage",
            zorder=1,
        )
        ax.plot(minutes, probs, color=INK, linewidth=2.5, zorder=4, label="Win probability (Blue)")
        ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
        ax.set_xlim(min(minutes), max(max(minutes), 1.0))
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Match minute")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)

        levels = [0.94, 0.80, 0.87, 0.72, 0.94, 0.80, 0.87, 0.72]
        for i, event in enumerate(parsed_events):
            minute = float(np.clip(event["minute"], minutes.min(), minutes.max()))
            probability = float(np.interp(minute, minutes, probs))
            color = event_color(event["team"])
            ax.axvline(minute, color=color, linestyle=":", linewidth=1.3, alpha=0.65, zorder=2)
            ax.scatter(
                [minute],
                [probability],
                s=52,
                color=color,
                edgecolor="white",
                linewidth=1.2,
                zorder=7,
            )
            level = levels[i % len(levels)]
            ax.annotate(
                f"{event['label']}\n{minute:.0f}′",
                xy=(minute, probability),
                xytext=(minute, level),
                ha="center",
                va="bottom",
                fontsize=8.4,
                color=INK,
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    facecolor="#FFFFFF",
                    edgecolor=color,
                    linewidth=1.0,
                    alpha=0.95,
                ),
                arrowprops=dict(arrowstyle="-", color=color, linewidth=1.1, alpha=0.8),
                zorder=8,
                annotation_clip=False,
            )
        final_prob = float(probs[-1])
        ax.scatter([minutes[-1]], [final_prob], s=60, color=PRIMARY, edgecolor="white", linewidth=1.4, zorder=9)
        ax.text(
            0.995,
            0.03,
            f"Final: {final_prob * 100:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=PRIMARY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=PRIMARY, alpha=0.95),
            zorder=10,
        )
        handles = [
            Line2D([0], [0], color=INK, linewidth=2.5, label="Win probability (Blue)"),
            Patch(facecolor=PRIMARY, alpha=0.25, label="Blue above 50%"),
            Patch(facecolor=DANGER, alpha=0.25, label="Red above 50%"),
            Line2D([0], [0], color=ACCENT, linestyle=":", linewidth=1.5, marker="o", markersize=6, label="Key event"),
        ]
        ax.legend(handles=handles, loc="lower left", ncol=2, fontsize=8.8)
        _title(
            ax,
            title or "Eval Bar: win probability by minute",
            subtitle
            or "Template for VAEP / timeline models — annotate key events (First Blood, Dragon, Baron, Elder…)",
        )
        fig.tight_layout()
        return _save(fig, out_path)


def timeline_template_data(seed: int = 7) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Synthetic example timeline + events used for the timeline template."""
    rng = np.random.default_rng(seed)
    knots_min = np.array([0, 4, 7, 11, 15, 19, 23, 27, 31, 35], dtype=float)
    knots_prob = np.array([0.50, 0.45, 0.60, 0.56, 0.63, 0.58, 0.75, 0.79, 0.88, 0.94], dtype=float)
    minutes = np.arange(0, 36, 1.0)
    probs = np.interp(minutes, knots_min, knots_prob) + rng.normal(0, 0.012, size=len(minutes))
    probs = np.clip(probs, 0.03, 0.97)
    probs[0] = 0.50
    timeline = pd.DataFrame({"minute": minutes, "win_prob": probs})
    events = [
        {"minute": 5.0, "label": "First Blood", "team": "blue"},
        {"minute": 10.5, "label": "Dragon", "team": "blue"},
        {"minute": 16.0, "label": "Rift Herald", "team": "red"},
        {"minute": 22.0, "label": "Baron Nashor", "team": "blue"},
        {"minute": 28.5, "label": "Inhibitor", "team": "blue"},
        {"minute": 32.5, "label": "Elder Dragon", "team": "blue"},
    ]
    return timeline, events


def plot_timeline_template(out_path: str | Path | None = None) -> Path:
    """Save a ready-made Eval Bar timeline template figure."""
    timeline, events = timeline_template_data()
    return plot_win_probability_timeline(
        timeline,
        out_path=out_path,
        events=events,
        title="Timeline template (Eval Bar): win probability by minute",
        subtitle="TEMPLATE for VAEP/timeline models — fill with a real match timeline and key events",
    )


# ---------------------------------------------------------------------------
# 7. Data scaling curves (metrics vs n_train_matches)
# ---------------------------------------------------------------------------

_SCALING_PANELS: list[tuple[str, str]] = [
    ("win_roc_auc", "Win ROC-AUC  ↑"),
    ("adjacent_tier_auc", "Adjacent-tier AUC  ↑"),
    ("rank_spearman", "Rank Spearman ρ  ↑"),
    ("split_half_r", "Split-Half r  ↑"),
    ("teammate_corr", "Teammate corr (≈ 0 honest)"),
    ("within_tier_teammate_corr", "Within-tier teammate corr (≈ 0 honest)"),
]


def _scaling_family(row: Mapping[str, Any]) -> str:
    family = str(row.get("model_family") or "").strip().lower()
    if family in {"stage25_logreg", "stage25_early_logreg"}:
        return "stage25_logreg"
    if family in {
        "stage25_lightgbm",
        "stage25_lgbm",
        "stage25_early_lightgbm",
        "stage25_early_lgbm",
    }:
        return "stage25_lightgbm"
    if family in {"logreg", "logistic", "logisticregression"}:
        return "logreg"
    if family in {"lightgbm", "lgbm"}:
        return "lightgbm"
    if family in {"cpi", "benchmark_cpi", "cpi_benchmark"}:
        return "cpi"
    name = str(
        row.get("model_name") or row.get("model") or row.get("name") or ""
    ).strip().lower()
    if "logreg" in name or "logistic" in name:
        return "logreg"
    if "lgbm" in name or "lightgbm" in name:
        return "lightgbm"
    if "cpi" in name or "benchmark" in name:
        return "cpi"
    return family or name or "other"


def plot_scaling_curves(
    records: pd.DataFrame | Sequence[Mapping[str, Any]],
    out_path: str | Path | None = None,
    *,
    title: str = "Data Scaling Curves: metric vs train size",
    subtitle: str | None = None,
    dataset_tag: str | None = None,
) -> Path:
    """2x2 summary plot of metrics vs ``n_train_matches``.

    Lines: LogReg (solid), LightGBM (solid), Benchmark #0 CPI (dashed
    horizontal reference).  ``teammate_corr`` gets an extra dotted 0.0 line.
    """
    frame = (
        records.copy()
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(list(records or []))
    )
    if frame.empty:
        raise ValueError("scaling records are empty")
    if "n_train_matches" not in frame.columns:
        raise ValueError("scaling records must contain 'n_train_matches'")
    frame = frame.copy()
    frame["n_train_matches"] = pd.to_numeric(frame["n_train_matches"], errors="coerce")
    if "model_family" not in frame.columns:
        frame["model_family"] = ""
    families = frame.apply(
        lambda row: _scaling_family(row.to_dict()), axis=1
    )
    frame["_family"] = families

    family_labels = {
        "logreg": "LogReg (Stage 1 baseline)",
        "lightgbm": "LightGBM (Stage 1 baseline)",
        "stage25_logreg": "Stage 2.5 early-clean LogReg",
        "stage25_lightgbm": "Stage 2.5 early-clean LightGBM",
        "cpi": "Benchmark #0 CPI",
    }
    family_colors = {
        "logreg": PRIMARY,
        "lightgbm": SECONDARY,
        "stage25_logreg": VIOLET,
        "stage25_lightgbm": DANGER,
        "cpi": ACCENT,
    }
    sub_text = subtitle or (
        "Frozen Pinned Eval Set (test stratified + stability); "
        "X = number of train matches"
        + (f" | dataset={dataset_tag}" if dataset_tag else "")
    )

    with _style_context():
        fig, axes = plt.subplots(2, 3, figsize=(19.2, 9.6))
        for ax, (metric, panel_title) in zip(axes.ravel(), _SCALING_PANELS):
            plotted_any = False
            if metric in frame.columns:
                frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
            else:
                frame[metric] = np.nan

            # Benchmark #0 CPI -> horizontal dashed reference line.
            cpi_rows = frame[
                (frame["_family"] == "cpi") & frame[metric].notna()
            ]
            if not cpi_rows.empty:
                cpi_value = float(cpi_rows[metric].iloc[0])
                ax.axhline(
                    cpi_value,
                    color=family_colors["cpi"],
                    linestyle="--",
                    linewidth=1.9,
                    label=f"{family_labels['cpi']} ({cpi_value:.3f})",
                    zorder=2,
                )
                plotted_any = True

            # Models: order known families first, then any extras.
            known_order = [
                "logreg",
                "lightgbm",
                "stage25_logreg",
                "stage25_lightgbm",
            ]
            extra_families = sorted(
                set(frame["_family"].unique().tolist()) - set(known_order) - {"cpi"}
            )
            palette = [VIOLET, DANGER, "#06B6D4", "#EC4899", "#84CC16"]
            for idx, family in enumerate(known_order + extra_families):
                sub = frame[frame["_family"] == family].copy()
                if sub.empty:
                    continue
                sub = sub.dropna(subset=["n_train_matches", metric])
                if sub.empty:
                    continue
                sub = sub.sort_values("n_train_matches", kind="mergesort")
                # Multiple runs with same x -> average for a clean curve.
                grouped = sub.groupby("n_train_matches", as_index=False)[metric].mean()
                color = family_colors.get(
                    family, palette[idx % len(palette)]
                )
                label = family_labels.get(
                    family,
                    str(sub.get("model_name", family).iloc[0])
                    if "model_name" in sub.columns
                    else family,
                )
                ax.plot(
                    grouped["n_train_matches"].to_numpy(dtype=float),
                    grouped[metric].to_numpy(dtype=float),
                    marker="o",
                    markersize=6,
                    linewidth=2.2,
                    color=color,
                    label=label,
                    zorder=4,
                )
                plotted_any = True

            if metric in {"teammate_corr", "within_tier_teammate_corr"}:
                ax.axhline(
                    0.0,
                    color=MUTED,
                    linestyle=":",
                    linewidth=1.4,
                    label="Ideal independence (0.0)",
                    zorder=1,
                )

            if not plotted_any:
                if metric == "split_half_r":
                    msg = "No stability data yet\n(stability_eval is empty)"
                else:
                    msg = "No data yet"
                ax.text(
                    0.5,
                    0.5,
                    msg,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    color=MUTED,
                )

            ax.set_title(panel_title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
            ax.set_xlabel("n_train_matches")
            ax.set_ylabel(metric)
            ax.grid(axis="x", visible=False)
            if plotted_any or metric in {"teammate_corr", "within_tier_teammate_corr"}:
                ax.legend(loc="best", fontsize=8.2)

        fig.suptitle(title, x=0.02, y=0.995, ha="left", fontsize=16, fontweight="bold", color=INK)
        fig.text(0.02, 0.962, sub_text, ha="left", va="top", fontsize=9.4, color=MUTED)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], h_pad=2.0, w_pad=1.6)
        return _save(fig, out_path)
