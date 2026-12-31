"""10-player match tensors for Stage 3 graph / set models.

Node order is fixed: ``[blue TOP..SUPPORT, red TOP..SUPPORT]`` (10 nodes).
Features come from clean per-player Stage 2.6 columns (early-clean individual,
pre-15m timeline, role Z-scores) plus DataDragon champion attributes
(``champ_attack_range``, ``champ_is_melee``, ``champ_tag_primary``,
``champ_partype``).  No team totals, no ``tier`` / outcome proxies.

Edges ``(N, 10, 10, 7)`` are built from ``timeline_events`` and
``timeline_frames``:

* directed champion kills ``i -> j`` (and backward);
* symmetric assist collaboration count ``i <-> j``;
* direct lane opponent indicator (1/0);
* same-team indicator;
* proximity / roam presence over minutes 2..14 (share of valid minutes with
  distance ``<= 2500`` map units);
* self-loop indicator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.features import (
    CLEAN_INDIVIDUAL_EARLY_NUMERIC,
    STAGE26_ROLE_Z_NUMERIC,
    STAGE26_TIMELINE_NUMERIC,
    stage3_macro_feature_names,
)
from src.timeline_features import TIMELINE_EARLY_FEATURES

from .stage3_common import ROLE_ORDER, ROLE_TO_INDEX, assert_no_leaky_feature_names
from .temporal_data import _node_positions, _pid_array, load_parquet_for_matches

GRAPH_FEATURE_NUMERIC: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *CLEAN_INDIVIDUAL_EARLY_NUMERIC,
            *TIMELINE_EARLY_FEATURES,
            *STAGE26_TIMELINE_NUMERIC,
            *STAGE26_ROLE_Z_NUMERIC,
        ]
    )
)
# STAGE26_TIMELINE_NUMERIC == TIMELINE_EARLY_FEATURES; dict.fromkeys dedups.

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "kills_forward",
    "kills_backward",
    "assists_sym",
    "lane_opponent",
    "same_team",
    "proximity_0_15",
    "is_self",
)
EDGE_FEATURE_DIM: int = len(EDGE_FEATURE_NAMES)  # 7
PROXIMITY_RADIUS: float = 2500.0
PROXIMITY_MIN_MINUTE: int = 2
PROXIMITY_MAX_MINUTE: int = 14

_CHAMP_TAG_CATEGORIES: tuple[str, ...] = (
    "Fighter",
    "Mage",
    "Assassin",
    "Marksman",
    "Support",
    "Tank",
)
_CHAMP_PARTYPE_CATEGORIES: tuple[str, ...] = (
    "Mana",
    "Energy",
    "None",
    "Rage",
    "Courage",
    "Shield",
    "Fury",
    "Ferocity",
    "Blood Well",
    "Heat",
    "Flow",
    "Health",
    "ManaRage",
    "Grit",
)


@dataclass
class GraphTensors:
    match_ids: list[str]
    x: np.ndarray  # (N, 10, F_raw)
    edge: np.ndarray  # (N, 10, 10, 7)
    role_ids: np.ndarray  # (N, 10) int64
    champ_ids: np.ndarray  # (N, 10) int64
    y: np.ndarray  # (N,) float32 blue win
    node_row_pos: np.ndarray  # (N, 10) int64 positions in the input frame
    feature_names: list[str]
    champion_vocab: dict[int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_matches(self) -> int:
        return len(self.match_ids)

    def subset(self, indices: Sequence[int] | np.ndarray) -> "GraphTensors":
        idx = np.asarray(indices, dtype=int)
        return GraphTensors(
            match_ids=[self.match_ids[i] for i in idx],
            x=self.x[idx].copy(),
            edge=self.edge[idx].copy(),
            role_ids=self.role_ids[idx].copy(),
            champ_ids=self.champ_ids[idx].copy(),
            y=self.y[idx].copy(),
            node_row_pos=self.node_row_pos[idx].copy(),
            feature_names=list(self.feature_names),
            champion_vocab=dict(self.champion_vocab),
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# Feature / champion attributes / normalization
# ---------------------------------------------------------------------------


def graph_feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    """Static clean/early/process features + optional present macro columns.

    ``df`` is optional for backwards compatibility; when passed, Stage 3
    macro columns (raw + role Z twins) are appended ONLY if present, so an
    older snapshot without them yields the exact same static feature list.
    """
    cols = list(GRAPH_FEATURE_NUMERIC)
    if df is not None:
        for col in stage3_macro_feature_names(df):
            if col not in cols:
                cols.append(col)
    assert_no_leaky_feature_names(cols)
    return cols


def build_champion_attribute_table(pm: pd.DataFrame) -> pd.DataFrame:
    """Build a champion_id-indexed DataDragon attribute table from player_match.

    The parquet extractor stores DataDragon-derived columns
    ``champ_attack_range``, ``champ_is_melee``, ``champ_tag_primary`` and
    ``champ_partype``; if they are missing the table is all zeros (synthetic
    smoke data still works).
    """
    if "champion_id" not in pm.columns:
        return pd.DataFrame()
    work = pm.drop_duplicates(subset=["champion_id"], keep="first").copy()
    work["champion_id"] = pd.to_numeric(work["champion_id"], errors="coerce")
    work = work[work["champion_id"].notna()].copy()
    work["champion_id"] = work["champion_id"].astype(int)
    out = pd.DataFrame(index=work["champion_id"].to_numpy())
    out.index.name = "champion_id"

    if "champ_attack_range" in work.columns:
        ar = pd.to_numeric(work["champ_attack_range"], errors="coerce").fillna(350.0)
        out["champ_attr_attack_range"] = (ar / 650.0).clip(0.0, 1.5).to_numpy(dtype=np.float32)
    else:
        out["champ_attr_attack_range"] = 350.0 / 650.0

    if "champ_is_melee" in work.columns:
        raw = work["champ_is_melee"]
        if raw.dtype == bool:
            melee = raw.to_numpy(dtype=bool)
        else:
            melee = raw.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "t"]).to_numpy()
        out["champ_attr_is_melee"] = melee.astype(np.float32)
    else:
        out["champ_attr_is_melee"] = 0.0

    if "champ_tag_primary" in work.columns:
        tags = work["champ_tag_primary"].astype(str).str.strip()
        for tag in _CHAMP_TAG_CATEGORIES:
            out[f"champ_tag_{tag}"] = tags.eq(tag).to_numpy(dtype=np.float32)
    else:
        for tag in _CHAMP_TAG_CATEGORIES:
            out[f"champ_tag_{tag}"] = 0.0

    if "champ_partype" in work.columns:
        part = work["champ_partype"].astype(str).str.strip()
        for ptype in _CHAMP_PARTYPE_CATEGORIES:
            out[f"champ_partype_{ptype.replace(' ', '_')}"] = part.eq(ptype).to_numpy(
                dtype=np.float32
            )
    else:
        for ptype in _CHAMP_PARTYPE_CATEGORIES:
            out[f"champ_partype_{ptype.replace(' ', '_')}"] = 0.0
    return out


def champion_attribute_columns() -> list[str]:
    cols = ["champ_attr_attack_range", "champ_attr_is_melee"]
    cols += [f"champ_tag_{tag}" for tag in _CHAMP_TAG_CATEGORIES]
    cols += [f"champ_partype_{p.replace(' ', '_')}" for p in _CHAMP_PARTYPE_CATEGORIES]
    return cols


def fit_node_normalizer(x_train: np.ndarray) -> dict[str, np.ndarray]:
    """Median impute + standardization stats from train node features only."""
    x = np.asarray(x_train, dtype=np.float32).reshape(-1, np.asarray(x_train).shape[-1])
    med = np.nanmedian(x, axis=0)
    med = np.nan_to_num(med, nan=0.0).astype(np.float32)
    filled = np.where(np.isnan(x), med[None, :], x)
    mean = np.nanmean(filled, axis=0).astype(np.float32)
    scale = np.nanstd(filled, axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    return {"median": med, "mean": mean, "scale": scale}


def transform_node_features(x: np.ndarray, normalizer: dict[str, np.ndarray]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    med = normalizer["median"]
    mean = normalizer["mean"]
    scale = normalizer["scale"]
    arr = np.where(np.isnan(arr), med[None, None, :], arr)
    arr = (arr - mean[None, None, :]) / scale[None, None, :]
    return np.clip(arr, -8.0, 8.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Edge construction
# ---------------------------------------------------------------------------


def _lane_and_team_matrices() -> tuple[np.ndarray, np.ndarray]:
    lane = np.zeros((10, 10), dtype=np.float32)
    for r in range(5):
        lane[r, r + 5] = 1.0
        lane[r + 5, r] = 1.0
    same = np.zeros((10, 10), dtype=np.float32)
    same[:5, :5] = 1.0
    same[5:, 5:] = 1.0
    return lane, same


def _pid_map_from_pm(pm: pd.DataFrame, mid_to_idx: dict[str, int]) -> pd.DataFrame:
    work = pm.copy()
    work["_mid"] = work["match_id"].astype(str)
    work = work[work["_mid"].isin(mid_to_idx)].copy()
    _blue, node = _node_positions(work)
    if "participant_id" not in work.columns:
        return pd.DataFrame(columns=["match_id", "_pid", "node"])
    out = pd.DataFrame(
        {
            "match_id": work["_mid"].to_numpy(),
            "_pid": _pid_array(work["participant_id"]).to_numpy(),
            "node": node.astype(int),
        }
    ).drop_duplicates(subset=["match_id", "_pid"], keep="last")
    return out


def compute_proximity_features(
    frames: pd.DataFrame | None,
    n_matches: int,
    mid_to_idx: dict[str, int],
    pid_map: pd.DataFrame,
) -> np.ndarray:
    """Pairwise proximity presence share over minutes 2..14 (<= 2500 units)."""
    prox = np.zeros((n_matches, 10, 10), dtype=np.float32)
    if frames is None or frames.empty:
        prox[:, np.arange(10), np.arange(10)] = 1.0
        return prox
    fr = frames.copy()
    fr["_mid"] = fr["match_id"].astype(str)
    fr = fr[fr["_mid"].isin(mid_to_idx)].copy()
    if fr.empty:
        prox[:, np.arange(10), np.arange(10)] = 1.0
        return prox
    fr["_m"] = fr["_mid"].map(mid_to_idx).astype(int)
    fr["minute"] = pd.to_numeric(fr["minute"], errors="coerce")
    fr = fr[
        fr["minute"].between(float(PROXIMITY_MIN_MINUTE), float(PROXIMITY_MAX_MINUTE))
    ].copy()
    if fr.empty:
        prox[:, np.arange(10), np.arange(10)] = 1.0
        return prox
    fr["minute"] = fr["minute"].astype(int)
    fr["_pid"] = _pid_array(fr["participant_id"]).to_numpy()
    fr = fr.merge(pid_map, on=["match_id", "_pid"], how="inner")
    fr["pos_x"] = pd.to_numeric(fr["pos_x"], errors="coerce")
    fr["pos_y"] = pd.to_numeric(fr["pos_y"], errors="coerce")
    fr = fr.dropna(subset=["pos_x", "pos_y"])
    n_slots = PROXIMITY_MAX_MINUTE - PROXIMITY_MIN_MINUTE + 1
    pos = np.full((n_matches, n_slots, 10, 2), np.nan, dtype=np.float32)
    slot = (fr["minute"].to_numpy(dtype=int) - PROXIMITY_MIN_MINUTE).clip(0, n_slots - 1)
    m_arr = fr["_m"].to_numpy(dtype=int)
    n_arr = fr["node"].to_numpy(dtype=int)
    pos[m_arr, slot, n_arr, 0] = fr["pos_x"].to_numpy(dtype=np.float32)
    pos[m_arr, slot, n_arr, 1] = fr["pos_y"].to_numpy(dtype=np.float32)
    valid = ~np.isnan(pos[:, :, :, 0]) & ~np.isnan(pos[:, :, :, 1])
    pos0 = np.nan_to_num(pos, nan=0.0)
    chunk = 512
    radius2 = np.float32(PROXIMITY_RADIUS ** 2)
    for start in range(0, n_matches, chunk):
        sl = slice(start, min(start + chunk, n_matches))
        p = pos0[sl]  # (B, S, 10, 2)
        v = valid[sl]  # (B, S, 10)
        diff = p[:, :, :, None, :] - p[:, :, None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)  # (B, S, 10, 10)
        both = v[:, :, :, None] & v[:, :, None, :]
        close = (dist2 <= radius2) & both
        denom = both.sum(axis=1).astype(np.float32)
        num = close.sum(axis=1).astype(np.float32)
        out = np.where(denom > 0, num / np.maximum(denom, 1.0), 0.0)
        prox[sl] = out.astype(np.float32)
    prox[:, np.arange(10), np.arange(10)] = 1.0
    return prox


def compute_interaction_counts(
    events: pd.DataFrame | None,
    n_matches: int,
    mid_to_idx: dict[str, int],
    pid_map: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Directed kill counts ``(N,10,10)`` and symmetric assist counts ``(N,10,10)``."""
    kills = np.zeros((n_matches, 10, 10), dtype=np.float32)
    assists = np.zeros((n_matches, 10, 10), dtype=np.float32)
    if events is None or events.empty:
        return kills, assists
    ev = events.copy()
    ev = ev[ev["event_type"].astype(str) == "CHAMPION_KILL"].copy()
    ev["match_id"] = ev["match_id"].astype(str)
    ev = ev[ev["match_id"].isin(mid_to_idx)].copy()
    if ev.empty:
        return kills, assists
    ev["_m"] = ev["match_id"].map(mid_to_idx).astype(int)
    ev["_eid"] = np.arange(len(ev))
    ev["_pid_actor"] = _pid_array(ev["actor_pid"]).to_numpy()
    ev["_pid_victim"] = _pid_array(ev["victim_pid"]).to_numpy()
    amap = pid_map.rename(columns={"_pid": "_pid_actor", "node": "actor_node"})
    vmap = pid_map.rename(columns={"_pid": "_pid_victim", "node": "victim_node"})
    ev = ev.merge(amap, on=["match_id", "_pid_actor"], how="left")
    ev = ev.merge(vmap, on=["match_id", "_pid_victim"], how="left")
    a = ev["actor_node"].fillna(-1).to_numpy(dtype=int)
    v = ev["victim_node"].fillna(-1).to_numpy(dtype=int)
    m = ev["_m"].to_numpy(dtype=int)
    ok = (a >= 0) & (a < 10) & (v >= 0) & (v < 10)
    if ok.any():
        np.add.at(kills, (m[ok], a[ok], v[ok]), 1.0)

    # Assist node lists via explode + merge.
    assist_map: dict[int, list[int]] = {}
    exploded = ev[["_eid", "match_id", "assist_pids"]].explode("assist_pids")
    exploded = exploded[exploded["assist_pids"].notna()].copy()
    if not exploded.empty:
        exploded["_pid_a"] = _pid_array(exploded["assist_pids"]).to_numpy()
        amap2 = pid_map.rename(columns={"_pid": "_pid_a", "node": "_anode"})
        exploded = exploded.merge(amap2, on=["match_id", "_pid_a"], how="left")
        exploded = exploded[exploded["_anode"].notna()]
        for eid, grp in exploded.groupby("_eid", sort=False)["_anode"]:
            assist_map[int(eid)] = [int(x) for x in grp.tolist()]
    m_list = m.tolist()
    a_list = a.tolist()
    for i in range(len(ev)):
        nodes = assist_map.get(i)
        if not nodes:
            continue
        mm = m_list[i]
        aa = a_list[i]
        # Actor <-> assister collaboration.
        if 0 <= aa < 10:
            for x in nodes:
                if 0 <= x < 10:
                    assists[mm, aa, x] += 1.0
                    assists[mm, x, aa] += 1.0
        # Assister <-> assister collaboration.
        unique_nodes = sorted({x for x in nodes if 0 <= x < 10})
        for p in range(len(unique_nodes)):
            for q in range(p + 1, len(unique_nodes)):
                x, y = unique_nodes[p], unique_nodes[q]
                assists[mm, x, y] += 1.0
                assists[mm, y, x] += 1.0
    return kills, assists


def build_edge_tensor(
    frames: pd.DataFrame | None,
    events: pd.DataFrame | None,
    pm: pd.DataFrame,
    match_ids: Sequence[str],
) -> np.ndarray:
    match_ids = [str(m) for m in match_ids]
    mid_to_idx = {m: i for i, m in enumerate(match_ids)}
    n = len(match_ids)
    pid_map = _pid_map_from_pm(pm, mid_to_idx)
    prox = compute_proximity_features(frames, n, mid_to_idx, pid_map)
    kills, assists = compute_interaction_counts(events, n, mid_to_idx, pid_map)
    lane, same = _lane_and_team_matrices()
    edge = np.zeros((n, 10, 10, EDGE_FEATURE_DIM), dtype=np.float32)
    edge[:, :, :, 0] = np.log1p(kills)
    edge[:, :, :, 1] = np.log1p(np.swapaxes(kills, 1, 2))
    edge[:, :, :, 2] = np.log1p(assists)
    edge[:, :, :, 3] = lane[None, :, :]
    edge[:, :, :, 4] = same[None, :, :]
    edge[:, :, :, 5] = prox
    eye = np.eye(10, dtype=np.float32)
    edge[:, :, :, 6] = eye[None, :, :]
    return edge


# ---------------------------------------------------------------------------
# Main graph tensor builder
# ---------------------------------------------------------------------------

GRAPH_FRAME_COLUMNS: tuple[str, ...] = (
    "match_id",
    "minute",
    "participant_id",
    "pos_x",
    "pos_y",
)
GRAPH_EVENT_COLUMNS: tuple[str, ...] = (
    "match_id",
    "timestamp_ms",
    "event_type",
    "actor_pid",
    "victim_pid",
    "assist_pids",
)


def load_graph_timeline_tables(
    frames_path: str | Path | None,
    events_path: str | Path | None,
    match_ids: Sequence[str],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    frames = None
    events = None
    if frames_path is not None and Path(frames_path).exists():
        frames = load_parquet_for_matches(frames_path, GRAPH_FRAME_COLUMNS, match_ids)
        if not frames.empty and "minute" in frames.columns:
            minute = pd.to_numeric(frames["minute"], errors="coerce")
            frames = frames[
                minute.between(float(PROXIMITY_MIN_MINUTE), float(PROXIMITY_MAX_MINUTE))
            ].copy()
    if events_path is not None and Path(events_path).exists():
        events = load_parquet_for_matches(
            events_path,
            GRAPH_EVENT_COLUMNS,
            match_ids,
            event_types=("CHAMPION_KILL",),
        )
    return frames, events


def build_champion_vocab(pm: pd.DataFrame) -> dict[int, int]:
    if "champion_id" not in pm.columns:
        return {}
    ids = pd.to_numeric(pm["champion_id"], errors="coerce").dropna().astype(int).unique()
    return {int(cid): i + 1 for i, cid in enumerate(sorted(ids.tolist()))}


def build_graph_tensors(
    frame: pd.DataFrame,
    match_ids: Sequence[str],
    *,
    frames: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    feature_columns: Sequence[str] | None = None,
    attrs_table: pd.DataFrame | None = None,
    champion_vocab: dict[int, int] | None = None,
) -> GraphTensors:
    """Assemble node/edge tensors for ``match_ids`` from Stage 2.6 frame."""
    match_ids = [str(m) for m in match_ids]
    n = len(match_ids)
    if n == 0:
        raise ValueError("match_ids is empty")
    mid_to_idx = {m: i for i, m in enumerate(match_ids)}
    base_cols = list(feature_columns) if feature_columns is not None else graph_feature_columns()
    if attrs_table is None:
        attrs_table = build_champion_attribute_table(frame)
    attr_cols = list(attrs_table.columns) if len(attrs_table) else []
    feature_names = list(base_cols) + attr_cols
    if champion_vocab is None:
        champion_vocab = build_champion_vocab(frame)
    n_champs = len(champion_vocab) + 1

    fr = frame.copy()
    fr["_mid"] = fr["match_id"].astype(str)
    fr = fr[fr["_mid"].isin(mid_to_idx)].reset_index(drop=True)
    # Positions in the ORIGINAL frame (before reset) are needed to map scores.
    orig_positions = np.flatnonzero(frame["match_id"].astype(str).isin(mid_to_idx).to_numpy())
    _blue, node = _node_positions(fr)
    m_arr = fr["_mid"].map(mid_to_idx).to_numpy(dtype=int)
    role_arr = fr["position"].astype(str).str.strip().str.upper().map(ROLE_TO_INDEX).fillna(0).to_numpy(dtype=int) if "position" in fr.columns else np.zeros(len(fr), dtype=int)

    f_raw = np.zeros((n, 10, len(feature_names)), dtype=np.float32)
    role_ids = np.zeros((n, 10), dtype=np.int64)
    champ_ids = np.zeros((n, 10), dtype=np.int64)
    node_row_pos = np.full((n, 10), -1, dtype=np.int64)
    y = np.full(n, 0.5, dtype=np.float32)

    base_vals = np.zeros((len(fr), len(base_cols)), dtype=np.float32)
    for j, col in enumerate(base_cols):
        if col in fr.columns:
            base_vals[:, j] = pd.to_numeric(fr[col], errors="coerce").to_numpy(dtype=np.float32)
    attr_vals = np.zeros((len(fr), len(attr_cols)), dtype=np.float32)
    if attr_cols and len(attrs_table) and "champion_id" in fr.columns:
        ch_ids = pd.to_numeric(fr["champion_id"], errors="coerce")
        lookup = attrs_table.reindex(ch_ids.to_numpy(dtype=float))
        attr_vals = lookup.to_numpy(dtype=np.float32)
        attr_vals = np.nan_to_num(attr_vals, nan=0.0)
    all_vals = np.concatenate([base_vals, attr_vals], axis=1) if attr_cols else base_vals
    if "champion_id" in fr.columns:
        ch_ids_int = pd.to_numeric(fr["champion_id"], errors="coerce").fillna(-1).astype(int).to_numpy()
    else:
        ch_ids_int = np.full(len(fr), -1, dtype=int)

    for i in range(len(fr)):
        m = int(m_arr[i])
        nd = int(node[i])
        if not (0 <= nd < 10):
            continue
        f_raw[m, nd] = all_vals[i]
        role_ids[m, nd] = int(role_arr[i])
        champ_ids[m, nd] = int(champion_vocab.get(int(ch_ids_int[i]), 0))
        node_row_pos[m, nd] = int(orig_positions[i])
    if "win" in fr.columns:
        win = pd.to_numeric(fr["win"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        for m in range(n):
            rows = np.flatnonzero(m_arr == m)
            blue_rows = rows[node[rows] < 5]
            if len(blue_rows):
                y[m] = float(win[blue_rows].mean())

    edge = build_edge_tensor(frames, events, fr, match_ids)
    return GraphTensors(
        match_ids=match_ids,
        x=f_raw,
        edge=edge,
        role_ids=role_ids,
        champ_ids=champ_ids,
        y=y,
        node_row_pos=node_row_pos,
        feature_names=feature_names,
        champion_vocab=dict(champion_vocab),
        meta={
            "n_matches": n,
            "n_features": len(feature_names),
            "base_features": base_cols,
            "champion_attribute_features": attr_cols,
            "edge_features": list(EDGE_FEATURE_NAMES),
            "n_champions": int(n_champs),
            "proximity_radius": PROXIMITY_RADIUS,
            "proximity_minutes": [PROXIMITY_MIN_MINUTE, PROXIMITY_MAX_MINUTE],
        },
    )


def build_replacement_pools(
    x_train: np.ndarray,
    role_ids_train: np.ndarray,
    champ_ids_train: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    """Per-role train pools for Leave-One-Out Counterfactual Masking."""
    n = x_train.shape[0]
    x_flat = x_train.reshape(n * 10, -1)
    r_flat = role_ids_train.reshape(n * 10)
    c_flat = champ_ids_train.reshape(n * 10)
    pools: dict[int, dict[str, np.ndarray]] = {}
    for role in range(5):
        mask = r_flat == role
        if not mask.any():
            pools[role] = {"x": x_flat[:1].copy(), "champ": c_flat[:1].copy()}
        else:
            pools[role] = {"x": x_flat[mask].astype(np.float32), "champ": c_flat[mask].astype(np.int64)}
    return pools
