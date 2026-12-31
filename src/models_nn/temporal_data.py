"""Strictly causal minute/event tensors for Stage 3 temporal VAEP models.

Input: ``player_match`` (canonical rows), ``timeline_frames`` (minute snapshots)
and ``timeline_events`` (CHAMPION_KILL / ELITE_MONSTER_KILL / BUILDING_KILL).

Output is a :class:`TemporalData` bundle with, per match:

* ``states`` ``(N, T, 58)`` -- minute state ``S_t``: per-role blue-red diffs of
  gold/xp/cs/level (20), total team diffs (4), objective diffs
  (dragons/barons/heralds/voidgrubs/towers/inhibs, 6), game time ``t / 30.0``,
  deaths and shutdown bounty in minute ``t``, event counts, and local
  per-role gold/xp growth (used for quiet-minute VAEP attribution);
* ``event_features`` ``(N, E, 16)`` and continuous event times in minutes;
* ``events_long`` with exact participant node indices for attribution.

State at minute ``t`` is built exclusively from frames/events at minute ``<= t``
(forward-filled if a frame is missing), so no future information is read into
``S_{<=t}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .stage3_common import ROLE_TO_INDEX

EVENT_TYPES: tuple[str, ...] = (
    "CHAMPION_KILL",
    "ELITE_MONSTER_KILL",
    "BUILDING_KILL",
)
MONSTER_TYPES: tuple[str, ...] = (
    "DRAGON",
    "HORDE",
    "BARON_NASHOR",
    "RIFTHERALD",
)
BUILDING_TYPES: tuple[str, ...] = ("TOWER_BUILDING", "INHIBITOR_BUILDING")

EVENT_FEATURE_NAMES: tuple[str, ...] = (
    "type_kill",
    "type_elite",
    "type_building",
    "actor_team_signed",
    "victim_team_signed",
    "shutdown_bounty",
    "objective_bounty",
    "assist_count",
    *[f"monster_{m}" for m in MONSTER_TYPES],
    *[f"building_{b}" for b in BUILDING_TYPES],
    "pos_x",
    "pos_y",
)

STATE_FEATURE_NAMES: tuple[str, ...] = (
    *[f"gold_diff_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"xp_diff_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"cs_diff_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"level_diff_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    "team_total_gold_diff",
    "team_total_xp_diff",
    "team_total_cs_diff",
    "team_total_level_diff",
    "obj_dragons_diff",
    "obj_barons_diff",
    "obj_heralds_diff",
    "obj_grubs_diff",
    "obj_towers_diff",
    "obj_inhibs_diff",
    "game_time_t_30",
    "blue_deaths_minute",
    "red_deaths_minute",
    "blue_shutdown_bounty_minute",
    "red_shutdown_bounty_minute",
    "kills_count_minute",
    "elite_count_minute",
    "building_count_minute",
    *[f"blue_gold_growth_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"red_gold_growth_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"blue_xp_growth_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
    *[f"red_xp_growth_{role}" for role in ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")],
)
STATE_DIM: int = len(STATE_FEATURE_NAMES)  # 58
EVENT_FEATURE_DIM: int = len(EVENT_FEATURE_NAMES)  # 16

STATE_SLICES: dict[str, slice] = {
    "gold_diff": slice(0, 5),
    "xp_diff": slice(5, 10),
    "cs_diff": slice(10, 15),
    "level_diff": slice(15, 20),
    "team_total_diffs": slice(20, 24),
    "objectives": slice(24, 30),
    "game_time_t_30": slice(30, 31),
    "blue_deaths": slice(31, 32),
    "red_deaths": slice(32, 33),
    "blue_shutdown": slice(33, 34),
    "red_shutdown": slice(34, 35),
    "event_counts": slice(35, 38),
    "blue_gold_growth": slice(38, 43),
    "red_gold_growth": slice(43, 48),
    "blue_xp_growth": slice(48, 53),
    "red_xp_growth": slice(53, 58),
}

EVENT_LONG_COLUMNS: list[str] = [
    "match_idx",
    "event_pos",
    "timestamp_ms",
    "time_min",
    "event_type",
    "actor_node",
    "victim_node",
    "is_blue",
    "assist_nodes",
    "shutdown_bounty",
    "objective_bounty",
    "monster_type",
    "building_type",
    "pos_x",
    "pos_y",
]


@dataclass
class TemporalData:
    match_ids: list[str]
    states: np.ndarray  # (N, T, 58) float32
    state_times: np.ndarray  # (N, T) float32 minutes
    state_mask: np.ndarray  # (N, T) bool
    event_features: np.ndarray  # (N, E, 16) float32
    event_times: np.ndarray  # (N, E) float32 minutes (padding is large)
    event_mask: np.ndarray  # (N, E) bool
    y: np.ndarray  # (N,) float32: 1 = Blue win
    node_row_pos: np.ndarray  # (N, 10) int64 positions inside the passed pm
    events_long: pd.DataFrame | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_matches(self) -> int:
        return len(self.match_ids)

    def subset(self, indices: Sequence[int] | np.ndarray) -> "TemporalData":
        idx = np.asarray(indices, dtype=int)
        ev = None
        if self.events_long is not None:
            old_to_new = {int(o): i for i, o in enumerate(idx)}
            ev = self.events_long[self.events_long["match_idx"].isin(old_to_new)].copy()
            ev["match_idx"] = ev["match_idx"].map(old_to_new).astype(int)
        return TemporalData(
            match_ids=[self.match_ids[i] for i in idx],
            states=self.states[idx].copy(),
            state_times=self.state_times[idx].copy(),
            state_mask=self.state_mask[idx].copy(),
            event_features=self.event_features[idx].copy(),
            event_times=self.event_times[idx].copy(),
            event_mask=self.event_mask[idx].copy(),
            y=self.y[idx].copy(),
            node_row_pos=self.node_row_pos[idx].copy(),
            events_long=ev,
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _role_index(series: pd.Series) -> np.ndarray:
    values = series.astype(str).str.strip().str.upper().map(ROLE_TO_INDEX)
    return values.fillna(0).to_numpy(dtype=int)


def _node_positions(pm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return blue_flag and node index (0..9) for each row of ``pm``."""
    n = len(pm)
    role_idx = _role_index(pm["position"]) if "position" in pm.columns else np.zeros(n, int)
    if "side" in pm.columns:
        blue = pm["side"].astype(str).str.strip().str.lower().eq("blue").to_numpy()
    else:
        team = pd.to_numeric(pm.get("team_id"), errors="coerce")
        blue = team.eq(100).to_numpy()
    node = np.where(blue, 0, 5) + role_idx
    return blue, node.astype(int)


def _forward_fill_time(arr: np.ndarray) -> np.ndarray:
    """Fill NaN along axis=1 using only earlier time steps (causal ffill)."""
    out = arr.copy()
    for t in range(1, out.shape[1]):
        prev = out[:, t - 1]
        cur = out[:, t]
        fill = np.isnan(cur) & ~np.isnan(prev)
        if fill.any():
            cur[fill] = prev[fill]
    return out


def _empty_events(events: pd.DataFrame | None) -> pd.DataFrame:
    cols = [
        "match_id",
        "timestamp_ms",
        "event_type",
        "actor_pid",
        "victim_pid",
        "assist_pids",
        "shutdown_bounty",
        "objective_bounty",
        "monster_type",
        "building_type",
        "pos_x",
        "pos_y",
    ]
    if events is None:
        return pd.DataFrame(columns=cols)
    work = events.copy()
    for c in cols:
        if c not in work.columns:
            work[c] = None
    return work[cols]


def _assist_count(value: Any) -> int:
    if isinstance(value, (list, tuple, np.ndarray)):
        return int(len(value))
    return 0


def _pid_array(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").round().astype("Int64")


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------


def build_temporal_arrays(
    pm: pd.DataFrame,
    frames: pd.DataFrame,
    events: pd.DataFrame | None,
    match_ids: Sequence[str],
    *,
    max_minutes: int | None = None,
    max_events: int | None = None,
    keep_event_records: bool = True,
) -> TemporalData:
    """Build causal temporal tensors from loaded frames/events DataFrames."""
    match_ids = [str(m) for m in match_ids]
    n_matches = len(match_ids)
    if n_matches == 0:
        raise ValueError("match_ids is empty")
    mid_to_idx = {m: i for i, m in enumerate(match_ids)}

    pm = pm.reset_index(drop=True)
    pm_mid = pm["match_id"].astype(str)
    pm_sel = pm_mid.isin(mid_to_idx).to_numpy()
    pm_pos = np.flatnonzero(pm_sel)
    _blue, node_all = _node_positions(pm)

    node_row_pos = np.full((n_matches, 10), -1, dtype=np.int64)
    for pos in pm_pos:
        m = mid_to_idx[pm_mid.iat[pos]]
        nd = int(node_all[pos])
        if 0 <= nd < 10:
            node_row_pos[m, nd] = int(pos)

    if "participant_id" in pm.columns:
        pid_map = pd.DataFrame(
            {
                "match_id": pm_mid.iloc[pm_pos].to_numpy(),
                "participant_id": _pid_array(pm["participant_id"].iloc[pm_pos]).to_numpy(),
                "node": node_all[pm_pos].astype(int),
            }
        ).drop_duplicates(subset=["match_id", "participant_id"], keep="last")
    else:
        pid_map = pd.DataFrame(columns=["match_id", "participant_id", "node"])

    # ---- frames ----------------------------------------------------------
    fr = frames.copy()
    fr["_m"] = fr["match_id"].astype(str).map(mid_to_idx)
    fr = fr[fr["_m"].notna()].copy()
    fr["_m"] = fr["_m"].astype(int)
    fr["minute"] = pd.to_numeric(fr["minute"], errors="coerce")
    fr = fr[fr["minute"].notna()].copy()
    fr["minute"] = fr["minute"].astype(int).clip(lower=0)
    if fr.empty:
        raise ValueError("No timeline frames for the requested match ids")
    t_max = int(fr["minute"].max()) + 1 if max_minutes is None else int(max_minutes)
    t_max = max(t_max, 1)
    fr = fr[fr["minute"] < t_max].copy()
    if fr.empty:
        raise ValueError("No timeline frames inside the requested minute range")

    if "participant_id" in fr.columns and not pid_map.empty:
        fr["_pid"] = _pid_array(fr["participant_id"]).to_numpy()
        fr = fr.merge(
            pid_map.rename(columns={"participant_id": "_pid", "node": "_node"}),
            on=["match_id", "_pid"],
            how="left",
        )
        fr["_node"] = fr["_node"].fillna(-1).astype(int)
    else:
        fr["_node"] = -1

    bad = fr["_node"] < 0
    if bad.any() and "role" in fr.columns:
        if "team_id" in fr.columns:
            blue = pd.to_numeric(fr.loc[bad, "team_id"], errors="coerce").eq(100).to_numpy()
        else:
            blue = np.zeros(int(bad.sum()), dtype=bool)
        fr.loc[bad, "_node"] = np.where(blue, 0, 5) + _role_index(fr.loc[bad, "role"])
    fr = fr[fr["_node"].between(0, 9)].copy()
    if fr.empty:
        raise ValueError("Frames could not be mapped to the 10 player nodes")

    fr = fr.sort_values(["_m", "minute", "_node"], kind="mergesort").drop_duplicates(
        subset=["_m", "minute", "_node"], keep="last"
    )
    m_idx = fr["_m"].to_numpy(dtype=int)
    t_idx = fr["minute"].to_numpy(dtype=int)
    n_idx = fr["_node"].to_numpy(dtype=int)

    states = np.zeros((n_matches, t_max, STATE_DIM), dtype=np.float32)
    state_mask = np.zeros((n_matches, t_max), dtype=bool)
    state_mask[m_idx, t_idx] = True
    for m in range(n_matches):
        if not state_mask[m].any():
            state_mask[m, 0] = True

    def pivot_node(col: str) -> np.ndarray:
        arr = np.full((n_matches, t_max, 10), np.nan, dtype=np.float32)
        if col not in fr.columns:
            return np.zeros((n_matches, t_max, 10), dtype=np.float32)
        vals = pd.to_numeric(fr[col], errors="coerce").to_numpy(dtype=np.float32)
        arr[m_idx, t_idx, n_idx] = vals
        arr = _forward_fill_time(arr)
        return np.nan_to_num(arr, nan=0.0)

    gold = pivot_node("total_gold")
    xp = pivot_node("xp")
    cs = pivot_node("cs")
    level = pivot_node("level")

    def growth(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        if arr.shape[1] > 1:
            diff = arr[:, 1:, :] - arr[:, :-1, :]
            out[:, 1:, :] = np.maximum(diff, 0.0)
        return out

    states[:, :, 0:5] = (gold[:, :, 0:5] - gold[:, :, 5:10]) / 1000.0
    states[:, :, 5:10] = (xp[:, :, 0:5] - xp[:, :, 5:10]) / 1000.0
    states[:, :, 10:15] = (cs[:, :, 0:5] - cs[:, :, 5:10]) / 10.0
    states[:, :, 15:20] = (level[:, :, 0:5] - level[:, :, 5:10]) / 3.0
    # Total team diffs (sum across the 5 roles; blue - red).
    states[:, :, 20] = (gold[:, :, 0:5].sum(axis=-1) - gold[:, :, 5:10].sum(axis=-1)) / 5000.0
    states[:, :, 21] = (xp[:, :, 0:5].sum(axis=-1) - xp[:, :, 5:10].sum(axis=-1)) / 5000.0
    states[:, :, 22] = (cs[:, :, 0:5].sum(axis=-1) - cs[:, :, 5:10].sum(axis=-1)) / 50.0
    states[:, :, 23] = (level[:, :, 0:5].sum(axis=-1) - level[:, :, 5:10].sum(axis=-1)) / 15.0
    # Game time t / 30 (strictly causal: a function of the step index only).
    states[:, :, 30] = np.broadcast_to(
        (np.arange(t_max, dtype=np.float32) / 30.0)[None, :], (n_matches, t_max)
    )
    states[:, :, 38:43] = growth(gold[:, :, 0:5]) / 1000.0
    states[:, :, 43:48] = growth(gold[:, :, 5:10]) / 1000.0
    states[:, :, 48:53] = growth(xp[:, :, 0:5]) / 1000.0
    states[:, :, 53:58] = growth(xp[:, :, 5:10]) / 1000.0

    obj_cols = (
        "team_dragons",
        "team_barons",
        "team_heralds",
        "team_grubs",
        "team_towers",
        "team_inhibs",
    )
    side_idx = np.where(n_idx < 5, 0, 1)
    for k, col in enumerate(obj_cols):
        if col not in fr.columns:
            continue
        arr = np.full((n_matches, t_max, 2), np.nan, dtype=np.float32)
        vals = pd.to_numeric(fr[col], errors="coerce").to_numpy(dtype=np.float32)
        arr[m_idx, t_idx, side_idx] = vals
        for team in (0, 1):
            arr[:, :, team] = _forward_fill_time(arr[:, :, team : team + 1])[:, :, 0]
        arr = np.nan_to_num(arr, nan=0.0)
        states[:, :, 24 + k] = (arr[:, :, 0] - arr[:, :, 1]) / 10.0

    # ---- events ----------------------------------------------------------
    ev = _empty_events(events)
    ev = ev[ev["event_type"].astype(str).isin(EVENT_TYPES)].copy()
    ev["match_id"] = ev["match_id"].astype(str)
    ev = ev[ev["match_id"].isin(mid_to_idx)].copy()

    if ev.empty:
        event_features = np.zeros((n_matches, 1, EVENT_FEATURE_DIM), dtype=np.float32)
        event_times = np.full((n_matches, 1), 1e6, dtype=np.float32)
        event_mask = np.zeros((n_matches, 1), dtype=bool)
        events_long = pd.DataFrame(columns=EVENT_LONG_COLUMNS) if keep_event_records else None
    else:
        ev["_m"] = ev["match_id"].map(mid_to_idx).astype(int)
        ev["_eid"] = np.arange(len(ev))
        ev["_pid_actor"] = _pid_array(ev["actor_pid"]).to_numpy()
        ev["_pid_victim"] = _pid_array(ev["victim_pid"]).to_numpy()
        amap = pid_map.rename(columns={"participant_id": "_pid_actor", "node": "actor_node"})
        vmap = pid_map.rename(columns={"participant_id": "_pid_victim", "node": "victim_node"})
        ev = ev.merge(amap, on=["match_id", "_pid_actor"], how="left")
        ev = ev.merge(vmap, on=["match_id", "_pid_victim"], how="left")
        ev["actor_node"] = ev["actor_node"].fillna(-1).astype(int)
        ev["victim_node"] = ev["victim_node"].fillna(-1).astype(int)

        assist_counts = ev["assist_pids"].map(_assist_count).to_numpy(dtype=np.float32)
        assist_nodes_map: dict[int, tuple[int, ...]] = {}
        exploded = ev[["_eid", "match_id", "assist_pids"]].explode("assist_pids")
        exploded = exploded[exploded["assist_pids"].notna()].copy()
        if not exploded.empty:
            exploded["_pid_a"] = _pid_array(exploded["assist_pids"]).to_numpy()
            amap2 = pid_map.rename(columns={"participant_id": "_pid_a", "node": "_anode"})
            exploded = exploded.merge(amap2, on=["match_id", "_pid_a"], how="left")
            exploded = exploded[exploded["_anode"].notna()]
            for eid, grp in exploded.groupby("_eid", sort=False)["_anode"]:
                assist_nodes_map[int(eid)] = tuple(int(x) for x in grp.tolist())

        ev = ev.sort_values(["_m", "timestamp_ms", "_eid"], kind="mergesort").reset_index(
            drop=True
        )
        ev["event_pos"] = ev.groupby("_m", sort=False).cumcount().astype(int)
        n_ev = len(ev)
        ts_ms = (
            pd.to_numeric(ev["timestamp_ms"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        time_min = np.clip(ts_ms / 60000.0, 0.0, float(t_max))
        ev["time_min"] = time_min
        etype = ev["event_type"].astype(str).to_numpy()
        is_kill = (etype == "CHAMPION_KILL").astype(np.float32)
        is_elite = (etype == "ELITE_MONSTER_KILL").astype(np.float32)
        is_building = (etype == "BUILDING_KILL").astype(np.float32)

        actor_node = ev["actor_node"].to_numpy(dtype=int)
        victim_node = ev["victim_node"].to_numpy(dtype=int)
        actor_side = np.where(actor_node >= 0, np.where(actor_node < 5, 1.0, -1.0), 0.0)
        victim_side = np.where(victim_node >= 0, np.where(victim_node < 5, 1.0, -1.0), 0.0)
        is_blue = actor_side.copy()
        unknown = np.abs(is_blue) < 0.5
        if unknown.any():
            infer = -victim_side[unknown]
            is_blue[unknown] = infer
        is_blue = np.where(is_blue >= 0.5, 1.0, np.where(is_blue <= -0.5, -1.0, 0.0))

        shutdown = (
            pd.to_numeric(ev["shutdown_bounty"], errors="coerce").fillna(0.0).to_numpy(
                dtype=np.float32
            )
        )
        objective = (
            pd.to_numeric(ev["objective_bounty"], errors="coerce").fillna(0.0).to_numpy(
                dtype=np.float32
            )
        )
        monster = ev["monster_type"].astype(str).to_numpy()
        building = ev["building_type"].astype(str).to_numpy()
        pos_x = (
            pd.to_numeric(ev["pos_x"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        )
        pos_y = (
            pd.to_numeric(ev["pos_y"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        )

        feats = np.zeros((n_ev, EVENT_FEATURE_DIM), dtype=np.float32)
        feats[:, 0] = is_kill
        feats[:, 1] = is_elite
        feats[:, 2] = is_building
        feats[:, 3] = is_blue
        feats[:, 4] = victim_side
        feats[:, 5] = np.clip(shutdown / 1000.0, 0.0, 5.0)
        feats[:, 6] = np.clip(objective / 1000.0, 0.0, 5.0)
        feats[:, 7] = np.clip(assist_counts / 4.0, 0.0, 2.0)
        for j, mtype in enumerate(MONSTER_TYPES):
            feats[:, 8 + j] = (monster == mtype).astype(np.float32)
        for j, btype in enumerate(BUILDING_TYPES):
            feats[:, 12 + j] = (building == btype).astype(np.float32)
        feats[:, 14] = np.clip(pos_x / 15000.0, 0.0, 1.0)
        feats[:, 15] = np.clip(pos_y / 15000.0, 0.0, 1.0)

        e_max = int(ev["event_pos"].max()) + 1 if max_events is None else int(max_events)
        e_max = max(e_max, 1)
        keep = ev["event_pos"].to_numpy() < e_max
        ev_f = ev[keep].copy()
        feats_f = feats[keep]
        m_f = ev_f["_m"].to_numpy(dtype=int)
        p_f = ev_f["event_pos"].to_numpy(dtype=int)

        event_features = np.zeros((n_matches, e_max, EVENT_FEATURE_DIM), dtype=np.float32)
        event_features[m_f, p_f] = feats_f
        event_times = np.full((n_matches, e_max), 1e6, dtype=np.float32)
        event_times[m_f, p_f] = ev_f["time_min"].to_numpy(dtype=np.float32)
        event_mask = np.zeros((n_matches, e_max), dtype=bool)
        event_mask[m_f, p_f] = True

        # Deaths / shutdown bounty / event counts per minute -> state features
        minute_bin = np.clip(np.floor(ev["time_min"].to_numpy(dtype=float)).astype(int), 0, t_max - 1)
        em = ev["_m"].to_numpy(dtype=int)
        blue_deaths = np.zeros((n_matches, t_max), dtype=np.float32)
        red_deaths = np.zeros((n_matches, t_max), dtype=np.float32)
        blue_shutdown = np.zeros((n_matches, t_max), dtype=np.float32)
        red_shutdown = np.zeros((n_matches, t_max), dtype=np.float32)
        kill_count = np.zeros((n_matches, t_max), dtype=np.float32)
        elite_count = np.zeros((n_matches, t_max), dtype=np.float32)
        building_count = np.zeros((n_matches, t_max), dtype=np.float32)
        for i in range(n_ev):
            m, t = int(em[i]), int(minute_bin[i])
            typ = etype[i]
            team = is_blue[i]  # +1 blue actor, -1 red actor
            if typ == "CHAMPION_KILL":
                kill_count[m, t] += 1.0
                if team > 0:
                    red_deaths[m, t] += 1.0
                    blue_shutdown[m, t] += shutdown[i]
                elif team < 0:
                    blue_deaths[m, t] += 1.0
                    red_shutdown[m, t] += shutdown[i]
                else:
                    vside = victim_side[i]
                    if vside > 0:
                        blue_deaths[m, t] += 1.0
                    elif vside < 0:
                        red_deaths[m, t] += 1.0
            elif typ == "ELITE_MONSTER_KILL":
                elite_count[m, t] += 1.0
            elif typ == "BUILDING_KILL":
                building_count[m, t] += 1.0
        states[:, :, 31] = blue_deaths
        states[:, :, 32] = red_deaths
        states[:, :, 33] = blue_shutdown / 1000.0
        states[:, :, 34] = red_shutdown / 1000.0
        states[:, :, 35] = np.log1p(kill_count)
        states[:, :, 36] = np.log1p(elite_count)
        states[:, :, 37] = np.log1p(building_count)

        if keep_event_records:
            events_long = pd.DataFrame(
                {
                    "match_idx": ev["_m"].to_numpy(dtype=int),
                    "event_pos": ev["event_pos"].to_numpy(dtype=int),
                    "timestamp_ms": ts_ms,
                    "time_min": time_min.astype(np.float32),
                    "event_type": etype,
                    "actor_node": actor_node,
                    "victim_node": victim_node,
                    "is_blue": is_blue.astype(np.float32),
                    "assist_nodes": [
                        assist_nodes_map.get(int(eid), ()) for eid in ev["_eid"].to_numpy()
                    ],
                    "shutdown_bounty": shutdown,
                    "objective_bounty": objective,
                    "monster_type": monster,
                    "building_type": building,
                    "pos_x": pos_x,
                    "pos_y": pos_y,
                }
            )
        else:
            events_long = None

    # ---- labels (Blue win) ----------------------------------------------
    y = np.full(n_matches, 0.5, dtype=np.float32)
    win_col = "win" if "win" in pm.columns else None
    if win_col is not None:
        for m in range(n_matches):
            rows = node_row_pos[m]
            blue_rows = rows[:5][rows[:5] >= 0]
            if len(blue_rows):
                y[m] = float(pd.to_numeric(pm["win"].iloc[blue_rows], errors="coerce").mean())

    state_times = np.broadcast_to(
        np.arange(t_max, dtype=np.float32)[None, :], (n_matches, t_max)
    ).copy()
    return TemporalData(
        match_ids=match_ids,
        states=states,
        state_times=state_times,
        state_mask=state_mask,
        event_features=event_features,
        event_times=event_times,
        event_mask=event_mask,
        y=y,
        node_row_pos=node_row_pos,
        events_long=events_long,
        meta={
            "n_matches": n_matches,
            "t_max": int(t_max),
            "e_max": int(event_features.shape[1]),
            "state_dim": STATE_DIM,
            "event_feature_dim": EVENT_FEATURE_DIM,
        },
    )


# ---------------------------------------------------------------------------
# Streaming parquet loaders
# ---------------------------------------------------------------------------

FRAME_COLUMNS: tuple[str, ...] = (
    "match_id",
    "minute",
    "participant_id",
    "role",
    "team_id",
    "total_gold",
    "xp",
    "level",
    "cs",
    "pos_x",
    "pos_y",
    "team_dragons",
    "team_barons",
    "team_heralds",
    "team_grubs",
    "team_towers",
    "team_inhibs",
)

EVENT_COLUMNS: tuple[str, ...] = (
    "match_id",
    "timestamp_ms",
    "event_type",
    "actor_pid",
    "victim_pid",
    "assist_pids",
    "shutdown_bounty",
    "objective_bounty",
    "monster_type",
    "building_type",
    "pos_x",
    "pos_y",
)


def load_parquet_for_matches(
    path: str | Path,
    columns: Sequence[str],
    match_ids: Sequence[str],
    *,
    event_types: Sequence[str] | None = None,
    batch_size: int = 1_000_000,
) -> pd.DataFrame:
    """Stream a parquet file and keep only rows for ``match_ids``."""
    import pyarrow.parquet as pq

    wanted = {str(m) for m in match_ids}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    pf = pq.ParquetFile(path)
    available = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in available]
    parts: list[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=int(batch_size), columns=cols):
        chunk = batch.to_pandas()
        if "match_id" not in chunk.columns:
            continue
        mask = chunk["match_id"].astype(str).isin(wanted)
        if event_types is not None and "event_type" in chunk.columns:
            mask &= chunk["event_type"].astype(str).isin(set(event_types))
        if mask.any():
            parts.append(chunk.loc[mask])
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def load_temporal_data(
    pm: pd.DataFrame,
    match_ids: Sequence[str],
    *,
    frames_path: str | Path | None = None,
    events_path: str | Path | None = None,
    frames: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    keep_event_records: bool = True,
    max_minutes: int | None = None,
    max_events: int | None = None,
) -> TemporalData:
    """Load parquet timelines for selected matches and build TemporalData."""
    if frames is None:
        if frames_path is None:
            raise ValueError("frames_path or frames is required")
        frames = load_parquet_for_matches(
            frames_path,
            FRAME_COLUMNS,
            match_ids,
        )
    if events is None and events_path is not None and Path(events_path).exists():
        events = load_parquet_for_matches(
            events_path,
            EVENT_COLUMNS,
            match_ids,
            event_types=EVENT_TYPES,
        )
    return build_temporal_arrays(
        pm,
        frames,
        events,
        match_ids,
        max_minutes=max_minutes,
        max_events=max_events,
        keep_event_records=keep_event_records,
    )


# ---------------------------------------------------------------------------
# Attribution helpers (shared by Deep-VAEP GRU and Event Transformer)
# ---------------------------------------------------------------------------


def quiet_role_shares(state_t: np.ndarray, state_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-role shares (blue, red) from local positive gold/xp growth.

    ``state_t`` / ``state_prev`` are single state vectors of length ``STATE_DIM``.
    Falls back to uniform 0.2 when no local growth is present.
    """
    bg = STATE_SLICES["blue_gold_growth"]
    rg = STATE_SLICES["red_gold_growth"]
    bx = STATE_SLICES["blue_xp_growth"]
    rx = STATE_SLICES["red_xp_growth"]
    blue_g = np.maximum(state_t[bg], 0.0) + 0.1 * np.maximum(state_t[bx], 0.0)
    red_g = np.maximum(state_t[rg], 0.0) + 0.1 * np.maximum(state_t[rx], 0.0)
    # Prefer the actual minute delta if the stored growth is absent.
    if float(blue_g.sum()) <= 1e-9 and float(red_g.sum()) <= 1e-9:
        bdiff = np.maximum(state_t[bg] - state_prev[bg], 0.0)
        rdiff = np.maximum(state_t[rg] - state_prev[rg], 0.0)
        blue_g = blue_g + bdiff
        red_g = red_g + rdiff

    def _norm(v: np.ndarray) -> np.ndarray:
        s = float(v.sum())
        if not np.isfinite(s) or s <= 1e-9:
            return np.full(5, 0.2, dtype=np.float32)
        return (v / s).astype(np.float32)

    return _norm(blue_g), _norm(red_g)


def event_team_weights(event: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Player weights (blue 5, red 5) credited by one event + event team sign."""
    blue = np.zeros(5, dtype=np.float32)
    red = np.zeros(5, dtype=np.float32)
    is_blue = float(event.get("is_blue", 0.0)) if isinstance(event, dict) else float(event["is_blue"])
    if abs(is_blue) < 0.5:
        return blue, red, 0.0
    target = blue if is_blue > 0 else red
    etype = str(event.get("event_type", "")) if isinstance(event, dict) else str(event["event_type"])
    actor = int(event.get("actor_node", -1)) if isinstance(event, dict) else int(event["actor_node"])
    victim = int(event.get("victim_node", -1)) if isinstance(event, dict) else int(event["victim_node"])
    assists = event.get("assist_nodes", ()) if isinstance(event, dict) else event["assist_nodes"]
    if assists is None:
        assists = ()
    offset = 0 if is_blue > 0 else 5

    def _idx(nd: int) -> int | None:
        if 0 <= nd < 10 and offset <= nd < offset + 5:
            return nd - offset
        return None

    if etype == "CHAMPION_KILL":
        ai = _idx(actor)
        if ai is not None:
            target[ai] += 1.0
        for a in assists:
            aj = _idx(int(a))
            if aj is not None:
                target[aj] += 0.5
        if ai is None:
            vi = _idx(victim)
            # Actor missing: fall back to all team members.
            target += 0.2
        # Victim gets no positive weight (own-team impact is handled by sign).
    elif etype == "ELITE_MONSTER_KILL":
        ai = _idx(actor)
        target += 0.25
        if ai is not None:
            target[ai] += 1.0
    elif etype == "BUILDING_KILL":
        ai = _idx(actor)
        target += 0.2
        if ai is not None:
            target[ai] += 1.0
    else:
        target += 0.2
    return blue, red, is_blue


def _normalize_share(v: np.ndarray) -> np.ndarray:
    s = float(v.sum())
    if not np.isfinite(s) or s <= 0:
        return np.full(5, 0.2, dtype=np.float32)
    return (v / s).astype(np.float32)
