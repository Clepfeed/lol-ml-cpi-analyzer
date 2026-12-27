"""Strictly pre-15:00 skill features from ``timeline_frames.parquet``.

Only timeline minutes ``1..15`` (inclusive) are ever read for feature
construction.  Minute 0 (spawn) and every frame after minute 15 are filtered
out before aggregation, so no late-game / post-15 outcome information can leak
into Stage 2.6 Skill Head features.

Features (joined on ``match_id`` + ``participant_id``):

* ``cs_at_5``, ``cs_at_10``, ``cs_at_15``, ``xp_at_5``, ``xp_at_10``,
  ``xp_at_15`` -- last available CS/XP frame at or before the target minute.
* ``cs_diff_at_10``, ``cs_diff_at_15``, ``xp_diff_at_10``, ``xp_diff_at_15``
  -- own value minus the same-role opponent (opposite team) in the match.
* ``gold_hoarding_early_15_pct`` -- share of minutes 5..15 with
  ``current_gold >= 1300``.
* ``roam_entropy_15`` / ``roam_zone_changes_15`` -- Shannon entropy (bits) of
  the 4x4 map-zone distribution over minutes 1..15 and number of zone changes
  between consecutive minutes; plus support/jungler-scoped copies that are 0
  for other roles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import DATA_DIR

MIN_TIMELINE_MINUTE: int = 1
MAX_TIMELINE_MINUTE: int = 15
HOARDING_GOLD_THRESHOLD: int = 1300
HOARDING_MIN_MINUTE: int = 5
HOARDING_MAX_MINUTE: int = 15

TIMELINE_EARLY_FEATURES: tuple[str, ...] = (
    "cs_at_5",
    "cs_at_10",
    "cs_at_15",
    "xp_at_5",
    "xp_at_10",
    "xp_at_15",
    "cs_diff_at_10",
    "cs_diff_at_15",
    "xp_diff_at_10",
    "xp_diff_at_15",
    "gold_hoarding_early_15_pct",
    "roam_entropy_15",
    "roam_zone_changes_15",
    "support_jg_roam_entropy_15",
    "support_jg_roam_zone_changes_15",
)

_TIMELINE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "participant_id",
    "minute",
    "cs",
    "xp",
    "current_gold",
    "pos_x",
    "pos_y",
)
_KEYS = ["match_id", "participant_id"]


def default_timeline_path() -> Path:
    return DATA_DIR / "timeline_frames.parquet"


def _zone_codes(pos_x: pd.Series, pos_y: pd.Series) -> pd.Series:
    """Map Summoner's Rift coordinates onto a 4x4 zone grid (0..15)."""
    x = pd.to_numeric(pos_x, errors="coerce").clip(lower=0.0, upper=14999.999)
    y = pd.to_numeric(pos_y, errors="coerce").clip(lower=0.0, upper=14999.999)
    zx = np.floor(x.to_numpy(dtype=float) / 3750.0).astype(int).clip(0, 3)
    zy = np.floor(y.to_numpy(dtype=float) / 3750.0).astype(int).clip(0, 3)
    return pd.Series(zx * 4 + zy, index=pos_x.index, dtype="int64")


def load_timeline_early(
    timeline_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load only minutes 1..15 and the columns needed for early skill feats."""
    path = Path(timeline_path) if timeline_path is not None else default_timeline_path()
    if not path.exists():
        raise FileNotFoundError(
            f"timeline_frames.parquet not found: {path}. Stage 2.6 early "
            "timeline features require the timeline file."
        )
    timeline = pd.read_parquet(
        path,
        columns=list(_TIMELINE_COLUMNS),
        filters=[
            ("minute", ">=", MIN_TIMELINE_MINUTE),
            ("minute", "<=", MAX_TIMELINE_MINUTE),
        ],
    )
    # Defensive re-filter (explicitly enforces the strict 1..15 rule even if
    # parquet row-group statistics made a filter a no-op).
    timeline = timeline.loc[
        (timeline["minute"] >= MIN_TIMELINE_MINUTE)
        & (timeline["minute"] <= MAX_TIMELINE_MINUTE)
    ].copy()
    return timeline


def _early_feature_table(timeline: pd.DataFrame) -> pd.DataFrame:
    """Aggregate strictly minute 1..15 frames into one row per player-match."""
    timeline = timeline.copy()
    timeline["match_id"] = timeline["match_id"].astype(str)
    timeline["participant_id"] = pd.to_numeric(
        timeline["participant_id"], errors="coerce"
    ).astype("Int64")
    timeline["minute"] = pd.to_numeric(timeline["minute"], errors="coerce")
    timeline = timeline.dropna(subset=["match_id", "participant_id", "minute"])
    timeline["minute"] = timeline["minute"].astype(int)
    timeline = timeline.loc[
        (timeline["minute"] >= MIN_TIMELINE_MINUTE)
        & (timeline["minute"] <= MAX_TIMELINE_MINUTE)
    ]
    if timeline.empty:
        return pd.DataFrame(columns=list(TIMELINE_EARLY_FEATURES))
    timeline = timeline.sort_values(
        _KEYS + ["minute"], kind="mergesort"
    ).drop_duplicates(subset=_KEYS + ["minute"], keep="last")

    # --- CS / XP snapshots at or before minute 5 / 10 / 15 -----------------
    tables: list[pd.DataFrame] = []
    for target_minute in (5, 10, 15):
        at = (
            timeline.loc[
                timeline["minute"] <= target_minute,
                _KEYS + ["cs", "xp"],
            ]
            .drop_duplicates(subset=_KEYS, keep="last")
            .rename(
                columns={
                    "cs": f"cs_at_{target_minute}",
                    "xp": f"xp_at_{target_minute}",
                }
            )
            .set_index(_KEYS)
        )
        tables.append(at)
    features = tables[0]
    for table in tables[1:]:
        features = features.join(table, how="outer")

    # --- Early gold hoarding: minutes 5..15 with current_gold >= 1300 ------
    hoard_slice = timeline.loc[
        (timeline["minute"] >= HOARDING_MIN_MINUTE)
        & (timeline["minute"] <= HOARDING_MAX_MINUTE),
        _KEYS + ["current_gold"],
    ].copy()
    hoard_slice["current_gold"] = pd.to_numeric(
        hoard_slice["current_gold"], errors="coerce"
    )
    hoard_slice = hoard_slice.dropna(subset=["current_gold"])
    hoarding = (
        hoard_slice.assign(
            _hoard=(hoard_slice["current_gold"] >= HOARDING_GOLD_THRESHOLD).astype(
                float
            )
        )
        .groupby(_KEYS, sort=False)["_hoard"]
        .mean()
        .mul(100.0)
        .rename("gold_hoarding_early_15_pct")
    )
    features = features.join(hoarding, how="outer")

    # --- Roam entropy / zone changes: minutes 1..15 ------------------------
    roam = timeline.loc[
        :, _KEYS + ["minute", "pos_x", "pos_y"]
    ].dropna(subset=["pos_x", "pos_y"]).copy()
    roam["_zone"] = _zone_codes(roam["pos_x"], roam["pos_y"]).to_numpy()
    zone_counts = (
        roam.groupby(_KEYS + ["_zone"], sort=False)
        .size()
        .unstack("_zone", fill_value=0)
    )
    zone_probs = zone_counts.div(zone_counts.sum(axis=1), axis=0)
    entropy = (
        -(zone_probs * np.log2(zone_probs.where(zone_probs > 0)))
        .fillna(0.0)
        .sum(axis=1)
        .rename("roam_entropy_15")
    )
    roam = roam.sort_values(_KEYS + ["minute"], kind="mergesort")
    same_key = roam[_KEYS].eq(roam[_KEYS].shift()).all(axis=1)
    changed = roam["_zone"].ne(roam["_zone"].shift()) & same_key
    changes = (
        changed.astype(float)
        .groupby([roam["match_id"], roam["participant_id"]], sort=False)
        .sum()
        .rename("roam_zone_changes_15")
    )
    changes.index.names = _KEYS
    features = features.join(entropy, how="outer").join(changes, how="outer")
    return features


def add_timeline_early_features(
    df: pd.DataFrame,
    *,
    timeline_path: str | Path | None = None,
    timeline_frames: pd.DataFrame | None = None,
    position_col: str = "position",
) -> pd.DataFrame:
    """Return a copy of ``df`` with strictly pre-15m timeline features.

    ``df`` must contain ``match_id`` and ``participant_id``.  Either pass an
    in-memory ``timeline_frames`` frame (still filtered to minutes 1..15) or a
    path to ``timeline_frames.parquet``.
    """
    if "match_id" not in df.columns or "participant_id" not in df.columns:
        raise KeyError(
            "add_timeline_early_features requires 'match_id' and 'participant_id' columns"
        )
    timeline = (
        timeline_frames.copy()
        if timeline_frames is not None
        else load_timeline_early(timeline_path)
    )
    missing = [c for c in _TIMELINE_COLUMNS if c not in timeline.columns]
    if missing:
        raise KeyError(
            f"timeline_frames is missing required columns: {missing}"
        )
    timeline = timeline.loc[
        (pd.to_numeric(timeline["minute"], errors="coerce") >= MIN_TIMELINE_MINUTE)
        & (pd.to_numeric(timeline["minute"], errors="coerce") <= MAX_TIMELINE_MINUTE)
    ]
    table = _early_feature_table(timeline)

    out = df.copy()
    out.attrs.update(df.attrs)
    match_key = out["match_id"].astype(str).to_numpy()
    pid_key = pd.to_numeric(out["participant_id"], errors="coerce").astype("Int64")
    out_index = pd.MultiIndex.from_arrays([match_key, pid_key])

    for column in TIMELINE_EARLY_FEATURES:
        if column in table.columns:
            aligned = table[column].reindex(out_index).to_numpy(dtype=float)
        else:
            aligned = np.full(len(out), np.nan, dtype=float)
        out[column] = aligned

    # Same-role opponent diffs (exactly two players per match/role).
    if position_col in out.columns:
        pos = out[position_col].astype("string").str.strip().str.upper()
    else:
        pos = pd.Series("__MISSING__", index=out.index, dtype="string")
    work = pd.DataFrame(
        {
            "_match": match_key,
            "position": pos.to_numpy(),
        },
        index=out.index,
    )
    for metric in ("cs", "xp"):
        for target_minute in (10, 15):
            column = f"{metric}_at_{target_minute}"
            diff_column = f"{metric}_diff_at_{target_minute}"
            grouped = out.groupby(
                [work["_match"].to_numpy(), work["position"].to_numpy()],
                sort=False,
                dropna=False,
            )[column]
            opponent = grouped.transform("sum") - out[column]
            group_size = grouped.transform("size")
            out[diff_column] = (out[column] - opponent).where(group_size == 2)

    sup_jg = pos.isin(["SUPPORT", "JUNGLE"]).fillna(False)
    out["support_jg_roam_entropy_15"] = out["roam_entropy_15"].where(sup_jg, 0.0)
    out["support_jg_roam_zone_changes_15"] = out["roam_zone_changes_15"].where(
        sup_jg, 0.0
    )
    return out
