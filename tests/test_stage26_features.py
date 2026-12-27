"""Tests for Stage 2.6 timeline early features and role Z-scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.role_features import (
    ROLE_Z_BASE_COLUMNS,
    ROLE_Z_FEATURES,
    add_role_z_features,
)
from src.timeline_features import (
    TIMELINE_EARLY_FEATURES,
    add_timeline_early_features,
)


def _synthetic_match_and_timeline():
    roles = ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"]
    pm_rows = []
    for slot in range(10):
        pm_rows.append(
            {
                "match_id": "M1",
                "participant_id": slot + 1,
                "player_id": f"p{slot + 1}",
                "team_id": 100 if slot < 5 else 200,
                "position": roles[slot % 5],
            }
        )
    pm = pd.DataFrame(pm_rows)
    tf_rows = []
    for pid in range(1, 11):
        team = 100 if pid <= 5 else 200
        # Team 100 has 2x CS / 2x XP of team 200; participant 1 (TOP) hoards.
        cs_rate = 2 if team == 100 else 1
        xp_rate = 100 if team == 100 else 50
        for minute in range(1, 16):
            current_gold = 0
            if pid == 1 and minute >= 5:
                # minutes 5..10 >= 1300 (6 of 11) -> 54.5454%
                current_gold = 2000 if minute <= 10 else 500
            if pid == 2 and minute == 4:
                current_gold = 5000  # outside 5..15, must not count
            # Move support (pid 5) and jungle (pid 2) across zones.
            if pid in (2, 5):
                pos_x = 1000.0 + (minute % 4) * 3500.0
                pos_y = 1000.0 + (minute % 3) * 4000.0
            else:
                pos_x = 1000.0
                pos_y = 1000.0
            tf_rows.append(
                {
                    "match_id": "M1",
                    "participant_id": pid,
                    "minute": minute,
                    "cs": cs_rate * minute,
                    "xp": xp_rate * minute,
                    "current_gold": current_gold,
                    "pos_x": pos_x,
                    "pos_y": pos_y,
                }
            )
    # Minute 0 and post-15 rows with absurd values must be ignored entirely.
    for pid in range(1, 11):
        tf_rows.append(
            {
                "match_id": "M1",
                "participant_id": pid,
                "minute": 0,
                "cs": 9999,
                "xp": 999999,
                "current_gold": 9999,
                "pos_x": 14000.0,
                "pos_y": 14000.0,
            }
        )
        tf_rows.append(
            {
                "match_id": "M1",
                "participant_id": pid,
                "minute": 16,
                "cs": 9999,
                "xp": 999999,
                "current_gold": 9999,
                "pos_x": 14000.0,
                "pos_y": 14000.0,
            }
        )
    return pm, pd.DataFrame(tf_rows)


def test_timeline_early_features_formulas_and_strict_minutes_1_to_15():
    pm, timeline = _synthetic_match_and_timeline()
    out = add_timeline_early_features(pm, timeline_frames=timeline)
    for column in TIMELINE_EARLY_FEATURES:
        assert column in out.columns
    row_top = out.loc[out["participant_id"] == 1].iloc[0]  # TOP, team 100
    row_opp = out.loc[out["participant_id"] == 6].iloc[0]  # TOP, team 200
    row_jg = out.loc[out["participant_id"] == 2].iloc[0]  # JUNGLE, team 100
    row_mid = out.loc[out["participant_id"] == 3].iloc[0]  # MID, team 100

    assert row_top["cs_at_5"] == pytest.approx(10.0)
    assert row_top["cs_at_10"] == pytest.approx(20.0)
    assert row_top["cs_at_15"] == pytest.approx(30.0)
    assert row_top["xp_at_10"] == pytest.approx(1000.0)
    assert row_top["xp_at_15"] == pytest.approx(1500.0)
    # Opponent is the same-role player on the other team.
    assert row_top["xp_diff_at_15"] == pytest.approx(1500.0 - 750.0)
    assert row_opp["xp_diff_at_15"] == pytest.approx(750.0 - 1500.0)
    assert row_top["cs_diff_at_10"] == pytest.approx(20.0 - 10.0)
    assert row_top["cs_diff_at_15"] == pytest.approx(30.0 - 15.0)

    # 6 of 11 minutes (5..15 inclusive) with current_gold >= 1300.
    assert row_top["gold_hoarding_early_15_pct"] == pytest.approx(6.0 / 11.0 * 100.0)
    assert row_jg["gold_hoarding_early_15_pct"] == pytest.approx(0.0)

    # Roaming support/jungler have positive entropy/changes; other roles 0.
    assert row_jg["roam_entropy_15"] > 0.0
    assert row_jg["roam_zone_changes_15"] > 0.0
    assert row_jg["support_jg_roam_entropy_15"] == pytest.approx(
        row_jg["roam_entropy_15"]
    )
    assert row_mid["support_jg_roam_entropy_15"] == 0.0
    assert row_mid["support_jg_roam_zone_changes_15"] == 0.0

    # Changing or removing ALL post-15 frames must not change any feature.
    no_post = timeline.loc[timeline["minute"] <= 15].copy()
    out_no_post = add_timeline_early_features(pm, timeline_frames=no_post)
    pd.testing.assert_frame_equal(
        out[list(TIMELINE_EARLY_FEATURES)].reset_index(drop=True),
        out_no_post[list(TIMELINE_EARLY_FEATURES)].reset_index(drop=True),
    )
    # Minute 0 must not influence snapshot features either.
    no_zero = timeline.loc[timeline["minute"] >= 1].copy()
    out_no_zero = add_timeline_early_features(pm, timeline_frames=no_zero)
    pd.testing.assert_frame_equal(
        out[list(TIMELINE_EARLY_FEATURES)].reset_index(drop=True),
        out_no_zero[list(TIMELINE_EARLY_FEATURES)].reset_index(drop=True),
    )


def test_role_z_features_use_train_statistics_only():
    frame = pd.DataFrame(
        {
            "position": ["TOP", "TOP", "TOP", "MID", "MID", "MID"],
            "cspm": [10.0, 20.0, 1000.0, 2.0, 4.0, 500.0],
            "vision_per_m": [1.0, 2.0, 100.0, 3.0, 5.0, 100.0],
            "wards_cleared_per_m": [0.0, 1.0, 100.0, 2.0, 4.0, 100.0],
            "dpm": [100.0, 300.0, 9999.0, 50.0, 150.0, 9999.0],
            "deaths_per_30m": [2.0, 4.0, 0.0, 6.0, 8.0, 0.0],
            "lane_minions_first_10m": [50.0, 70.0, 0.0, 40.0, 60.0, 0.0],
        }
    )
    train_mask = np.array([True, True, False, True, True, False])
    out, info = add_role_z_features(frame, train_mask=train_mask)
    for column in ROLE_Z_FEATURES:
        assert column in out.columns
    for base in ROLE_Z_BASE_COLUMNS:
        assert base in info["stats"]
        stats = info["stats"][base]
        # Train stats equal mean/std of the first two rows of each role only.
        top_train = frame.loc[[0, 1], base].to_numpy(dtype=float)
        assert stats["TOP"]["mean"] == pytest.approx(top_train.mean())
        assert stats["TOP"]["std"] == pytest.approx(top_train.std(ddof=0))
        # Held-out extreme values are normalized with train mean/std (not leak).
        z_top_eval = (frame.loc[2, base] - top_train.mean()) / top_train.std(ddof=0)
        assert out.loc[2, f"{base}_role_z"] == pytest.approx(z_top_eval)
        # Train rows use the same per-role stats.
        z_top_train0 = (frame.loc[0, base] - top_train.mean()) / top_train.std(ddof=0)
        assert out.loc[0, f"{base}_role_z"] == pytest.approx(z_top_train0)

    # Changing eval-only rows must not alter role stats or train z-scores.
    frame2 = frame.copy()
    frame2.loc[2, "cspm"] = 123456.0
    frame2.loc[5, "cspm"] = -123456.0
    out2, _ = add_role_z_features(frame2, train_mask=train_mask)
    assert out2.loc[0, "cspm_role_z"] == pytest.approx(out.loc[0, "cspm_role_z"])
    assert out2.loc[3, "cspm_role_z"] == pytest.approx(out.loc[3, "cspm_role_z"])

    with pytest.raises(ValueError):
        add_role_z_features(frame, train_mask=None)
    with pytest.raises(ValueError):
        add_role_z_features(frame, train_mask=np.zeros(len(frame), dtype=bool))
