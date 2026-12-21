"""unittest coverage for Pinned Eval Set, stability empty handling & subsampling."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ML_LAB_ROOT = Path(__file__).resolve().parents[1]
if str(ML_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_LAB_ROOT))

from src.evaluator import evaluate_predictions  # noqa: E402
from src.splits import (  # noqa: E402
    InsufficientStratifiedMatchesError,
    assert_pinned_disjoint,
    make_pinned_splits,
    make_pinned_stability_eval,
    make_stability_eval,
)

TIERS = [
    "IRON",
    "BRONZE",
    "SILVER",
    "GOLD",
    "PLATINUM",
    "EMERALD",
    "DIAMOND",
    "MASTER",
    "GRANDMASTER",
    "CHALLENGER",
]
POSITIONS = ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"]


def _make_stratified_matches(n_matches: int, *, start: int = 0) -> pd.DataFrame:
    rows = []
    base_ts = 1_700_000_000
    for i in range(n_matches):
        index = start + i
        match_id = f"S_{index:06d}"
        tier_idx = i % len(TIERS)
        tier = TIERS[tier_idx]
        ts = base_ts + index * 60
        for slot in range(10):
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": f"reg_{index}_{slot}",
                    "team_id": 100 if slot < 5 else 200,
                    "position": POSITIONS[slot % 5],
                    "win": int(slot % 2 == 0),
                    "player_rank": tier_idx + 1,
                    "tier": tier,
                    "tier_label": tier,
                    "cohort": "stratified",
                    "game_start_timestamp": ts,
                }
            )
    return pd.DataFrame(rows)


def _make_stability_matches(*, start: int = 0, n_matches: int = 600) -> pd.DataFrame:
    """600 stability matches, 15 core players with exactly 40 games each."""
    n_core = 15
    base_ts = 1_800_000_000
    rows = []
    for i in range(n_matches):
        index = start + i
        match_id = f"ST_{index:06d}"
        tier_idx = i % len(TIERS)
        tier = TIERS[tier_idx]
        ts = base_ts + index * 60
        core_player = f"stab_{i % n_core:02d}"
        for slot in range(10):
            player_id = core_player if slot == 0 else f"fill_{index}_{slot}"
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": player_id,
                    "team_id": 100 if slot < 5 else 200,
                    "position": POSITIONS[slot % 5],
                    "win": int(slot % 2 == 0),
                    "player_rank": tier_idx + 1,
                    "tier": tier,
                    "tier_label": tier,
                    "cohort": "stability",
                    "game_start_timestamp": ts,
                }
            )
    return pd.DataFrame(rows)


class PinnedEvalUnittest(unittest.TestCase):
    def test_two_stage_pinning_freezes_test_val_and_fills_stability_once(self):
        step1 = _make_stratified_matches(2200, start=0)
        with tempfile.TemporaryDirectory() as tmp:
            pinned_path = Path(tmp) / "configs" / "pinned_eval_ids.json"
            split1 = make_pinned_splits(step1, pinned_path=pinned_path, seed=42)
            self.assertTrue(pinned_path.exists())
            payload1 = json.loads(pinned_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload1["test_match_ids"]), 1000)
            self.assertEqual(len(payload1["val_match_ids"]), 500)
            self.assertEqual(payload1["stability_match_ids"], [])
            self.assertEqual(split1.meta["n_train_matches"], 700)
            self.assertEqual(split1.meta["n_test_matches"], 1000)
            self.assertEqual(split1.meta["n_val_matches"], 500)
            self.assertEqual(len(split1.stability_idx), 0)
            info1 = assert_pinned_disjoint(split1, step1)
            self.assertEqual(info1["n_test_groups"], 1000)
            self.assertEqual(info1["n_val_groups"], 500)
            self.assertEqual(info1["n_train_groups"], 700)
            # Uniform tier stratification: 100 test and 50 val per tier.
            test_df = step1.iloc[split1.test_idx].drop_duplicates("match_id")
            val_df = step1.iloc[split1.val_idx].drop_duplicates("match_id")
            self.assertEqual(test_df["tier_label"].value_counts().to_dict(), {t: 100 for t in TIERS})
            self.assertEqual(val_df["tier_label"].value_counts().to_dict(), {t: 50 for t in TIERS})
            frozen_test = list(payload1["test_match_ids"])
            frozen_val = list(payload1["val_match_ids"])

            new_strat = _make_stratified_matches(2000, start=2200)
            stability = _make_stability_matches(start=0, n_matches=600)
            step2 = pd.concat([step1, new_strat, stability], ignore_index=True)
            split2 = make_pinned_splits(step2, pinned_path=pinned_path, seed=42)
            payload2 = json.loads(pinned_path.read_text(encoding="utf-8"))
            # Frozen test/val are bit-for-bit unchanged.
            self.assertEqual(payload2["test_match_ids"], frozen_test)
            self.assertEqual(payload2["val_match_ids"], frozen_val)
            self.assertEqual(len(payload2["stability_match_ids"]), 600)
            self.assertEqual(split2.meta["n_train_matches"], 2700)
            self.assertEqual(split2.meta["n_stability_players"], 15)
            self.assertGreaterEqual(len(split2.stability_idx), 600)
            info2 = assert_pinned_disjoint(split2, step2)
            self.assertEqual(info2["n_train_groups"], 2700)
            self.assertEqual(info2["n_stability_groups"], 600)

            # New stratified matches go only to train; no train overlap with eval.
            train_step2 = set(step2.iloc[split2.train_idx]["match_id"])
            new_ids = set(new_strat["match_id"])
            self.assertTrue(new_ids.issubset(train_step2))
            eval_ids = (
                set(payload2["test_match_ids"])
                | set(payload2["val_match_ids"])
                | set(payload2["stability_match_ids"])
            )
            self.assertTrue(train_step2.isdisjoint(eval_ids))

            # A third snapshot must NOT change the frozen stability set.
            more_strat = _make_stratified_matches(50, start=4200)
            step3 = pd.concat([step2, more_strat], ignore_index=True)
            split3 = make_pinned_splits(step3, pinned_path=pinned_path, seed=42)
            payload3 = json.loads(pinned_path.read_text(encoding="utf-8"))
            self.assertEqual(payload3["test_match_ids"], frozen_test)
            self.assertEqual(payload3["val_match_ids"], frozen_val)
            self.assertEqual(payload3["stability_match_ids"], payload2["stability_match_ids"])
            self.assertEqual(split3.meta["n_train_matches"], 2700 + 50)
            assert_pinned_disjoint(split3, step3)

            # Pinned stability eval works and is strictly out of train.
            stab_eval = make_pinned_stability_eval(step2, split2, min_matches=20)
            self.assertEqual(len(stab_eval.player_ids), 15)
            self.assertEqual(len(stab_eval.rows), 600)
            train_matches = set(step2.iloc[split2.train_idx]["match_id"].astype(str))
            self.assertTrue(
                set(stab_eval.rows["match_id"].astype(str)).isdisjoint(train_matches)
            )

    def test_insufficient_stratified_matches_raises_clear_error(self):
        tiny = _make_stratified_matches(1700, start=0)
        with tempfile.TemporaryDirectory() as tmp:
            pinned_path = Path(tmp) / "pinned_eval_ids.json"
            with self.assertRaises(InsufficientStratifiedMatchesError) as ctx:
                make_pinned_splits(tiny, pinned_path=pinned_path)
            message = str(ctx.exception)
            self.assertIn("1800", message)
            self.assertIn("--test-matches", message)
            self.assertFalse(pinned_path.exists())
            # Explicit proportional overrides allow a smaller test exam.
            split = make_pinned_splits(
                tiny,
                pinned_path=pinned_path,
                test_matches=100,
                val_matches=50,
                min_train_matches=300,
            )
            self.assertEqual(split.meta["n_test_matches"], 100)
            self.assertEqual(split.meta["n_val_matches"], 50)
            self.assertEqual(split.meta["n_train_matches"], 1550)

    def test_train_matches_stratified_truncation_and_skip_flag(self):
        df = _make_stratified_matches(2200, start=0)
        with tempfile.TemporaryDirectory() as tmp:
            pinned_path = Path(tmp) / "pinned_eval_ids.json"
            split = make_pinned_splits(
                df,
                pinned_path=pinned_path,
                seed=42,
                max_train_matches=140,
            )
            self.assertTrue(split.meta["train_subsample_applied"])
            self.assertFalse(split.meta["train_subsample_skipped"])
            self.assertEqual(split.meta["n_train_available_matches"], 700)
            self.assertEqual(split.meta["n_train_matches"], 140)
            self.assertEqual(split.meta["n_train_selected_matches"], 140)
            self.assertEqual(len(split.train_idx), 1400)
            train_df = df.iloc[split.train_idx].drop_duplicates("match_id")
            self.assertEqual(len(train_df), 140)
            # 700 available train = 70 per tier -> 140 picks 14 per tier.
            self.assertEqual(
                train_df["tier_label"].value_counts().to_dict(),
                {t: 14 for t in TIERS},
            )
            self.assertTrue(
                set(train_df["match_id"]).isdisjoint(
                    set(df.iloc[split.test_idx]["match_id"])
                )
            )
            self.assertTrue(
                set(train_df["match_id"]).isdisjoint(
                    set(df.iloc[split.val_idx]["match_id"])
                )
            )
            assert_pinned_disjoint(split, df)

            # Requested size greater than available -> use all + explicit skip flag.
            split_big = make_pinned_splits(
                df,
                pinned_path=pinned_path,
                seed=42,
                max_train_matches=9999,
            )
            self.assertFalse(split_big.meta["train_subsample_applied"])
            self.assertTrue(split_big.meta["train_subsample_skipped"])
            self.assertEqual(split_big.meta["train_subsample_reason"], "requested_exceeds_available")
            self.assertEqual(split_big.meta["n_train_matches"], 700)
            self.assertEqual(len(split_big.train_idx), 7000)

    def test_evaluator_empty_or_small_stability_returns_none_without_crash(self):
        n_matches = 20
        rows = []
        rng = np.random.default_rng(3)
        for m in range(n_matches):
            for slot in range(10):
                rows.append(
                    {
                        "match_id": f"E{m:03d}",
                        "player_id": f"P{slot}",
                        "team_id": 100 if slot < 5 else 200,
                        "win": int(slot % 2 == 0),
                        "player_rank": (slot % 10) + 1,
                        "score": float(rng.normal()),
                        "win_prob": float(rng.uniform(0.1, 0.9)),
                    }
                )
        eval_df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # No stability cohort at all -> empty stability_eval.
            result = evaluate_predictions(
                "no_stability",
                eval_df,
                scores=eval_df["score"],
                win_prob=eval_df["win_prob"],
                stability_min_matches=20,
                stability_min_players=10,
            )
        self.assertIsNone(result.metrics["split_half_r"])
        self.assertIsNone(result.metrics["split_half_spearman"])
        self.assertIn("stability_reason", result.details)

        # Stability split with 5 players (<10 threshold) -> also None, no crash.
        small_rows = []
        for p in range(5):
            for g in range(20):
                small_rows.append(
                    {
                        "match_id": f"SM{p}_{g}",
                        "player_id": f"SP{p}",
                        "player_rank": p + 1,
                        "cohort": "stability",
                        "game_start_timestamp": 1_700_000_000 + p * 10_000 + g,
                    }
                )
        small_df = pd.DataFrame(small_rows)
        small_split = make_stability_eval(small_df, min_matches=20)
        self.assertEqual(len(small_split.player_ids), 5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result_small = evaluate_predictions(
                "small_stability",
                eval_df,
                scores=eval_df["score"],
                win_prob=eval_df["win_prob"],
                stability_split=small_split,
                stability_min_players=10,
            )
        self.assertIsNone(result_small.metrics["split_half_r"])
        self.assertIsNone(result_small.metrics["split_half_spearman"])
        self.assertTrue(caught)  # note in the log via warning + details
        self.assertEqual(result_small.details["stability"]["n_players"], 5)

        # Out-of-sample guard detects a stability match id leaking into train.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(AssertionError):
                evaluate_predictions(
                    "leaky",
                    eval_df,
                    scores=eval_df["score"],
                    win_prob=eval_df["win_prob"],
                    stability_split=small_split,
                    train_match_ids=["SM0_0"],
                    stability_min_players=1,
                )


if __name__ == "__main__":
    unittest.main()
