"""Dataset resolution, schema adaptation and synthetic demo data.

Real data is expected as ``player_match.parquet`` (canonical schema documented
in ``docs/DATA_SCHEMA.md``).  Resolution order:

1. explicit path / ``LOL_PLAYER_MATCH_PARQUET`` env variable
2. ``data/player_match.parquet`` in this repository (and common Colab Drive paths)
3. ``../data/player_match.parquet`` / ``../../data/player_match.parquet``
4. synthetic demo ``data/demo_player_match.parquet`` (auto-generated)

The demo file exists only so the whole pipeline can be verified out of the
box; it is clearly reported as SYNTHETIC in logs/reports.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import ML_LAB_ROOT
from .features import TIER_ORDER, resolve_player_rank

DATA_DIR: Path = ML_LAB_ROOT / "data"
DEMO_PATH: Path = DATA_DIR / "demo_player_match.parquet"
DEMO_SEED: int = 42

_REAL_CANDIDATES: tuple[Path, ...] = (
    DATA_DIR / "player_match.parquet",
    ML_LAB_ROOT.parent / "data" / "player_match.parquet",
    ML_LAB_ROOT.parent.parent / "data" / "player_match.parquet",
    Path("/content/drive/MyDrive/lol-ml-cpi-analyzer/data/player_match.parquet"),
    Path("/content/drive/MyDrive/lol-ml-cpi-analyzer/data/processed/player_match.parquet"),
    Path("/content/lol-ml-cpi-analyzer/data/player_match.parquet"),
    Path("/content/drive/MyDrive/lol_datataker/data/processed/euw1/player_match.parquet"),
)

POSITIONS: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")
CHAMPIONS: tuple[str, ...] = (
    "Ahri",
    "Akali",
    "Aatrox",
    "Amumu",
    "Ashe",
    "Azir",
    "Blitzcrank",
    "Caitlyn",
    "Camille",
    "Darius",
    "Diana",
    "Draven",
    "Ezreal",
    "Fiora",
    "Garen",
    "Graves",
    "Janna",
    "Jarvan IV",
    "Jinx",
    "Kai'Sa",
    "Karma",
    "Katarina",
    "Kayn",
    "LeBlanc",
    "Lee Sin",
    "Leona",
    "Lucian",
    "Lulu",
    "Lux",
    "Malphite",
    "Miss Fortune",
    "Nami",
    "Nautilus",
    "Nidalee",
    "Orianna",
    "Ornn",
    "Riven",
    "Senna",
    "Sett",
    "Sylas",
    "Syndra",
    "Thresh",
    "Vayne",
    "Vi",
    "Viktor",
    "Wukong",
    "Xayah",
    "Yasuo",
    "Yone",
    "Zed",
)

_ROLE_BASE: dict[str, dict[str, float]] = {
    "TOP": {
        "kills": 2.6, "deaths": 3.9, "assists": 5.0, "cspm": 6.9, "gpm": 400.0,
        "dpm": 560.0, "team_dmg": 22.0, "team_gold": 21.0, "dmg_taken": 25.0,
        "vis_m": 0.90, "pink": 3.0, "cc_m": 0.9,
    },
    "JUNGLE": {
        "kills": 2.5, "deaths": 3.8, "assists": 7.0, "cspm": 5.6, "gpm": 385.0,
        "dpm": 480.0, "team_dmg": 19.0, "team_gold": 20.0, "dmg_taken": 25.0,
        "vis_m": 1.20, "pink": 5.0, "cc_m": 1.15,
    },
    "MID": {
        "kills": 4.2, "deaths": 3.5, "assists": 6.0, "cspm": 7.2, "gpm": 410.0,
        "dpm": 690.0, "team_dmg": 24.0, "team_gold": 22.0, "dmg_taken": 21.0,
        "vis_m": 1.00, "pink": 3.0, "cc_m": 1.0,
    },
    "BOTTOM": {
        "kills": 5.0, "deaths": 3.3, "assists": 5.5, "cspm": 7.4, "gpm": 425.0,
        "dpm": 650.0, "team_dmg": 26.0, "team_gold": 23.0, "dmg_taken": 17.0,
        "vis_m": 0.95, "pink": 2.5, "cc_m": 0.75,
    },
    "SUPPORT": {
        "kills": 1.0, "deaths": 4.0, "assists": 11.0, "cspm": 1.2, "gpm": 280.0,
        "dpm": 260.0, "team_dmg": 11.0, "team_gold": 17.0, "dmg_taken": 19.0,
        "vis_m": 2.10, "pink": 8.0, "cc_m": 1.75,
    },
}

_TIER_PROBS = np.array([0.06, 0.10, 0.14, 0.16, 0.15, 0.13, 0.10, 0.08, 0.05, 0.03])


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def generate_demo_dataset(
    n_matches: int = 1100,
    n_regular_players: int = 850,
    n_stability_players: int = 140,
    *,
    min_games_stability: int = 26,
    max_games_stability: int = 35,
    seed: int = DEMO_SEED,
) -> pd.DataFrame:
    """Generate a schema-realistic *synthetic* player_match dataset.

    Every match has 10 players (2 teams x 5 roles), 5 winners and 5 losers,
    rank labels Iron..Challenger and a stability cohort of players with
    >= 26 games.  The data is only a runnable stand-in for real
    ``player_match.parquet``; never treat its metrics as real results.
    """
    n_total = int(n_stability_players) + int(n_regular_players)
    if n_total < 10:
        raise ValueError("Need at least 10 players")
    if n_matches * 10 < n_stability_players * min_games_stability:
        raise ValueError(
            "Not enough match slots for the requested stability player schedule; "
            "increase n_matches or reduce n_stability_players."
        )
    rng = np.random.default_rng(seed)

    # --- players: fixed rank + hidden skill --------------------------------
    ranks = rng.choice(np.arange(1, 11), size=n_total, p=_TIER_PROBS)
    if n_total >= 10:
        # Guarantee every tier is represented even in small test datasets.
        ranks[:10] = np.arange(1, 11)
        rng.shuffle(ranks)
    ranks = ranks.astype(int)
    latent = np.clip(
        (ranks - 1) / 9.0 + rng.normal(0.0, 0.18, size=n_total), -0.15, 1.35
    )
    player_ids = np.array(
        [f"stab_{i:04d}" for i in range(n_stability_players)]
        + [f"reg_{i:04d}" for i in range(n_regular_players)],
        dtype=object,
    )
    cohorts = np.array(
        ["stability"] * n_stability_players + ["general"] * n_regular_players,
        dtype=object,
    )
    regular_indices = np.arange(n_stability_players, n_total)

    # --- schedule stability players into matches ---------------------------
    rosters: list[set[int]] = [set() for _ in range(n_matches)]
    for p_idx in range(n_stability_players):
        k = int(rng.integers(min_games_stability, max_games_stability + 1))
        candidates = [
            m
            for m in range(n_matches)
            if len(rosters[m]) < 10 and p_idx not in rosters[m]
        ]
        if len(candidates) < k:
            raise ValueError("Could not schedule stability players; adjust parameters.")
        chosen = rng.choice(np.asarray(candidates, dtype=int), size=k, replace=False)
        for m in chosen:
            rosters[int(m)].add(p_idx)

    rows: list[dict[str, Any]] = []
    base_ts = 1788220800  # 2026-09-01 00:00:00 UTC (seconds)
    pos_order = list(POSITIONS)
    win_cols = ["win", "kills", "deaths", "assists", "kda"]

    for m in range(n_matches):
        roster = list(rosters[m])
        need = 10 - len(roster)
        if need > 0:
            extras = rng.choice(regular_indices, size=need, replace=False)
            roster.extend(int(x) for x in extras)
        if len(roster) != 10:
            raise AssertionError("Internal roster generation error")
        rng.shuffle(roster)
        team_indices = {"blue": roster[:5], "red": roster[5:]}
        positions_by_team = {
            team: list(rng.permutation(pos_order)) for team in ("blue", "red")
        }
        blue_strength = float(np.mean(latent[team_indices["blue"]]))
        red_strength = float(np.mean(latent[team_indices["red"]]))
        p_blue = float(np.clip(_sigmoid(2.8 * (blue_strength - red_strength)), 0.05, 0.95))
        blue_win = bool(rng.random() < p_blue)

        duration_s = int(np.clip(rng.lognormal(np.log(1900.0), 0.24), 900, 3900))
        dur_m = duration_s / 60.0
        reached_31m = bool(duration_s >= 31 * 60)
        match_id = f"EUN1_{900000 + m}"
        match_time = int(base_ts + m * 1800 + int(rng.integers(0, 600)))

        # Match-level objective state at 31+ minutes (if reached).
        if reached_31m:
            dragons_blue = int(np.clip(round(1.4 + 1.8 * (1 if blue_win else 0) + rng.normal(0, 0.6)), 0, 4))
            dragons_red = int(np.clip(round(1.4 + 1.8 * (0 if blue_win else 1) + rng.normal(0, 0.6)), 0, 4))
            barons_blue = int(np.clip(round(0.3 + 0.9 * (1 if blue_win else 0) + rng.normal(0, 0.3)), 0, 3))
            barons_red = int(np.clip(round(0.3 + 0.9 * (0 if blue_win else 1) + rng.normal(0, 0.3)), 0, 3))
            towers_blue = int(np.clip(round(3.5 + 4.5 * (1 if blue_win else 0) + rng.normal(0, 1.0)), 0, 11))
            towers_red = int(np.clip(round(3.5 + 4.5 * (0 if blue_win else 1) + rng.normal(0, 1.0)), 0, 11))
            grubs_blue = int(np.clip(round(2.5 + 1.5 * (1 if blue_win else 0) + rng.normal(0, 0.8)), 0, 6))
            grubs_red = int(np.clip(round(2.5 + 1.5 * (0 if blue_win else 1) + rng.normal(0, 0.8)), 0, 6))
            inhibs_blue = int(np.clip(round(0.3 + 1.4 * (1 if blue_win else 0) + rng.normal(0, 0.4)), 0, 3))
            inhibs_red = int(np.clip(round(0.3 + 1.4 * (0 if blue_win else 1) + rng.normal(0, 0.4)), 0, 3))
        else:
            dragons_blue = dragons_red = barons_blue = barons_red = 0
            towers_blue = towers_red = grubs_blue = grubs_red = 0
            inhibs_blue = inhibs_red = 0

        for team in ("blue", "red"):
            team_won = blue_win if team == "blue" else (not blue_win)
            win_flag = 1 if team_won else 0
            win_boost = win_flag - 0.5
            for slot, p_idx in enumerate(team_indices[team]):
                p_idx = int(p_idx)
                position = positions_by_team[team][slot]
                base = _ROLE_BASE[position]
                skill = float(latent[p_idx])
                perf = float(
                    np.clip(0.62 * skill + 0.40 * win_boost + rng.normal(0, 0.22), 0.0, 1.5)
                )
                rank = int(ranks[p_idx])

                kills = int(max(0, rng.poisson(max(0.15, base["kills"] + 2.8 * skill + 2.2 * win_boost))))
                deaths = int(max(0, rng.poisson(max(0.25, base["deaths"] - 1.5 * skill - 0.8 * win_boost))))
                assists = int(max(0, rng.poisson(max(0.2, base["assists"] + 2.4 * skill + 2.0 * win_boost))))
                kp = float(np.clip(35 + 32 * skill + 12 * win_boost + rng.normal(0, 8), 8, 95))
                cspm = float(np.clip(base["cspm"] + 2.0 * (skill - 0.5) + 0.8 * win_boost + rng.normal(0, 0.7), 0.2, 11.5))
                gpm = float(np.clip(base["gpm"] + 85 * (skill - 0.5) + 35 * win_boost + rng.normal(0, 30), 150, 800))
                team_damage_pct = float(np.clip(base["team_dmg"] + 6.0 * (skill - 0.5) + 2.5 * win_boost + rng.normal(0, 3.2), 5, 45))
                team_gold_pct = float(np.clip(base["team_gold"] + 3.0 * (skill - 0.5) + 1.0 * win_boost + rng.normal(0, 1.8), 8, 35))
                dpm = float(max(80.0, base["dpm"] + 230 * (skill - 0.5) + 90 * win_boost + rng.normal(0, 75)))
                damage_to_champions = float(max(1000.0, dpm * dur_m))
                damage_to_turrets = float(max(0.0, (base["dpm"] * 0.28 + 200 * (skill - 0.5) + 70 * win_boost + rng.normal(0, 45)) * dur_m))
                damage_taken_pct = float(np.clip(base["dmg_taken"] + rng.normal(0, 3.8), 5, 42))
                damage_self_mitigated = float(max(0.0, (180 + 220 * skill + 0.35 * base["dmg_taken"]) * dur_m + rng.normal(0, 1800)))
                time_cc_others = float(max(0.0, base["cc_m"] * dur_m * (0.65 + 0.6 * skill) + rng.normal(0, 12)))
                gold_diff_15 = float(np.clip(rng.normal(950 * (skill - 0.5) + 220 * win_boost, 330), -2500, 2500))
                cs_diff_15 = float(np.clip(rng.normal(22 * (skill - 0.5) + 2.0 * win_boost, 6), -60, 70))
                level_diff_15 = float(np.clip(round(rng.normal(2.2 * (skill - 0.5) + 0.4 * win_boost, 0.6)), -3, 3))
                support_gd15 = float(np.clip(rng.normal(550 * (skill - 0.5) + 150 * win_boost, 300), -2200, 2200))
                jungle_gd15 = float(np.clip(rng.normal(600 * (skill - 0.5) + 180 * win_boost, 330), -2400, 2400))
                top_gd15 = float(np.clip(rng.normal(700 * (skill - 0.5) + 190 * win_boost, 350), -2500, 2500))
                mid_gd15 = float(np.clip(rng.normal(700 * (skill - 0.5) + 190 * win_boost, 340), -2500, 2500))
                bottom_gd15 = float(np.clip(rng.normal(650 * (skill - 0.5) + 180 * win_boost, 340), -2500, 2500))
                team_gd15 = float(np.clip(rng.normal(2200 * (skill - 0.5) + 900 * win_boost, 850), -9000, 9000))
                deaths_15 = int(max(0, rng.poisson(max(0.08, 1.25 - 0.9 * skill))))
                jg_deaths_15 = int(max(0, rng.poisson(max(0.05, 0.35 * (1.1 - skill)))))
                plates_taken = int(np.clip(rng.poisson(max(0.1, base["pink"] * 0.9 + 4.2 * skill + 1.5 * win_boost)), 0, 15))
                opp_plates = int(np.clip(rng.poisson(max(0.1, 4.5 * (1.05 - skill) - 1.2 * win_boost)), 0, 15))
                first_death_s = int(np.clip(rng.normal(620 - 260 * skill - 60 * win_boost, 140), 60, 1500))
                first_blood_victim = bool(deaths_15 >= 1 and rng.random() < (0.38 * (1.15 - skill)))
                first_blood_kill = bool(kills >= 1 and rng.random() < (0.25 + 0.2 * skill))
                first_blood_assist = bool((assists >= 1) and not first_blood_kill and rng.random() < 0.2)
                gold_unspent = float(np.clip(rng.normal(340, 150), 0, 1300))
                deaths_obj = int(max(0, rng.poisson(max(0.05, 0.75 * (1.1 - skill)))))
                solo_deaths = int(max(0, rng.poisson(max(0.05, 1.15 * (1.15 - skill)))))
                isolated_deaths = int(max(0, rng.poisson(max(0.05, 1.35 * (1.15 - skill)))))
                bounties_given = int(max(0, rng.poisson(max(1.0, 200 * (1.15 - skill)))))
                bounties_collected = int(max(0, rng.poisson(max(1.0, 170 * skill + 40))))
                team_kill_bounties_total = int(max(0, rng.normal(750, 280)))
                team_bounties_presence_pct = float(np.clip(60 + 24 * (skill - 0.5) + rng.normal(0, 12), 0, 100))
                team_objective_bounties_total = int(max(0, rng.normal(650, 350)))
                vision_score = float(max(5.0, base["vis_m"] * dur_m * (0.65 + 0.7 * skill) + rng.normal(0, 6)))
                wards_cleared = int(max(0, rng.poisson(max(0.2, 0.16 * dur_m * (0.5 + skill)))))
                control_wards_bought = int(max(0, rng.poisson(max(0.1, base["pink"] * (0.55 + 0.7 * skill)))))
                first_tower_kill = bool(win_flag and rng.random() < 0.38)
                first_tower_assist = bool(win_flag and not first_tower_kill and rng.random() < 0.30)

                if team == "blue":
                    at31 = {
                        "dragons_team_at_31": dragons_blue,
                        "dragons_enemy_at_31": dragons_red,
                        "barons_team_at_31": barons_blue,
                        "barons_enemy_at_31": barons_red,
                        "towers_team_at_31": towers_blue,
                        "towers_enemy_at_31": towers_red,
                        "voidgrubs_team_at_31": grubs_blue,
                        "voidgrubs_enemy_at_31": grubs_red,
                        "inhibs_team_at_31": inhibs_blue,
                        "inhibs_enemy_at_31": inhibs_red,
                    }
                else:
                    at31 = {
                        "dragons_team_at_31": dragons_red,
                        "dragons_enemy_at_31": dragons_blue,
                        "barons_team_at_31": barons_red,
                        "barons_enemy_at_31": barons_blue,
                        "towers_team_at_31": towers_red,
                        "towers_enemy_at_31": towers_blue,
                        "voidgrubs_team_at_31": grubs_red,
                        "voidgrubs_enemy_at_31": grubs_blue,
                        "inhibs_team_at_31": inhibs_red,
                        "inhibs_enemy_at_31": inhibs_blue,
                    }

                team_id = 100 if team == "blue" else 200
                champion = CHAMPIONS[int(rng.integers(0, len(CHAMPIONS)))]
                lp_gain = int(round(22 * win_flag - 18 * (1 - win_flag) + rng.normal(0, 4)))
                row = {
                    "match_id": match_id,
                    "player_id": str(player_ids[p_idx]),
                    "team_id": team_id,
                    "champion": champion,
                    "position": position,
                    "queue_id": 420,
                    "game_version": "14.24",
                    "game_start_timestamp": match_time,
                    "duration_seconds": duration_s,
                    "win": win_flag,
                    "player_rank": rank,
                    "tier": TIER_ORDER[rank - 1],
                    "cohort": str(cohorts[p_idx]),
                    # --- in-game performance features ----------------------
                    "kills": kills,
                    "deaths": deaths,
                    "assists": assists,
                    "kill_participation_pct": round(kp, 1),
                    "cspm": round(cspm, 2),
                    "gpm": round(gpm, 1),
                    "team_damage_pct": round(team_damage_pct, 1),
                    "team_gold_pct": round(team_gold_pct, 1),
                    "damage_to_champions": round(damage_to_champions, 1),
                    "damage_to_turrets": round(damage_to_turrets, 1),
                    "damage_taken_pct": round(damage_taken_pct, 1),
                    "damage_self_mitigated": round(damage_self_mitigated, 1),
                    "time_ccing_others": round(time_cc_others, 1),
                    "gold_diff_at_15": round(gold_diff_15, 1),
                    "cs_diff_at_15": round(cs_diff_15, 1),
                    "level_diff_at_15": round(level_diff_15, 1),
                    "support_gold_diff_at_15": round(support_gd15, 1),
                    "jungle_gold_diff_at_15": round(jungle_gd15, 1),
                    "top_gold_diff_at_15": round(top_gd15, 1),
                    "mid_gold_diff_at_15": round(mid_gd15, 1),
                    "bottom_gold_diff_at_15": round(bottom_gd15, 1),
                    "team_gold_diff_at_15": round(team_gd15, 1),
                    "deaths_at_15": deaths_15,
                    "deaths_by_enemy_jungler_at_15": jg_deaths_15,
                    "turret_plates_taken": plates_taken,
                    "opp_turret_plates_taken": opp_plates,
                    "first_death_seconds": first_death_s,
                    "first_blood_victim": first_blood_victim,
                    "first_blood_kill": first_blood_kill,
                    "first_blood_assist": first_blood_assist,
                    "gold_unspent_at_death_avg": round(gold_unspent, 1),
                    "deaths_before_objective_60s": deaths_obj,
                    "solo_deaths": solo_deaths,
                    "isolated_deaths": isolated_deaths,
                    "bounties_given": bounties_given,
                    "bounties_collected": bounties_collected,
                    "team_kill_bounties_total": team_kill_bounties_total,
                    "team_bounties_presence_pct": round(team_bounties_presence_pct, 1),
                    "team_objective_bounties_total": team_objective_bounties_total,
                    "vision_score": round(vision_score, 1),
                    "wards_cleared": wards_cleared,
                    "control_wards_bought": control_wards_bought,
                    "first_tower_kill": first_tower_kill,
                    "first_tower_assist": first_tower_assist,
                    "reached_31m": reached_31m,
                    **at31,
                    # --- decoy leaky columns (must be filtered by features.py)
                    "lp_gain": lp_gain,
                }
                rows.append(row)

    frame = pd.DataFrame(rows)
    frame["kda"] = (frame["kills"] + frame["assists"]) / np.maximum(1, frame["deaths"])
    frame["kda"] = frame["kda"].round(2)
    # Cross-match aggregate decoys: forbidden as features, useful for tests.
    frame["player_career_games"] = frame.groupby("player_id")["match_id"].transform("nunique")
    frame["player_avg_kda"] = frame.groupby("player_id")["kda"].transform("mean").round(3)
    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Schema adaptation for real player_match.parquet files
# ---------------------------------------------------------------------------


def _normalize_win(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").round().clip(0, 1).astype("Int64")
    text = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": 1, "win": 1, "won": 1, "victory": 1, "w": 1, "yes": 1, "1": 1, "1.0": 1,
        "false": 0, "loss": 0, "lose": 0, "lost": 0, "defeat": 0, "l": 0, "no": 0, "0": 0, "0.0": 0,
    }
    return text.map(mapping).astype("Int64")


def _normalize_cohort(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.where(series.fillna(False), "stability", "general"), index=series.index)
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.dropna().isin([0, 1]).all():
            return pd.Series(np.where(numeric.fillna(0).astype(float) == 1, "stability", "general"), index=series.index)
    text = series.astype("string").str.strip().str.lower()
    truthy = {"true", "1", "yes", "y", "stability", "stable"}
    falsy = {"false", "0", "no", "n", "general", "control", "regular", "other", "stratified"}
    out = text.where(~text.isin(truthy), "stability")
    out = out.where(~out.isin(falsy), "general")
    return out.fillna("general")


_ROLE_ALIASES: dict[str, str] = {
    "ADC": "BOTTOM",
    "BOT": "BOTTOM",
    "SUP": "SUPPORT",
    "UTILITY": "SUPPORT",
    "MIDDLE": "MID",
    "JG": "JUNGLE",
}


def adapt_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Map common real-data column names to the canonical schema.

    In particular this covers the exact schema emitted by
    ``lol_datataker/schema.py::PLAYER_MATCH_COLUMNS``:
    ``puuid`` -> ``player_id``, ``role`` -> ``position``,
    ``champion_name`` -> ``champion``, ``tier_numeric``/``tier_label`` ->
    ``player_rank``, plus ``duration_sec`` -> ``duration_seconds`` and
    ``queueId``/``queue`` -> ``queue_id`` aliases used by other exports.
    """
    work = df.copy()
    cols = set(work.columns)

    if "match_id" not in cols:
        raise ValueError("player_match must contain a 'match_id' column")
    if "player_id" not in cols:
        alias = next((c for c in ("puuid", "summoner_id", "account_id", "playername") if c in cols), None)
        if alias is None:
            raise ValueError("player_match must contain 'player_id' (or puuid/summoner_id)")
        work = work.rename(columns={alias: "player_id"})
        cols = set(work.columns)
    if "team_id" not in cols:
        alias = next((c for c in ("team", "team_side", "side", "teamid") if c in cols), None)
        if alias is not None:
            work = work.rename(columns={alias: "team_id"})
            cols = set(work.columns)

    if "win" not in cols:
        alias = next((c for c in ("is_win", "victory", "game_won", "won", "game_result", "result") if c in cols), None)
        if alias is not None:
            work["win"] = _normalize_win(work[alias])
    elif "win" in work.columns:
        work["win"] = _normalize_win(work["win"])

    if "cohort" not in cols:
        alias = next(
            (c for c in ("stability_cohort", "is_stability_cohort", "player_cohort", "is_stability") if c in cols),
            None,
        )
        if alias is not None:
            work["cohort"] = _normalize_cohort(work[alias])
    else:
        work["cohort"] = _normalize_cohort(work["cohort"])

    # Role / position alias (lol_datataker emits ``role``).
    if "position" not in cols:
        alias = next(
            (c for c in ("role", "team_position", "individual_position", "lane") if c in cols),
            None,
        )
        if alias is not None:
            work = work.rename(columns={alias: "position"})
            cols = set(work.columns)

    # Champion alias (lol_datataker emits ``champion_name`` + ``champion_id``).
    if "champion" not in cols:
        alias = next(
            (c for c in ("champion_name", "championName", "champion") if c in cols),
            None,
        )
        if alias is not None:
            work = work.rename(columns={alias: "champion"})
            cols = set(work.columns)

    # Duration alias (extractor uses ``duration_seconds``; other exports use *_sec).
    if "duration_seconds" not in cols:
        alias = next(
            (c for c in ("duration_sec", "duration", "game_duration_sec", "gameDuration") if c in cols),
            None,
        )
        if alias is not None:
            work = work.rename(columns={alias: "duration_seconds"})
            cols = set(work.columns)

    # Queue alias (extractor uses ``queue_id``).
    if "queue_id" not in cols:
        alias = next(
            (c for c in ("queueId", "queue", "game_queue_id") if c in cols),
            None,
        )
        if alias is not None:
            work = work.rename(columns={alias: "queue_id"})
            cols = set(work.columns)

    # Derive reached_31m if only duration is available.
    if "reached_31m" not in cols and "duration_seconds" in work.columns:
        duration = pd.to_numeric(work["duration_seconds"], errors="coerce")
        work["reached_31m"] = duration.ge(31 * 60)
        cols = set(work.columns)

    if "player_rank" not in cols:
        for alias in (
            "rank_tier",
            "tier_numeric",
            "tier_label",
            "tier",
            "player_tier",
            "summoner_tier",
            "rank",
        ):
            if alias not in work.columns:
                continue
            resolved = resolve_player_rank(work, alias)
            if resolved.notna().any():
                work["player_rank"] = resolved
                cols = set(work.columns)
                break

    if "position" in work.columns:
        position = work["position"].astype("string").str.upper().str.strip()
        work["position"] = position.replace(_ROLE_ALIASES)
    if "match_id" in work.columns:
        work["match_id"] = work["match_id"].astype(str)
    if "player_id" in work.columns:
        work["player_id"] = work["player_id"].astype(str)
    return work


def ensure_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Return an adapted copy while preserving pandas ``df.attrs`` metadata."""
    attrs = dict(df.attrs)
    adapted = adapt_schema(df)
    adapted.attrs.update(attrs)
    return adapted


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def ensure_demo_dataset(
    path: str | Path | None = None,
    *,
    regenerate: bool = False,
    n_matches: int = 1100,
    seed: int = DEMO_SEED,
) -> Path:
    """Create (or reuse) the synthetic demo parquet file."""
    path = Path(path) if path is not None else DEMO_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not regenerate:
        return path
    demo = generate_demo_dataset(n_matches=n_matches, seed=seed)
    demo.to_parquet(path, index=False)
    return path


def resolve_data_path(
    explicit: str | Path | None = None,
    *,
    allow_demo: bool = True,
    regenerate_demo: bool = False,
) -> tuple[Path, bool]:
    """Return ``(parquet_path, is_demo)`` using the resolution order above."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            # try cwd first, then repository root
            candidate = Path.cwd() / path
            if candidate.exists():
                path = candidate
            else:
                path = ML_LAB_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path.resolve(), "demo" in path.stem.lower()
    env = os.environ.get("LOL_PLAYER_MATCH_PARQUET")
    if env:
        path = Path(env).expanduser()
        if path.exists():
            return path.resolve(), "demo" in path.stem.lower()
    for candidate in _REAL_CANDIDATES:
        if candidate.exists():
            return candidate.resolve(), False
    if not allow_demo:
        raise FileNotFoundError(
            "player_match.parquet not found. Put it in data/ or pass --data."
        )
    path = ensure_demo_dataset(regenerate=regenerate_demo)
    return path.resolve(), True


def load_player_match(
    explicit: str | Path | None = None,
    *,
    allow_demo: bool = True,
    regenerate_demo: bool = False,
    adapt: bool = True,
) -> pd.DataFrame:
    """Load player_match.parquet (real if present, otherwise demo)."""
    path, is_demo = resolve_data_path(
        explicit, allow_demo=allow_demo, regenerate_demo=regenerate_demo
    )
    df = pd.read_parquet(path)
    if adapt:
        df = adapt_schema(df)
    df = df.reset_index(drop=True)
    df.attrs["data_path"] = str(path)
    df.attrs["data_source"] = str(path)
    df.attrs["is_demo"] = bool(is_demo)
    df.attrs["data_rows"] = int(len(df))
    return df


def data_source_label(df: pd.DataFrame) -> str:
    """Short human label for a loaded dataset."""
    path = df.attrs.get("data_path") or df.attrs.get("data_source") or "unknown"
    label = Path(str(path)).name
    if df.attrs.get("is_demo"):
        label += " (SYNTHETIC DEMO)"
    return label
