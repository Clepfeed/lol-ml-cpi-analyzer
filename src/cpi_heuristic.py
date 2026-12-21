"""CPI v2.0 heuristic (Benchmark #0) for the ML lab.

This module is a self-contained copy of calculate_match_cpi and its
supporting constants/helpers from dashboard/cpi.py in the dashboard repository
`lol-match-analytics` (the current heuristic CPI). It is kept verbatim so the
benchmark stays reproducible on Colab where the dashboard package is not
available. tests/test_cpi_heuristic.py checks parity with that module when it
is present locally and skips cleanly in a standalone clone.

Public API
----------
- calculate_match_cpi: one row (dict) -> {score, pillars, modifiers}
- score_cpi_dataframe: pandas DataFrame -> float Series of CPI scores
- attach_cpi_columns: adds cpi / cpi_reason columns
"""

from __future__ import annotations

import math

import pandas as pd

SR_QUEUES = {400, 420, 430, 440, 490}


def _num(val, default=0.0):
    if val is None or (isinstance(val, str) and val == ""):
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def _has_num(val) -> bool:
    """True when val is present and can be interpreted as a non-NaN number."""
    if val is None:
        return False
    if isinstance(val, str) and not val.strip():
        return False
    try:
        return not math.isnan(float(val))
    except (TypeError, ValueError):
        return False


def _bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() == "true"


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _norm(val: float, target: float, scale: float) -> float:
    """Гладкая S-кривая. При val == target возвращает 56.0."""
    return 56.0 + 44.0 * math.tanh((val - target) / scale)


# Ролевые эталоны (откалиброваны под Emerald-Diamond+ с запасом под Master)
ROLE_CONFIG = {
    "BOTTOM": {
        "weights": {"L": 0.22, "E": 0.24, "C": 0.24, "D": 0.18, "O": 0.12},
        "cspm": 7.2, "cspm_scale": 1.6,
        "gpm": 445.0, "gpm_scale": 100.0,
        "dpm_base": 660.0, "dpm_scale": 300.0,
        "kp": 45.0, "kp_scale": 18.0,
        "cc_per_m": 0.75, "cc_scale": 0.9,
        "d30_norm": 4.4,
        "turret_dpm": 240.0, "turret_scale": 220.0,
        "vis_per_m": 0.95, "vis_scale": 0.45,
        "pink_cap": 4.0,
        "dgr_target": 1.00,
        "solo_death_pen": 6.0, "iso_free": 1,
    },
    "MID": {
        "weights": {"L": 0.22, "E": 0.20, "C": 0.28, "D": 0.16, "O": 0.14},
        "cspm": 7.1, "cspm_scale": 1.6,
        "gpm": 420.0, "gpm_scale": 95.0,
        "dpm_base": 690.0, "dpm_scale": 320.0,
        "kp": 49.0, "kp_scale": 18.0,
        "cc_per_m": 1.05, "cc_scale": 1.0,
        "d30_norm": 4.6,
        "turret_dpm": 190.0, "turret_scale": 170.0,
        "vis_per_m": 1.05, "vis_scale": 0.45,
        "pink_cap": 4.0,
        "dgr_target": 1.02,
        "solo_death_pen": 3.5, "iso_free": 2,
    },
    "TOP": {
        "weights": {"L": 0.24, "E": 0.18, "C": 0.22, "D": 0.16, "O": 0.20},
        "cspm": 6.8, "cspm_scale": 1.6,
        "gpm": 405.0, "gpm_scale": 95.0,
        "dpm_base": 620.0, "dpm_scale": 290.0,
        "kp": 38.0, "kp_scale": 18.0,
        "cc_per_m": 0.90, "cc_scale": 0.9,
        "d30_norm": 4.8,
        "turret_dpm": 240.0, "turret_scale": 210.0,
        "vis_per_m": 0.90, "vis_scale": 0.45,
        "pink_cap": 4.0,
        "dgr_target": 0.95,
        "solo_death_pen": 3.5, "iso_free": 3,
    },
    "JUNGLE": {
        "weights": {"L": 0.18, "E": 0.15, "C": 0.29, "D": 0.16, "O": 0.22},
        "cspm": 5.6, "cspm_scale": 1.4,
        "gpm": 390.0, "gpm_scale": 90.0,
        "dpm_base": 490.0, "dpm_scale": 250.0,
        "kp": 55.0, "kp_scale": 17.0,
        "cc_per_m": 1.15, "cc_scale": 0.95,
        "d30_norm": 4.8,
        "turret_dpm": 110.0, "turret_scale": 130.0,
        "vis_per_m": 1.25, "vis_scale": 0.50,
        "pink_cap": 6.0,
        "dgr_target": 0.90,
        "solo_death_pen": 4.0, "iso_free": 3,
    },
    "SUPPORT": {
        "weights": {"L": 0.18, "E": 0.05, "C": 0.30, "D": 0.17, "O": 0.30},
        "cspm": 1.1, "cspm_scale": 0.6,
        "gpm": 280.0, "gpm_scale": 65.0,
        "dpm_base": 290.0, "dpm_scale": 200.0,
        "kp": 58.0, "kp_scale": 16.0,
        "cc_per_m": 1.75, "cc_scale": 1.1,
        "d30_norm": 5.5,
        "turret_dpm": 65.0, "turret_scale": 80.0,
        "vis_per_m": 2.2, "vis_scale": 0.85,
        "pink_cap": 10.0,
        "dgr_target": 0.70,
        "solo_death_pen": 5.5, "iso_free": 1,
    },
}


_ROLE_ALIASES = {
    "ADC": "BOTTOM",
    "BOT": "BOTTOM",
    "SUP": "SUPPORT",
    "UTILITY": "SUPPORT",
    "MIDDLE": "MID",
    "JG": "JUNGLE",
}


def _first_present(row: dict, *keys: str, default=None):
    """Return the first key whose value is present and numeric (if possible)."""
    for key in keys:
        value = row.get(key)
        if _has_num(value):
            return value
    return default


def calculate_match_cpi(row: dict) -> dict:
    # Accept both canonical names and raw lol_datataker export aliases.
    dur_s = _num(
        _first_present(row, "duration_seconds", "duration_sec", "duration", default=0.0),
        0.0,
    )
    if dur_s < 600:  # Игнорируем ремейки/ранние ливы < 10 мин
        return {"score": None, "reason": "remake_or_too_short"}

    try:
        qid = int(
            _first_present(row, "queue_id", "queueId", "queue", default=0) or 0
        )
    except (TypeError, ValueError):
        qid = 0
    if qid and qid not in SR_QUEUES:
        return {"score": None, "reason": "not_summoners_rift"}

    dur_m = dur_s / 60.0
    raw_pos = row.get("position")
    try:
        pos_is_na = bool(pd.isna(raw_pos))
    except (TypeError, ValueError):
        pos_is_na = False
    pos_missing = (
        raw_pos is None
        or pos_is_na
        or (isinstance(raw_pos, str) and raw_pos.strip().lower() in {"", "nan", "none", "<na>"})
    )
    if pos_missing:
        raw_pos = row.get("role", "BOTTOM")
    pos = str(raw_pos).strip().upper()
    pos = _ROLE_ALIASES.get(pos, pos)
    if pos not in ROLE_CONFIG:
        pos = "BOTTOM"
    cfg = ROLE_CONFIG[pos]

    # Базовые метрики
    kills = _num(row.get("kills"), 0.0)
    deaths = _num(row.get("deaths"), 0.0)
    assists = _num(row.get("assists"), 0.0)
    kp = _num(row.get("kill_participation_pct"), 0.0)

    cspm = _num(row.get("cspm"), 0.0)
    gpm = _num(row.get("gpm"), 0.0)
    team_dmg_pct = _num(row.get("team_damage_pct"), 0.0)
    team_gold_pct = max(1.0, _num(row.get("team_gold_pct"), 20.0))
    dmg_champs = _num(row.get("damage_to_champions"), 0.0)
    dmg_turrets = _num(row.get("damage_to_turrets"), 0.0)
    dmg_taken_pct = _num(row.get("damage_taken_pct"), 0.0)
    dmg_mitigated = _num(row.get("damage_self_mitigated"), 0.0)
    cc_others = _num(row.get("time_ccing_others"), 0.0)

    # ==========================================================
    # 1. LANING & EARLY TEMPO (L_score)
    # ==========================================================
    gd15 = _num(row.get("gold_diff_at_15"), 0.0)
    csd15 = _num(row.get("cs_diff_at_15"), 0.0)
    lvld15 = _num(row.get("level_diff_at_15"), 0.0)
    supp_gd15 = _num(row.get("support_gold_diff_at_15"), 0.0)
    jg_gd15 = _num(row.get("jungle_gold_diff_at_15"), 0.0)
    bot_gd15 = _num(row.get("bottom_gold_diff_at_15"), 0.0)
    team_gd15 = _num(row.get("team_gold_diff_at_15"), 0.0)
    allies_gd15 = team_gd15 - gd15
    deaths15 = _num(row.get("deaths_at_15"), 0.0)
    jg_deaths15 = _num(row.get("deaths_by_enemy_jungler_at_15"), 0.0)
    plates_taken = _num(row.get("turret_plates_taken"), 0.0)
    plates_opp = _num(row.get("opp_turret_plates_taken"), 0.0)
    plates_available = _has_num(row.get("turret_plates_taken")) and _has_num(
        row.get("opp_turret_plates_taken")
    )

    # Двусторонняя контекстная поправка @15: учитываем и просевшего,
    # и сильно выигравшего союзника (чтобы не завышать лёгкую линию).
    if pos == "BOTTOM":
        adj_gd15 = (
            gd15
            - 0.35 * min(0.0, supp_gd15)
            - 0.15 * min(0.0, jg_gd15)
            - 0.12 * max(0.0, supp_gd15 - 400.0)
            - 0.08 * max(0.0, jg_gd15 - 600.0)
        )
    elif pos == "SUPPORT":
        adj_gd15 = (
            gd15
            - 0.25 * min(0.0, bot_gd15)
            - 0.10 * max(0.0, bot_gd15 - 500.0)
        )
    else:
        adj_gd15 = (
            gd15
            - 0.15 * min(0.0, jg_gd15)
            - 0.08 * max(0.0, jg_gd15 - 600.0)
        )

    l_gd = _norm(adj_gd15, 0.0, 1200.0)
    l_csd = _norm(csd15, 0.0, 22.0) if pos != "SUPPORT" else _norm(lvld15, 0.0, 1.2)
    l_lvl = _norm(lvld15, 0.0, 1.2)

    item1_diff = _num(row.get("item_1_time_diff_vs_opp_sec"), None)
    if item1_diff is not None:
        l_item = _norm(-item1_diff, 0.0, 140.0)
        L_raw = 0.40 * l_gd + 0.22 * l_csd + 0.15 * l_lvl + 0.23 * l_item
    else:
        L_raw = 0.48 * l_gd + 0.30 * l_csd + 0.22 * l_lvl

    if plates_available:
        plates_adj = 3.0 * math.tanh((plates_taken - plates_opp) / 2.5)
        L_raw += plates_adj

    # Ранние ошибки до 15-й минуты
    first_death_s = _num(row.get("first_death_seconds"), None)
    early_pen = max(0.0, deaths15 - 1.5) * 4.5
    if first_death_s is not None and first_death_s < 210:
        if jg_deaths15 >= 2 and jg_gd15 < -800:
            early_pen += 3.0
        else:
            early_pen += 5.5
    if _bool(row.get("first_blood_victim")):
        early_pen += 2.5
    opp_roam_kills15 = _num(row.get("opp_kills_on_teammates_at_15"), 0.0)
    if (
        _has_num(row.get("opp_kills_on_teammates_at_15"))
        and opp_roam_kills15 >= 2.0
        and gd15 < 400.0
        and csd15 < 10.0
        and _has_num(row.get("turret_plates_taken"))
        and plates_taken == 0.0
    ):
        early_pen += 2.5

    L_score = _clip(L_raw - early_pen)

    # ==========================================================
    # 2. ECONOMIC EFFICIENCY & SCALING (E_score)
    # ==========================================================
    dgr = team_dmg_pct / team_gold_pct
    e_cs = _norm(cspm, cfg["cspm"], cfg["cspm_scale"])
    e_gpm = _norm(gpm, cfg["gpm"], cfg["gpm_scale"])
    e_dgr = _norm(dgr, cfg["dgr_target"], 0.36)

    # Наказание за жадный небэк с полным карманом
    gold_unspent = _num(row.get("gold_unspent_at_death_avg"), 0.0)
    if deaths == 0:
        e_reset = 92.0
    else:
        raw_reset = _norm(-gold_unspent, -720.0, 340.0)
        death_weight = min(1.0, deaths / 3.0)
        e_reset = 70.0 * (1.0 - death_weight) + raw_reset * death_weight

    if pos == "SUPPORT":
        E_raw = 0.45 * e_gpm + 0.30 * e_dgr + 0.25 * e_reset
    else:
        E_raw = 0.30 * e_cs + 0.22 * e_gpm + 0.33 * e_dgr + 0.15 * e_reset

    # Защита от "АФК-пассажира": только при явном АФК-уроне
    if (
        pos in ("BOTTOM", "MID")
        and dgr < 0.70
        and team_dmg_pct < 14.5
        and dur_m >= 18.0
    ):
        cap = 55.0 - max(0.0, (0.70 - dgr) * 45.0)
        E_raw = min(E_raw, max(20.0, cap))

    E_score = _clip(E_raw)

    # ==========================================================
    # 3. COMBAT IMPACT & UTILITY (C_score)
    # ==========================================================
    dpm = dmg_champs / dur_m
    # В коротких играх порог DPM ниже, в 35–40м лейтах выше
    adj_dpm_target = cfg["dpm_base"] * (
        0.72 + 0.38 * min(dur_m, 40.0) / 40.0
    )
    c_dpm = _norm(dpm, adj_dpm_target, cfg["dpm_scale"])

    # Защита от набивателей урона через постоянный фид
    deaths_per_10m = deaths / (dur_m / 10.0)
    if deaths_per_10m > 2.8:
        c_dpm -= min(14.0, (deaths_per_10m - 2.8) * 6.0)

    c_kp = _norm(kp, cfg["kp"], cfg["kp_scale"])
    c_cc = _norm(cc_others / dur_m, cfg["cc_per_m"], cfg["cc_scale"])

    eff_kda = (kills + 0.7 * assists) / max(0.7, deaths)
    c_kda = _norm(eff_kda, 2.8, 2.5)

    # Вклад танкованием/фронтом (особенно важно для TOP/JG/SUP)
    front_metric = dmg_taken_pct + (
        dmg_mitigated / max(1.0, dur_m * 10.0)
    ) * 0.20
    c_front = _norm(front_metric, 20.0, 9.0)

    if pos in ("BOTTOM", "MID"):
        C_raw = 0.42 * c_dpm + 0.28 * c_kp + 0.24 * c_kda + 0.06 * c_cc
    elif pos == "TOP":
        C_raw = (
            0.30 * c_dpm
            + 0.20 * c_kp
            + 0.18 * c_kda
            + 0.14 * c_cc
            + 0.18 * c_front
        )
    elif pos == "JUNGLE":
        C_raw = (
            0.24 * c_dpm
            + 0.28 * c_kp
            + 0.20 * c_kda
            + 0.14 * c_cc
            + 0.14 * c_front
        )
    else:  # SUPPORT
        C_raw = (
            0.12 * c_dpm
            + 0.32 * c_kp
            + 0.20 * c_kda
            + 0.24 * c_cc
            + 0.12 * c_front
        )

    # Bounty / Clutch Impact: личные стрики + присутствие в командных файтах
    bounties_collected = (
        _num(row.get("bounties_collected"), 0.0)
        if _has_num(row.get("bounties_collected"))
        else 0.0
    )
    personal_bounty_bonus = 3.0 * math.tanh(bounties_collected / 600.0)

    team_kill_bounties_total = _num(
        row.get("team_kill_bounties_total"), 0.0
    )
    presence_pct = row.get("team_bounties_presence_pct")
    if team_kill_bounties_total > 0.0 and _has_num(presence_pct):
        presence_adj = 3.0 * math.tanh(
            (_num(presence_pct, 60.0) - 60.0) / 30.0
        )
    else:
        presence_adj = 0.0

    bounty_adj = personal_bounty_bonus + presence_adj
    C_score = _clip(C_raw + bounty_adj)

    # ==========================================================
    # 4. DISCIPLINE & ANTI-THROW (D_score)
    # ==========================================================
    d_per_30 = deaths / max(0.35, dur_m / 30.0)
    d_base = _norm(-d_per_30, -cfg["d30_norm"], 3.4)

    deaths_obj = _num(row.get("deaths_before_objective_60s"), 0.0)
    solo_d = _num(row.get("solo_deaths"), 0.0)
    iso_d = _num(row.get("isolated_deaths"), 0.0)
    bounties_given = _num(row.get("bounties_given"), 0.0)

    throw_pen = (
        deaths_obj * 5.0
        + solo_d * (cfg["solo_death_pen"] * 0.75)
        + max(0.0, iso_d - cfg["iso_free"]) * 2.5
        + min(9.0, bounties_given / 150.0)
    )

    zero_death_bonus = 6.0 if (deaths == 0 and dur_m >= 15.0) else 0.0
    raw_d = d_base + zero_death_bonus - throw_pen
    if raw_d < 20.0:
        D_score = max(8.0, 20.0 - (20.0 - raw_d) * 0.45)
    else:
        D_score = _clip(raw_d)

    # ==========================================================
    # 5. OBJECTIVES, TOWERS & VISION (O_score)
    # ==========================================================
    plates_diff_per_30 = (plates_taken - plates_opp) / max(0.4, dur_m / 30.0)

    o_turret_dmg = _norm(
        dmg_turrets / dur_m, cfg["turret_dpm"], cfg["turret_scale"]
    )
    o_plates = _norm(plates_diff_per_30, 0.0, 9.0)
    first_tower_bonus = (
        7.0
        if _bool(row.get("first_tower_kill"))
        else (3.5 if _bool(row.get("first_tower_assist")) else 0.0)
    )

    vis_per_m = _num(row.get("vision_score"), 0.0) / dur_m
    wards_cleared_m = _num(row.get("wards_cleared"), 0.0) / dur_m
    pinks = min(_num(row.get("control_wards_bought"), 0.0), cfg["pink_cap"])

    o_vis = (
        0.60 * _norm(vis_per_m, cfg["vis_per_m"], cfg["vis_scale"])
        + 0.25 * _norm(wards_cleared_m, 0.22, 0.22)
        + 0.15
        * _norm(
            pinks,
            cfg["pink_cap"] * 0.55,
            cfg["pink_cap"] * 0.45,
        )
    )

    if pos == "SUPPORT":
        O_raw = (
            0.15 * o_turret_dmg
            + 0.15 * o_plates
            + 0.70 * o_vis
            + first_tower_bonus * 0.5
        )
    else:
        O_raw = 0.45 * o_turret_dmg + 0.25 * o_plates + 0.30 * o_vis + first_tower_bonus

    # Если игра дошла до 31+ минуты — учитываем контроль нейтралов и строений
    if _bool(row.get("reached_31m")):
        dr_diff = _num(row.get("dragons_team_at_31"), 0.0) - _num(
            row.get("dragons_enemy_at_31"), 0.0
        )
        br_diff = _num(row.get("barons_team_at_31"), 0.0) - _num(
            row.get("barons_enemy_at_31"), 0.0
        )
        tw_diff = _num(row.get("towers_team_at_31"), 0.0) - _num(
            row.get("towers_enemy_at_31"), 0.0
        )
        grubs_diff = _num(row.get("voidgrubs_team_at_31"), 0.0) - _num(
            row.get("voidgrubs_enemy_at_31"), 0.0
        )
        inhib_diff = _num(row.get("inhibs_team_at_31"), 0.0) - _num(
            row.get("inhibs_enemy_at_31"), 0.0
        )
        diff = (
            dr_diff
            + 1.5 * br_diff
            + 0.35 * tw_diff
            + 0.20 * grubs_diff
            + 1.2 * inhib_diff
        )
        macro_adj = 4.5 * math.tanh(diff / 4.5)
        O_raw += macro_adj

    team_objective_bounties = _num(
        row.get("team_objective_bounties_total"), 0.0
    )
    if team_objective_bounties > 0.0 and allies_gd15 < -500.0:
        O_raw += 2.5 * math.tanh(team_objective_bounties / 1000.0)

    O_score = _clip(O_raw)

    # ==========================================================
    # ИТОГОВАЯ СБОРКА (ВЕСА + ЗАКОН СЛАБОГО ЗВЕНА + КОНТЕКСТ КОМАНДЫ)
    # ==========================================================
    w = cfg["weights"]
    base_cpi = (
        w["L"] * L_score
        + w["E"] * E_score
        + w["C"] * C_score
        + w["D"] * D_score
        + w["O"] * O_score
    )

    # Штраф за провал одного из ключевых столпов ("Закон слабого звена")
    min_pillar = min(L_score, E_score, C_score, D_score, O_score)
    weak_link_pen = (
        (30.0 - min_pillar) * 0.14 if min_pillar < 30.0 else 0.0
    )

    # Контекст силы 4 союзников к 15-й минуте
    team_ctx = 0.0
    if allies_gd15 < -1000 and D_score >= 45.0:
        team_ctx = 5.0 * math.tanh((-allies_gd15 - 1000.0) / 4000.0)
    elif allies_gd15 > 1500 and base_cpi < 58.0:
        team_ctx = -3.5 * math.tanh((allies_gd15 - 1500.0) / 4500.0)

    final_score = max(
        10.0, _clip(base_cpi - weak_link_pen + team_ctx)
    )

    return {
        "score": round(final_score, 1),
        "pillars": {
            "L_laning": round(L_score, 1),
            "E_economy": round(E_score, 1),
            "C_combat": round(C_score, 1),
            "D_discipline": round(D_score, 1),
            "O_objectives": round(O_score, 1),
        },
        "modifiers": {
            "dgr": round(dgr, 2),
            "weak_link_pen": round(weak_link_pen, 1),
            "team_context_adj": round(team_ctx, 1),
            "bounty_adj": round(bounty_adj, 1),
        },
    }

def score_cpi_dataframe(df: pd.DataFrame) -> pd.Series:
    """Return CPI v2.0 scores (0..100, NaN for remakes/unsupported queues)."""
    if df.empty:
        return pd.Series(dtype="float64", index=df.index)
    records = df.to_dict(orient="records")
    scores = []
    for row in records:
        result = calculate_match_cpi(row)
        score = result.get("score")
        scores.append(float("nan") if score is None else float(score))
    return pd.Series(scores, index=df.index, dtype="float64", name="cpi")


def attach_cpi_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with `cpi` and `cpi_reason` columns added."""
    work = df.copy()
    records = work.to_dict(orient="records")
    results = [calculate_match_cpi(row) for row in records]
    work["cpi"] = [r.get("score") for r in results]
    work["cpi_reason"] = [r.get("reason") for r in results]
    return work
