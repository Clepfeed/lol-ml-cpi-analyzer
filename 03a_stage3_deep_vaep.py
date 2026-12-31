#!/usr/bin/env python
"""Stage 3A: Causal Deep-VAEP GRU + Causal Event Transformer VAEP.

Two strictly causal temporal models on the frozen Stage 2.6 Pinned Eval Set
(AFK-clean train only; val/test/stability untouched):

* ``stage3_deep_vaep_gru`` -- unidirectional GRU over minute states ``S_t``
  (gold/xp/cs/level diffs by 5 roles, objective diffs, deaths/shutdown bounty
  in minute ``t``, local role growth), temperature-calibrated on ``val``;
* ``stage3_vaep_event_transformer`` -- causal Transformer encoder with
  continuous time encoding over interleaved minute frames and real events
  (CHAMPION_KILL / ELITE_MONSTER_KILL / BUILDING_KILL).

Both produce ``vaep_net_impact``, ``vaep_early_15`` and ``vaep_mid_late``
(player-level own-team win-probability contributions), are logged through
``ValidationHarness`` and render Eval Bar figures for 2-3 real test matches.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import load_player_match
from src.evaluator import ValidationHarness
from src.splits import load_pinned_eval_ids
from src.tracker import ExperimentTracker

from src.models_nn.deep_vaep import (
    build_gru_eval_bar_examples,
    compute_vaep_attribution_from_minute_probs,
    last_valid_logits,
    plot_eval_bar_examples,
    predict_minute_probs,
    train_deep_vaep,
)
from src.models_nn.event_vaep import (
    build_event_eval_bar_examples,
    compute_event_transformer_attribution,
    predict_event_sequence,
    train_event_transformer,
)
from src.models_nn.stage3_common import (
    REQUIRED_STAGE3_FILES,
    STAGE3_EXPERIMENT_NAME,
    build_prediction_records,
    compute_val_metrics,
    make_smoke_subset,
    make_stage3_split,
    make_stage3_stability_split,
    register_manifest,
    run_player_harness,
    save_predictions,
    stage3_artifacts_dir,
    stage3_figures_dir,
)


def _resolve_data_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.data_dir:
        ddir = Path(args.data_dir).expanduser().resolve()
    elif os.environ.get("STAGE3_DATA_DIR"):
        ddir = Path(os.environ["STAGE3_DATA_DIR"]).expanduser().resolve()
    else:
        ddir = ROOT / "data"
    paths = {
        "player_match": ddir / "player_match.parquet",
        "match_10p": ddir / "match_10p.parquet",
        "frames": ddir / "timeline_frames.parquet",
        "events": ddir / "timeline_events.parquet",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Stage 3A requires real data files (data/*.parquet). Missing:\n  "
            + "\n  ".join(missing)
            + "\nPut player_match/match_10p/timeline_frames/timeline_events.parquet "
            "into data/ or pass --data-dir / set STAGE3_DATA_DIR."
        )
    return paths


def _map_node_values_to_frame(frame_len: int, node_row_pos: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full(frame_len, np.nan, dtype=np.float64)
    for m in range(node_row_pos.shape[0]):
        rows = node_row_pos[m]
        ok = rows >= 0
        if ok.any():
            out[rows[ok]] = np.asarray(values[m], dtype=float)[ok]
    finite = np.isfinite(out)
    if not finite.any():
        return np.zeros(frame_len, dtype=np.float64)
    med = float(np.nanmedian(out))
    return np.where(np.isfinite(out), out, med)


def _node_win_prob_to_frame(
    frame_len: int, node_row_pos: np.ndarray, match_blue_prob: np.ndarray
) -> np.ndarray:
    out = np.full(frame_len, np.nan, dtype=np.float64)
    for m in range(node_row_pos.shape[0]):
        p_blue = float(match_blue_prob[m])
        rows = node_row_pos[m]
        for node in range(10):
            r = int(rows[node])
            if r >= 0:
                out[r] = p_blue if node < 5 else (1.0 - p_blue)
    finite = np.isfinite(out)
    if not finite.any():
        return np.full(frame_len, 0.5, dtype=np.float64)
    return np.where(np.isfinite(out), out, 0.5)


def _select_example_matches(data: Any, max_examples: int = 3) -> list[int]:
    if data.events_long is None or data.events_long.empty:
        return list(range(min(max_examples, len(data.match_ids))))
    counts = data.events_long.groupby("match_idx").size()
    # Prefer matches with a rich but not extreme event set (clearest Eval Bar).
    candidates = counts.sort_values(ascending=False).index.tolist()
    picked = [int(m) for m in candidates[:max_examples]]
    return picked or list(range(min(max_examples, len(data.match_ids))))


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    paths = _resolve_data_paths(args)
    smoke = bool(args.smoke)
    out_root = Path(tempfile.mkdtemp(prefix="stage3_03a_smoke_")) if smoke else ROOT
    fig_dir = stage3_figures_dir(out_root)
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = stage3_artifacts_dir(out_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        print(f"[03a] SMOKE mode: outputs in {out_root} (leaderboard untouched)")

    df = load_player_match(paths["player_match"])
    split, split_seed, stability_min_matches, split_info = make_stage3_split(
        df, ROOT, exclude_afk_train=True
    )
    frame = df.copy()
    frame.attrs.update(df.attrs)
    stability_split = make_stage3_stability_split(
        frame, split, min_matches=stability_min_matches
    )
    indices = {
        "train": np.asarray(split.train_idx, dtype=int),
        "val": np.asarray(split.val_idx, dtype=int),
        "test": np.asarray(split.test_idx, dtype=int),
        "stability": stability_split.rows["row_index"].to_numpy(dtype=int),
    }
    stability_min_eff = int(stability_min_matches)
    if smoke:
        frame, split, stability_split, smoke_indices = make_smoke_subset(
            frame, split, stability_split, seed=int(args.seed)
        )
        indices = {
            "train": smoke_indices["train"],
            "val": smoke_indices["val"],
            "test": smoke_indices["test"],
            "stability": stability_split.rows["row_index"].to_numpy(dtype=int),
        }
        stability_min_eff = 1
    train_idx, val_idx, test_idx, stab_idx = (
        indices["train"],
        indices["val"],
        indices["test"],
        indices["stability"],
    )
    print(
        f"[03a] split rows: train={len(train_idx)} val={len(val_idx)} "
        f"test={len(test_idx)} stability={len(stab_idx)} "
        f"(stability players={len(stability_split.player_ids)})"
    )

    def matches_for(idx: np.ndarray) -> list[str]:
        return frame.iloc[idx]["match_id"].astype(str).unique().tolist()

    from src.models_nn.temporal_data import load_temporal_data

    print("[03a] loading causal minute/event tensors...")
    train_data = load_temporal_data(
        frame, matches_for(train_idx), frames_path=paths["frames"], events_path=paths["events"], keep_event_records=True
    )
    val_data = load_temporal_data(
        frame, matches_for(val_idx), frames_path=paths["frames"], events_path=paths["events"], keep_event_records=True
    )
    test_data = load_temporal_data(
        frame, matches_for(test_idx), frames_path=paths["frames"], events_path=paths["events"], keep_event_records=True
    )
    stab_data = load_temporal_data(
        frame, matches_for(stab_idx), frames_path=paths["frames"], events_path=paths["events"], keep_event_records=True
    )
    print(
        f"[03a] tensors: train={train_data.n_matches} val={val_data.n_matches} "
        f"test={test_data.n_matches} stability={stab_data.n_matches}; "
        f"state_dim={train_data.states.shape[-1]} event_dim={train_data.event_features.shape[-1]}"
    )

    device = args.device
    if smoke:
        gru_epochs = int(args.epochs_gru or 1)
        event_epochs = int(args.epochs_event or 1)
        gru_hidden = 16
        event_d_model = 16
        event_heads = 2
        event_layers = 1
        batch_size = 16
        max_batches = 5
        k_smoke = 3
    else:
        gru_epochs = int(args.epochs_gru or 12)
        event_epochs = int(args.epochs_event or 10)
        gru_hidden = int(args.hidden_dim or 96)
        event_d_model = int(args.d_model or 64)
        event_heads = int(args.n_heads or 4)
        event_layers = int(args.n_layers or 2)
        batch_size = int(args.batch_size or 64)
        max_batches = None

    tracker = ExperimentTracker(workspace_root=out_root)
    harness = ValidationHarness(
        workspace_root=out_root,
        leaderboard_path=out_root / "reports" / "leaderboard.csv",
        seed=split_seed,
        data_source=__import__("src.data", fromlist=["data_source_label"]).data_source_label(frame),
        tracker=tracker,
    )

    def _aligned_values(full: np.ndarray, idx: np.ndarray) -> np.ndarray:
        vals = np.asarray(full[idx], dtype=float)
        if np.isnan(vals).any():
            med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
            vals = np.where(np.isnan(vals), med, vals)
        return vals

    def _evaluate_and_log(
        *,
        model_name: str,
        model_type: str,
        note: str,
        data_by_split: dict[str, Any],
        attr_by_split: dict[str, dict[str, np.ndarray]],
        match_probs_by_split: dict[str, np.ndarray],
        config: dict[str, Any],
        details: dict[str, Any],
        history_df: pd.DataFrame,
        extra_figures: list[Path] | None,
    ) -> dict[str, Any]:
        score_components: dict[str, dict[str, np.ndarray]] = {}
        win_probs: dict[str, np.ndarray] = {}
        record_splits = (("train", train_idx), ("val", val_idx), ("test", test_idx), ("stability", stab_idx))
        for split_name, idx in record_splits:
            data = data_by_split[split_name]
            node_pos = data.node_row_pos
            attr = attr_by_split[split_name]
            win_full = _node_win_prob_to_frame(len(frame), node_pos, match_probs_by_split[split_name])
            for comp_key, col in (
                ("net", "vaep_net_impact"),
                ("early_15", "vaep_early_15"),
                ("mid_late", "vaep_mid_late"),
                ("positive_plays", "vaep_positive_plays"),
                ("blunders", "vaep_blunders"),
            ):
                full = _map_node_values_to_frame(len(frame), node_pos, attr[comp_key])
                score_components.setdefault(comp_key, {})[split_name] = _aligned_values(full, idx)
            win_probs[split_name] = _aligned_values(win_full, idx)

        val_metrics = compute_val_metrics(
            model_name,
            frame,
            val_idx,
            score_components["net"]["val"],
            win_prob=win_probs["val"],
        )
        # Save long predictions + manifest for Teacher/Student (main component).
        all_split_keys = ("train", "val", "test", "stability")
        records = build_prediction_records(
            frame,
            model_name,
            {"train": train_idx, "val": val_idx, "test": test_idx, "stability": stab_idx},
            {k: score_components["net"][k] for k in all_split_keys},
            extra_columns={
                "vaep_net_impact": {k: score_components["net"][k] for k in all_split_keys},
                "vaep_early_15": {k: score_components["early_15"][k] for k in all_split_keys},
                "vaep_mid_late": {k: score_components["mid_late"][k] for k in all_split_keys},
                "vaep_positive_plays": {k: score_components["positive_plays"][k] for k in all_split_keys},
                "vaep_blunders": {k: score_components["blunders"][k] for k in all_split_keys},
                "win_prob": win_probs,
            },
        )
        save_predictions(out_root, model_name, records)

        runs: dict[str, Any] = {}
        for comp_key, row_name in (
            ("net", model_name),
            ("early_15", f"{model_name}_early15"),
            ("mid_late", f"{model_name}_mid_late"),
        ):
            scores_map = {k: score_components[comp_key][k] for k in ("val", "test", "stability")}
            run = run_player_harness(
                harness,
                model_name=row_name,
                model_type=model_type if comp_key == "net" else f"{model_type}_{comp_key}",
                frame=frame,
                split=split,
                stability_split=stability_split,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                stability_idx=stab_idx,
                scores=scores_map,
                win_prob=win_probs,
                note=note + (f" [{comp_key}]" if comp_key != "net" else ""),
                config=config,
                details={
                    **details,
                    "vaep_component": comp_key,
                    "vaep_score_column": {
                        "net": "vaep_net_impact",
                        "early_15": "vaep_early_15",
                        "mid_late": "vaep_mid_late",
                    }[comp_key],
                },
                artifacts={
                    "training_history.csv": history_df,
                    "vaep_component_predictions.csv": pd.DataFrame(
                        {
                            "split": ["val"] * len(val_idx) + ["test"] * len(test_idx) + ["stability"] * len(stab_idx),
                            "player_id": np.concatenate([
                                frame.iloc[val_idx]["player_id"].astype(str).to_numpy(),
                                frame.iloc[test_idx]["player_id"].astype(str).to_numpy(),
                                frame.iloc[stab_idx]["player_id"].astype(str).to_numpy(),
                            ]),
                            "match_id": np.concatenate([
                                frame.iloc[val_idx]["match_id"].astype(str).to_numpy(),
                                frame.iloc[test_idx]["match_id"].astype(str).to_numpy(),
                                frame.iloc[stab_idx]["match_id"].astype(str).to_numpy(),
                            ]),
                            "vaep_net_impact": np.concatenate([
                                score_components["net"]["val"], score_components["net"]["test"], score_components["net"]["stability"]
                            ]),
                            "vaep_early_15": np.concatenate([
                                score_components["early_15"]["val"], score_components["early_15"]["test"], score_components["early_15"]["stability"]
                            ]),
                            "vaep_mid_late": np.concatenate([
                                score_components["mid_late"]["val"], score_components["mid_late"]["test"], score_components["mid_late"]["stability"]
                            ]),
                        }
                    ),
                },
                model_obj=None,
                feature_importance=None,
                extra_figures=extra_figures if comp_key == "net" else None,
                make_plots=not args.no_plots,
                dataset_tag="demo" if frame.attrs.get("is_demo") else "snap_20k",
                stability_min_matches=stability_min_eff,
            )
            runs[row_name] = run
            m = run.result.metrics
            print(
                f"[{row_name}] win_auc={format_metric(m.get('win_roc_auc'))} "
                f"rank_rho={format_metric(m.get('rank_spearman'))} "
                f"adj_auc={format_metric(m.get('adjacent_tier_auc'))} "
                f"split_half_r={format_metric(m.get('split_half_r'))} "
                f"within_tier={format_metric(m.get('within_tier_teammate_corr'))} "
                f"player_rank={format_metric(run.result.details.get('player_rank_spearman'))}"
            )
        register_manifest(
            out_root,
            model_name,
            {
                "family": "vaep",
                "script": "03a_stage3_deep_vaep.py",
                "model_type": model_type,
                "score_col": "vaep_net_impact",
                "component_cols": ["vaep_net_impact", "vaep_early_15", "vaep_mid_late", "vaep_positive_plays", "vaep_blunders"],
                "val_metrics": val_metrics,
                "test_metrics": runs[model_name].result.metrics,
                "stability_details": {
                    "player_rank_spearman": runs[model_name].result.details.get("player_rank_spearman"),
                    "within_player_win_auc": runs[model_name].result.metrics.get("within_player_win_auc"),
                    "on_role_split_half_r": runs[model_name].result.metrics.get("on_role_split_half_r"),
                },
                "run_id_net": runs[model_name].run_id,
                "run_id_early15": runs[f"{model_name}_early15"].run_id,
                "run_id_mid_late": runs[f"{model_name}_mid_late"].run_id,
                "experiment_dir_net": runs[model_name].leaderboard_row.get("experiment_dir"),
                "backend": details.get("backend"),
                "config": config,
            },
        )
        return {"runs": runs, "val_metrics": val_metrics, "score_components": score_components, "win_probs": win_probs}

    summary: dict[str, Any] = {"timestamp": utc_now_iso(), "smoke": smoke, "models": {}}

    # =====================================================================
    # 1A. Deep-VAEP GRU
    # =====================================================================
    print("\n[03a] training 1A: stage3_deep_vaep_gru ...")
    gru_res = train_deep_vaep(
        train_data,
        val_data,
        epochs=gru_epochs,
        batch_size=batch_size,
        hidden_dim=gru_hidden,
        num_layers=1,
        dropout=0.1,
        lr=2e-3,
        device=device,
        seed=int(args.seed),
        max_batches_per_epoch=max_batches,
    )
    gru_model, gru_T = gru_res["model"], float(gru_res["temperature"])
    gru_probs: dict[str, np.ndarray] = {}
    gru_match_probs: dict[str, np.ndarray] = {}
    gru_attrs: dict[str, dict[str, np.ndarray]] = {}
    gru_data_by_split = {"train": train_data, "val": val_data, "test": test_data, "stability": stab_data}
    for split_name, data in gru_data_by_split.items():
        probs = predict_minute_probs(gru_model, data, temperature=gru_T, device=device)
        gru_probs[split_name] = probs
        # final calibrated probability from last valid step
        last_idx = np.where(data.state_mask, np.arange(data.state_mask.shape[1])[None, :], -1).max(axis=1)
        last_idx = np.maximum(last_idx, 0)
        gru_match_probs[split_name] = probs[np.arange(len(data.match_ids)), last_idx]
        gru_attrs[split_name] = compute_vaep_attribution_from_minute_probs(data, probs)
    gru_history = pd.DataFrame(gru_res["history"])
    gru_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_deep_vaep_gru",
        "model_type": "causal_gru_vaep",
        "features": {
            "granularity": "minute frames S_t",
            "state_dim": int(train_data.states.shape[-1]),
            "state_features": list(__import__("src.models_nn.temporal_data", fromlist=["STATE_FEATURE_NAMES"]).STATE_FEATURE_NAMES),
            "events_for_attribution": ["CHAMPION_KILL", "ELITE_MONSTER_KILL", "BUILDING_KILL"],
        },
        "causality": "unidirectional GRU; pointwise feature normalization only; per-minute forward-fill",
        "temperature": gru_T,
        "temperature_calibration": "val-only scalar temperature minimizing BCE",
        "model": gru_res["config"],
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    gru_details = {
        "stage": "3A_deep_vaep_gru",
        "backend": "pytorch_gru",
        "temperature": gru_T,
        "training_history": gru_res["history"],
        "best_val_auc": gru_res["best_val_auc"],
        "train_seconds": gru_res["train_seconds"],
        "afk_train_filter": split_info["afk_train_filter"],
        "causality": "strictly causal (verified by tests: future steps > t do not change P(Win | S_<=t) within 1e-6)",
        "vaep_attribution": "delta_P_t credited to events in minute t; quiet minutes -> local per-role gold/xp growth",
        "vaep_components": ["vaep_net_impact", "vaep_early_15", "vaep_mid_late", "vaep_positive_plays", "vaep_blunders"],
    }
    summary["models"]["stage3_deep_vaep_gru"] = _evaluate_and_log(
        model_name="stage3_deep_vaep_gru",
        model_type="causal_gru_vaep",
        note="Stage 3A Deep-VAEP: causal GRU over minute states S_t, val temperature calibration, event/quiet attribution",
        data_by_split=gru_data_by_split,
        attr_by_split=gru_attrs,
        match_probs_by_split=gru_match_probs,
        config=gru_cfg,
        details=gru_details,
        history_df=gru_history,
        extra_figures=None,
    )

    # =====================================================================
    # 1B. Event Transformer VAEP
    # =====================================================================
    print("\n[03a] training 1B: stage3_vaep_event_transformer ...")
    ev_res = train_event_transformer(
        train_data,
        val_data,
        epochs=event_epochs,
        batch_size=batch_size,
        d_model=event_d_model,
        n_heads=event_heads,
        n_layers=event_layers,
        dropout=0.1,
        lr=1.5e-3,
        device=device,
        seed=int(args.seed) + 1,
        max_batches_per_epoch=max_batches,
    )
    ev_model, ev_T = ev_res["model"], float(ev_res["temperature"])
    ev_match_probs: dict[str, np.ndarray] = {}
    ev_attrs: dict[str, dict[str, np.ndarray]] = {}
    ev_data_by_split = {"train": train_data, "val": val_data, "test": test_data, "stability": stab_data}
    for split_name, data in ev_data_by_split.items():
        attr = compute_event_transformer_attribution(data, ev_model, ev_T, device=device)
        ev_attrs[split_name] = attr
        seq = predict_event_sequence(ev_model, data, device=device, batch_size=512)
        probs_seq = 1.0 / (1.0 + np.exp(-np.clip(seq["logits"] / ev_T, -40, 40)))
        valid = seq["valid"]
        last_idx = np.where(valid, np.arange(valid.shape[1])[None, :], -1).max(axis=1)
        last_idx = np.maximum(last_idx, 0)
        ev_match_probs[split_name] = probs_seq[np.arange(len(data.match_ids)), last_idx]
    ev_history = pd.DataFrame(ev_res["history"])
    ev_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_vaep_event_transformer",
        "model_type": "causal_event_transformer_vaep",
        "features": {
            "granularity": "continuous-time interleaved frame + event tokens",
            "event_types": ["CHAMPION_KILL", "ELITE_MONSTER_KILL", "BUILDING_KILL"],
            "event_features": list(__import__("src.models_nn.temporal_data", fromlist=["EVENT_FEATURE_NAMES"]).EVENT_FEATURE_NAMES),
            "state_dim": int(train_data.states.shape[-1]),
            "continuous_time_encoding": "sinusoidal Fourier features of timestamp in minutes (geomspace periods 1/60..120 min) + linear projection",
        },
        "causality": "sorted by continuous time + lower-triangular causal attention mask; pointwise normalization only",
        "temperature": ev_T,
        "temperature_calibration": "val-only scalar temperature minimizing BCE on final token logits",
        "model": ev_res["config"],
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    ev_details = {
        "stage": "3B_vaep_event_transformer",
        "backend": "pytorch_transformer_encoder",
        "temperature": ev_T,
        "training_history": ev_res["history"],
        "best_val_auc": ev_res["best_val_auc"],
        "train_seconds": ev_res["train_seconds"],
        "afk_train_filter": split_info["afk_train_filter"],
        "causality": "strictly causal: future tokens (> cutoff) do not change P(Win | tokens <= cutoff) within 1e-6",
        "vaep_attribution": "per-token delta_P: event tokens credited to exact event participants (eliminates within-minute mixing); frame tokens -> local role growth",
        "vaep_components": ["vaep_net_impact", "vaep_early_15", "vaep_mid_late", "vaep_positive_plays", "vaep_blunders"],
    }
    summary["models"]["stage3_vaep_event_transformer"] = _evaluate_and_log(
        model_name="stage3_vaep_event_transformer",
        model_type="causal_event_transformer_vaep",
        note="Stage 3A Event-VAEP: causal Transformer over continuous-time frame+event tokens with exact per-event delta_P",
        data_by_split=ev_data_by_split,
        attr_by_split=ev_attrs,
        match_probs_by_split=ev_match_probs,
        config=ev_cfg,
        details=ev_details,
        history_df=ev_history,
        extra_figures=None,
    )

    # =====================================================================
    # Eval Bar examples (2-3 real test matches, both models)
    # =====================================================================
    example_match_indices = _select_example_matches(test_data, max_examples=2 if smoke else 3)
    example_fig_paths: dict[str, str] = {}
    if not args.no_plots:
        try:
            gru_examples = build_gru_eval_bar_examples(
                test_data, gru_probs["test"], example_match_indices, title_prefix="Deep-VAEP GRU"
            )
            p_gru = plot_eval_bar_examples(
                gru_examples,
                fig_dir / "vaep_eval_bar_gru_examples.png",
                title="Stage 3A — Eval Bar: Deep-VAEP GRU (real test matches)",
            )
            example_fig_paths["gru"] = str(p_gru)
            ev_examples = build_event_eval_bar_examples(
                test_data, ev_model, ev_T, example_match_indices, device=device, title_prefix="Event-VAEP Transformer"
            )
            p_ev = plot_eval_bar_examples(
                ev_examples,
                fig_dir / "vaep_eval_bar_event_examples.png",
                title="Stage 3A — Eval Bar: Event-VAEP Transformer (real test matches)",
            )
            example_fig_paths["event"] = str(p_ev)
            # Canonical filename requested by Stage 3 spec: SOTA Event-VAEP.
            p_main = plot_eval_bar_examples(
                ev_examples,
                fig_dir / "vaep_eval_bar_examples.png",
                title="Stage 3A — Eval Bar examples (Event-VAEP Transformer, 2-3 real matches)",
            )
            example_fig_paths["canonical"] = str(p_main)
        except Exception as exc:  # pragma: no cover - optional plotting
            warnings.warn(f"Eval Bar examples skipped: {exc}")
    summary["eval_bar_figures"] = example_fig_paths
    summary["example_test_matches"] = [test_data.match_ids[m] for m in example_match_indices]

    summary_path = out_root / "reports" / "stage3_03a_summary.json"
    write_json(summary_path, summary)
    print(f"[03a] done. Summary: {summary_path}")
    write_json(artifacts_dir / "03a_run_meta.json", {"timestamp": utc_now_iso(), "smoke": smoke, "figures": example_fig_paths})
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3A: Causal Deep-VAEP GRU + Event Transformer")
    p.add_argument("--data-dir", default=None, help="Directory with data/*.parquet (default: <repo>/data or STAGE3_DATA_DIR)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--smoke", action="store_true", help="Fast tiny run on a few matches (outputs to a temp dir, leaderboard untouched)")
    p.add_argument("--epochs-gru", type=int, default=None)
    p.add_argument("--epochs-event", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
