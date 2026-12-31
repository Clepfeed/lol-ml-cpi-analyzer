#!/usr/bin/env python
"""Stage 3B: 10-player Set-Transformer + CF masking and Edge-Graph Shapley.

Uses ``data/match_10p.parquet`` (match target/context) + clean per-player
Stage 2.6 features + DataDragon champion attributes + regularized champion
embeddings with dropout.  No team totals and no ``tier`` enter the features.

* ``stage3_set_transformer_cf`` -- permutation-invariant Set-Transformer
  (intra-team self-attention + cross-team attention) with Leave-One-Out
  counterfactual masking (K=20 same-role train replacements):
  ``cf_prob_impact`` and ``cf_logit_impact``;
* ``stage3_edge_graph_transformer_shapley`` -- Edge-Biased Graph Attention
  Transformer on a 10x10 pairwise edge tensor (kills, assists, lane opponent,
  0..15m proximity <= 2500) with Monte-Carlo Shapley credit (M=32 random
  permutations), exactly additive to ``P(Blue Win) - 0.5``.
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
from src.data import data_source_label, load_player_match
from src.evaluator import ValidationHarness
from src.tracker import ExperimentTracker

from src.models_nn.edge_graph_shapley import (
    monte_carlo_shapley,
    predict_edge_graph_probs,
    train_edge_graph_transformer,
)
from src.models_nn.graph_data import (
    EDGE_FEATURE_NAMES,
    GRAPH_FEATURE_NUMERIC,
    GraphTensors,
    build_champion_attribute_table,
    build_champion_vocab,
    build_graph_tensors,
    build_replacement_pools,
    champion_attribute_columns,
    fit_node_normalizer,
    graph_feature_columns,
    load_graph_timeline_tables,
    transform_node_features,
)
from src.models_nn.set_transformer_cf import (
    compute_cf_impacts,
    predict_set_transformer_probs,
    train_set_transformer,
)
from src.models_nn.stage3_common import (
    ROLE_ORDER,
    STAGE3_EXPERIMENT_NAME,
    build_prediction_records,
    build_stage3_frame,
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
            "Stage 3B requires real data files. Missing:\n  "
            + "\n  ".join(missing)
            + "\nPass --data-dir or set STAGE3_DATA_DIR."
        )
    return paths


def _map_graph_scores(
    frame_len: int, node_row_pos: np.ndarray, values: np.ndarray, idx: np.ndarray
) -> np.ndarray:
    full = np.full(frame_len, np.nan, dtype=np.float64)
    for m in range(node_row_pos.shape[0]):
        for node in range(10):
            r = int(node_row_pos[m, node])
            if r >= 0:
                full[r] = float(values[m, node])
    vals = np.asarray(full[idx], dtype=float)
    finite = np.isfinite(vals)
    if not finite.all():
        med = float(np.nanmedian(vals)) if finite.any() else 0.0
        vals = np.where(finite, vals, med)
    return vals


def _map_graph_win_prob(
    frame_len: int,
    node_row_pos: np.ndarray,
    blue_probs: np.ndarray,
    idx: np.ndarray,
) -> np.ndarray:
    full = np.full(frame_len, np.nan, dtype=np.float64)
    for m in range(node_row_pos.shape[0]):
        p = float(blue_probs[m])
        for node in range(10):
            r = int(node_row_pos[m, node])
            if r >= 0:
                full[r] = p if node < 5 else (1.0 - p)
    vals = np.asarray(full[idx], dtype=float)
    vals = np.where(np.isfinite(vals), vals, 0.5)
    return vals


def _with_match_10p_target(gt: GraphTensors, match_10p_path: Path) -> GraphTensors:
    """Use ``match_10p.blue_win`` as the authoritative Blue-win label."""
    m10 = pd.read_parquet(match_10p_path, columns=["match_id", "blue_win"])
    m10["match_id"] = m10["match_id"].astype(str)
    lookup = dict(
        zip(m10["match_id"], pd.to_numeric(m10["blue_win"], errors="coerce").fillna(0.5))
    )
    vals = np.asarray([lookup.get(str(m), y) for m, y in zip(gt.match_ids, gt.y)], dtype=np.float32)
    gt.y = vals
    gt.meta["target_source"] = "data/match_10p.parquet::blue_win"
    return gt


def _subset_tables(
    frames: pd.DataFrame | None, events: pd.DataFrame | None, match_ids: list[str]
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    wanted = set(match_ids)
    fr = None
    ev = None
    if frames is not None and not frames.empty:
        fr = frames[frames["match_id"].astype(str).isin(wanted)].copy()
    if events is not None and not events.empty:
        ev = events[events["match_id"].astype(str).isin(wanted)].copy()
    return fr, ev


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    paths = _resolve_data_paths(args)
    smoke = bool(args.smoke)
    out_root = Path(tempfile.mkdtemp(prefix="stage3_03b_smoke_")) if smoke else ROOT
    fig_dir = stage3_figures_dir(out_root)
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = stage3_artifacts_dir(out_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        print(f"[03b] SMOKE mode: outputs in {out_root} (leaderboard untouched)")

    df = load_player_match(paths["player_match"])
    split, split_seed, stability_min_matches, split_info = make_stage3_split(
        df, ROOT, exclude_afk_train=True
    )
    print("[03b] building Stage 2.6 feature frame (timeline 1..15 + role Z)...")
    frame = build_stage3_frame(df, paths["frames"], split, exclude_afk_train=True)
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
        f"[03b] split rows: train={len(train_idx)} val={len(val_idx)} "
        f"test={len(test_idx)} stability={len(stab_idx)} (players={len(stability_split.player_ids)})"
    )

    def matches_for(idx: np.ndarray) -> list[str]:
        return frame.iloc[idx]["match_id"].astype(str).unique().tolist()

    match_ids = {k: matches_for(idx) for k, idx in indices.items()}
    all_matches = sorted(set(sum(match_ids.values(), [])))
    print(f"[03b] loading timeline tables for {len(all_matches)} matches (events + 0..15m frames)...")
    raw_frames, raw_events = load_graph_timeline_tables(
        paths["frames"], paths["events"], all_matches
    )
    attrs_table = build_champion_attribute_table(frame)
    base_cols = graph_feature_columns(frame)
    champion_vocab = build_champion_vocab(frame.iloc[train_idx])
    print(
        f"[03b] features: {len(base_cols)} clean/early/process + {len(attrs_table.columns)} DataDragon attrs; "
        f"champions in train vocab: {len(champion_vocab)}; edge dim={len(EDGE_FEATURE_NAMES)}"
    )

    gts: dict[str, GraphTensors] = {}
    for split_name in ("train", "val", "test", "stability"):
        fr_sub, ev_sub = _subset_tables(raw_frames, raw_events, match_ids[split_name])
        gt = build_graph_tensors(
            frame,
            match_ids[split_name],
            frames=fr_sub,
            events=ev_sub,
            feature_columns=base_cols,
            attrs_table=attrs_table,
            champion_vocab=champion_vocab,
        )
        gt = _with_match_10p_target(gt, paths["match_10p"])
        gts[split_name] = gt
        print(f"[03b] graph tensors ({split_name}): x={gt.x.shape} edge={gt.edge.shape} y_mean={gt.y.mean():.3f}")
    # Free raw tables before training.
    del raw_frames, raw_events

    normalizer = fit_node_normalizer(gts["train"].x)
    x_std = {k: transform_node_features(gt.x, normalizer) for k, gt in gts.items()}
    n_champs = len(champion_vocab) + 1
    pools = build_replacement_pools(x_std["train"], gts["train"].role_ids, gts["train"].champ_ids)
    # Role baselines from AFK-clean train for Shapley coalitions: inactive slots
    # are real role-average profiles (not arbitrary zeros).
    _tr_roles = gts["train"].role_ids.reshape(-1)
    _tr_x = x_std["train"].reshape(-1, x_std["train"].shape[-1])
    _tr_champ = gts["train"].champ_ids.reshape(-1)
    baseline_x = np.stack(
        [
            _tr_x[_tr_roles == r].mean(axis=0) if int((_tr_roles == r).sum()) > 0 else np.zeros(_tr_x.shape[-1], dtype=np.float32)
            for r in range(5)
        ]
    ).astype(np.float32)
    baseline_champ = np.zeros(5, dtype=np.int64)
    for r in range(5):
        vals = _tr_champ[_tr_roles == r]
        if len(vals):
            uniq, counts = np.unique(vals, return_counts=True)
            baseline_champ[r] = int(uniq[int(np.argmax(counts))])
    write_json(
        artifacts_dir / "03b_preprocess.json",
        {
            "feature_names": gts["train"].feature_names,
            "base_features": base_cols,
            "champion_attributes": champion_attribute_columns(),
            "edge_features": list(EDGE_FEATURE_NAMES),
            "normalizer": {k: v.tolist() for k, v in normalizer.items()},
            "champion_vocab": {str(k): int(v) for k, v in champion_vocab.items()},
            "target_source": "match_10p.parquet::blue_win",
            "edge_definition": {
                "kills": "directed CHAMPION_KILL actor->victim counts (log1p forward/backward)",
                "assists": "symmetric actor<->assister and assister<->assister collaboration counts (log1p)",
                "lane_opponent": "same role opposite team indicator 1/0",
                "proximity_2_14": "share of minutes 2..14 with pairwise distance <= 2500 map units",
            },
        },
    )

    device = args.device
    if smoke:
        epochs = 1
        d_model = 16
        n_heads = 2
        n_layers = 1
        batch_size = 16
        max_batches = 5
        cf_k = 3
        shapley_m = 8
    else:
        epochs = int(args.epochs or 12)
        d_model = int(args.d_model or 64)
        n_heads = int(args.n_heads or 4)
        n_layers = int(args.n_layers or 2)
        batch_size = int(args.batch_size or 64)
        max_batches = None
        cf_k = int(args.cf_k or 20)
        shapley_m = int(args.shapley_m or 32)

    tracker = ExperimentTracker(workspace_root=out_root)
    harness = ValidationHarness(
        workspace_root=out_root,
        leaderboard_path=out_root / "reports" / "leaderboard.csv",
        seed=split_seed,
        data_source=data_source_label(frame),
        tracker=tracker,
    )

    def _record_and_log(
        *,
        model_name: str,
        model_type: str,
        note: str,
        score_col: str,
        scores_map: dict[str, np.ndarray],
        win_probs: dict[str, np.ndarray],
        extra_cols: dict[str, dict[str, np.ndarray]],
        all_log_variants: list[tuple[str, str, dict[str, np.ndarray]]],
        config: dict[str, Any],
        details: dict[str, Any],
        history_df: pd.DataFrame,
        register_alias_entries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        val_metrics = compute_val_metrics(
            model_name, frame, val_idx, scores_map["val"], win_prob=win_probs["val"]
        )
        records = build_prediction_records(
            frame,
            model_name,
            {"train": train_idx, "val": val_idx, "test": test_idx, "stability": stab_idx},
            scores_map,
            extra_columns={**extra_cols, "win_prob": win_probs},
        )
        save_predictions(out_root, model_name, records)
        runs: dict[str, Any] = {}
        rows_to_log: list[tuple[str, str, str, dict[str, np.ndarray], str]] = [
            (model_name, model_type, note, scores_map, score_col)
        ]
        for variant_name, variant_type, variant_scores in all_log_variants:
            rows_to_log.append(
                (variant_name, variant_type, note + f" [{variant_name}]", variant_scores, variant_name)
            )
        for row_name, row_type, row_note, row_scores, row_score_col in rows_to_log:
            run = run_player_harness(
                harness,
                model_name=row_name,
                model_type=row_type,
                frame=frame,
                split=split,
                stability_split=stability_split,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                stability_idx=stab_idx,
                scores=row_scores,
                win_prob=win_probs,
                note=row_note,
                config={**config, "model_name": row_name},
                details={
                    **details,
                    "score_col": row_score_col,
                    "primary_model": model_name,
                },
                artifacts={"training_history.csv": history_df},
                model_obj=None,
                feature_importance=None,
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
        manifest_entry: dict[str, Any] = {
            "family": "graph",
            "script": "03b_stage3_graph_and_cf.py",
            "model_type": model_type,
            "score_col": score_col,
            "predictions_model": model_name,
            "component_cols": sorted(set(extra_cols.keys())),
            "val_metrics": val_metrics,
            "test_metrics": runs[model_name].result.metrics,
            "stability_details": {
                "player_rank_spearman": runs[model_name].result.details.get("player_rank_spearman"),
                "within_player_win_auc": runs[model_name].result.metrics.get("within_player_win_auc"),
                "on_role_split_half_r": runs[model_name].result.metrics.get("on_role_split_half_r"),
            },
            "run_id": runs[model_name].run_id,
            "experiment_dir": runs[model_name].leaderboard_row.get("experiment_dir"),
            "backend": details.get("backend"),
            "config": config,
        }
        register_manifest(out_root, model_name, manifest_entry)
        for alias in register_alias_entries or []:
            alias_entry = dict(manifest_entry)
            alias_entry.update(alias)
            register_manifest(out_root, alias_entry["model_name"], alias_entry)
        return {"runs": runs, "val_metrics": val_metrics}

    summary: dict[str, Any] = {"timestamp": utc_now_iso(), "smoke": smoke, "models": {}}

    # =====================================================================
    # 2A. Set-Transformer + CF masking
    # =====================================================================
    print("\n[03b] training 2A: stage3_set_transformer_cf ...")
    set_res = train_set_transformer(
        x_std["train"],
        gts["train"].role_ids,
        gts["train"].champ_ids,
        gts["train"].y,
        x_std["val"],
        gts["val"].role_ids,
        gts["val"].champ_ids,
        gts["val"].y,
        n_champs=n_champs,
        epochs=epochs,
        batch_size=batch_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=0.1,
        lr=1.5e-3,
        device=device,
        seed=int(args.seed),
        max_batches_per_epoch=max_batches,
    )
    set_model = set_res["model"]
    set_cf: dict[str, dict[str, np.ndarray]] = {}
    set_probs: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test", "stability"):
        gt = gts[split_name]
        set_cf[split_name] = compute_cf_impacts(
            set_model,
            x_std[split_name],
            gt.role_ids,
            gt.champ_ids,
            pools,
            k=cf_k,
            seed=int(args.seed) + 17,
            device=device,
        )
        set_probs[split_name] = set_cf[split_name]["win_prob"]
    set_scores_main: dict[str, np.ndarray] = {}
    set_scores_logit: dict[str, np.ndarray] = {}
    set_win: dict[str, np.ndarray] = {}
    for split_name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx), ("stability", stab_idx)):
        gt = gts[split_name]
        set_scores_main[split_name] = _map_graph_scores(len(frame), gt.node_row_pos, set_cf[split_name]["cf_prob_impact"], idx)
        set_scores_logit[split_name] = _map_graph_scores(len(frame), gt.node_row_pos, set_cf[split_name]["cf_logit_impact"], idx)
        set_win[split_name] = _map_graph_win_prob(len(frame), gt.node_row_pos, set_probs[split_name], idx)
    set_history = pd.DataFrame(set_res["history"])
    set_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_set_transformer_cf",
        "model_type": "set_transformer_intra_cross_attention_cf",
        "features": {
            "node_features": gts["train"].feature_names,
            "n_features": int(x_std["train"].shape[-1]),
            "clean_early_process_numeric": list(GRAPH_FEATURE_NUMERIC),
            "champion_attributes": champion_attribute_columns(),
            "champion_embedding": {"vocab": int(n_champs), "dim": 12, "dropout": 0.15, "regularized_weight_decay": 1e-4},
            "role_order": list(ROLE_ORDER),
            "excluded": "team totals, tier/tier_numeric, outcome proxies",
        },
        "architecture": "Intra-Team Self-Attention (5) -> Cross-Team Attention (5 opposite) x layers; mean team pooling",
        "counterfactual": {
            "scheme": "Leave-One-Out Counterfactual Masking",
            "K_replacements": int(cf_k),
            "replacement_pool": "same-role players sampled from AFK-clean train",
            "impacts": ["cf_prob_impact", "cf_logit_impact"],
            "sign_convention": "own-team signed: +1 blue, -1 red; positive = helps own team",
        },
        "model": set_res["config"],
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    set_details = {
        "stage": "3B_set_transformer_cf",
        "backend": "pytorch_set_transformer",
        "training_history": set_res["history"],
        "best_val_auc": set_res["best_val_auc"],
        "train_seconds": set_res["train_seconds"],
        "counterfactual_k": int(cf_k),
        "afk_train_filter": split_info["afk_train_filter"],
        "target_source": "data/match_10p.parquet::blue_win",
        "permutation_invariance": "within-team permutations verified by tests",
    }
    summary["models"]["stage3_set_transformer_cf"] = _record_and_log(
        model_name="stage3_set_transformer_cf",
        model_type="set_transformer_intra_cross_attention_cf",
        note="Stage 3B Set-Transformer (intra+cross team attention) with LOO counterfactual masking (cf_prob_impact)",
        score_col="cf_prob_impact",
        scores_map=set_scores_main,
        win_probs=set_win,
        extra_cols={"cf_prob_impact": set_scores_main, "cf_logit_impact": set_scores_logit},
        all_log_variants=[
            ("stage3_set_transformer_cf_logit", "set_transformer_intra_cross_attention_cf_logit", set_scores_logit)
        ],
        config=set_cfg,
        details=set_details,
        history_df=set_history,
        register_alias_entries=[
            {
                "model_name": "stage3_set_transformer_cf_logit",
                "score_col": "cf_logit_impact",
                "model_type": "set_transformer_intra_cross_attention_cf_logit",
            }
        ],
    )

    # =====================================================================
    # 2B. Edge-Biased Graph Attention Transformer + MC Shapley
    # =====================================================================
    print("\n[03b] training 2B: stage3_edge_graph_transformer_shapley ...")
    edge_res = train_edge_graph_transformer(
        x_std["train"],
        gts["train"].role_ids,
        gts["train"].champ_ids,
        gts["train"].edge,
        gts["train"].y,
        x_std["val"],
        gts["val"].role_ids,
        gts["val"].champ_ids,
        gts["val"].edge,
        gts["val"].y,
        n_champs=n_champs,
        epochs=epochs,
        batch_size=batch_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=0.1,
        lr=1.5e-3,
        device=device,
        seed=int(args.seed) + 2,
        max_batches_per_epoch=max_batches,
    )
    edge_model = edge_res["model"]
    shap_raw: dict[str, np.ndarray] = {}
    shap_probs: dict[str, np.ndarray] = {}
    chunk_m = 16 if not smoke else 8
    for split_name in ("train", "val", "test", "stability"):
        gt = gts[split_name]
        print(f"[03b] Monte-Carlo Shapley ({split_name}, M={shapley_m}, N={gt.n_matches})...")
        res_shap = monte_carlo_shapley(
            edge_model,
            x_std[split_name],
            gt.role_ids,
            gt.champ_ids,
            gt.edge,
            m_permutations=shapley_m,
            seed=int(args.seed) + 23,
            device=device,
            chunk_matches=chunk_m,
            baseline_x=baseline_x,
            baseline_champ_ids=baseline_champ,
        )
        shap_raw[split_name] = res_shap["shapley"]
        shap_probs[split_name] = res_shap["win_prob"]
    edge_scores_raw: dict[str, np.ndarray] = {}
    edge_scores_team: dict[str, np.ndarray] = {}
    edge_win: dict[str, np.ndarray] = {}
    edge_eff_errors: dict[str, float] = {}
    for split_name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx), ("stability", stab_idx)):
        gt = gts[split_name]
        raw = shap_raw[split_name]
        signs = np.concatenate([np.ones(5), -np.ones(5)]).astype(np.float32)
        team_signed = raw * signs[None, :]
        eff = np.abs(raw.sum(axis=1) - (shap_probs[split_name] - 0.5))
        edge_eff_errors[split_name] = float(np.max(eff)) if len(eff) else 0.0
        edge_scores_raw[split_name] = _map_graph_scores(len(frame), gt.node_row_pos, raw, idx)
        edge_scores_team[split_name] = _map_graph_scores(len(frame), gt.node_row_pos, team_signed, idx)
        edge_win[split_name] = _map_graph_win_prob(len(frame), gt.node_row_pos, shap_probs[split_name], idx)
    edge_history = pd.DataFrame(edge_res["history"])
    edge_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_edge_graph_transformer_shapley",
        "model_type": "edge_biased_graph_attention_transformer_shapley",
        "features": {
            "node_features": gts["train"].feature_names,
            "n_features": int(x_std["train"].shape[-1]),
            "clean_early_process_numeric": list(GRAPH_FEATURE_NUMERIC),
            "champion_attributes": champion_attribute_columns(),
            "champion_embedding": {"vocab": int(n_champs), "dim": 12, "dropout": 0.15, "regularized_weight_decay": 1e-4},
            "role_order": list(ROLE_ORDER),
            "excluded": "team totals, tier/tier_numeric, outcome proxies",
        },
        "edges": {
            "edge_features": list(EDGE_FEATURE_NAMES),
            "ten_by_ten": True,
            "kills": "CHAMPION_KILL actor->victim directed counts (log1p forward/backward)",
            "assists": "symmetric collaboration counts actor<->assister and assister<->assister (log1p)",
            "lane_opponent": "same role opposite team 1/0",
            "proximity_2_14": "share of minutes 2..14 with distance <= 2500 map units",
        },
        "graph_attention": "attention logits += edge_bias(E_ij); messages = v_j + edge_value(E_ij)",
        "shapley": {
            "estimator": "Monte-Carlo permutation sampling",
            "M_permutations": int(shapley_m),
            "coalition_value": "P(Blue Win | active players real, inactive slots = AFK-clean train role-baseline profile); v(empty)=0.5",
            "efficiency_identity": "sum_i phi_i = P(Blue Win) - 0.5",
            "max_abs_efficiency_error": edge_eff_errors,
        },
        "model": edge_res["config"],
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    edge_details = {
        "stage": "3B_edge_graph_transformer_shapley",
        "backend": "pytorch_edge_graph_transformer",
        "training_history": edge_res["history"],
        "best_val_auc": edge_res["best_val_auc"],
        "train_seconds": edge_res["train_seconds"],
        "shapley_m_permutations": int(shapley_m),
        "shapley_efficiency_max_abs_error": edge_eff_errors,
        "afk_train_filter": split_info["afk_train_filter"],
        "target_source": "data/match_10p.parquet::blue_win",
        "permutation_invariance": "within-team permutations verified by tests",
        "score_convention": "main row = raw Shapley (sum = P(Blue)-0.5); _team row = own-team signed (+blue / -red)",
    }
    summary["models"]["stage3_edge_graph_transformer_shapley"] = _record_and_log(
        model_name="stage3_edge_graph_transformer_shapley",
        model_type="edge_biased_graph_attention_transformer_shapley",
        note="Stage 3B Edge-Graph Transformer + Monte-Carlo Shapley (M permutations, additive to P(Blue Win)-0.5)",
        score_col="shapley_value",
        scores_map=edge_scores_raw,
        win_probs=edge_win,
        extra_cols={"shapley_value": edge_scores_raw, "shapley_team_impact": edge_scores_team},
        all_log_variants=[
            ("stage3_edge_graph_shapley_team", "edge_biased_graph_attention_transformer_shapley_team", edge_scores_team)
        ],
        config=edge_cfg,
        details=edge_details,
        history_df=edge_history,
        register_alias_entries=[
            {
                "model_name": "stage3_edge_graph_shapley_team",
                "score_col": "shapley_team_impact",
                "model_type": "edge_biased_graph_attention_transformer_shapley_team",
            }
        ],
    )
    summary["shapley_efficiency_max_abs_error"] = edge_eff_errors

    summary_path = out_root / "reports" / "stage3_03b_summary.json"
    write_json(summary_path, summary)
    print(f"[03b] done. Summary: {summary_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3B: Set-Transformer CF + Edge-Graph Shapley")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--n-layers", type=int, default=None)
    p.add_argument("--cf-k", type=int, default=None)
    p.add_argument("--shapley-m", type=int, default=None)
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
