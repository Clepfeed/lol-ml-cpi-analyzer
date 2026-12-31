"""Fast Stage 3 smoke tests (synthetic mini-batches, CPU, < 15 s).

Covers:
* pinned split config untouched (1000/500/3408);
* strict causality of Deep-VAEP GRU and Event-VAEP Transformer (1e-6);
* permutation invariance of Set-Transformer and Edge-Graph Transformer;
* Shapley efficiency: sum_i phi_i == P(Blue Win) - 0.5;
* student_tiny_mlp PyTorch vs pure-NumPy parity (1e-5) + JSON round-trip;
* TabMLite smoke;
* synthetic temporal/graph builder smoke;
* import_colab_results.py zip smoke (including zip-slip guard);
* Colab notebook JSON validity + Python syntax check of all code cells.
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

from src.evaluator import LEADERBOARD_COLUMNS, load_leaderboard, update_leaderboard
from src.models_nn.deep_vaep import (
    CausalGRUVAEP,
    build_gru_eval_bar_examples,
    compute_vaep_attribution_from_minute_probs,
    plot_eval_bar_examples,
    prefix_win_probs,
)
from src.models_nn.edge_graph_shapley import (
    EdgeBiasedGraphTransformer,
    monte_carlo_shapley,
    predict_edge_graph_probs,
)
from src.models_nn.event_vaep import (
    CausalEventTransformer,
    compute_event_transformer_attribution,
    delta_t_log,
    prefix_probs_event,
    time_sin_cos,
)
from src.models_nn.graph_cf import (
    EdgeBiasedGraphTransformer as GraphCFEdgeModel,
    SetTransformerCF as GraphCFSetModel,
    build_graph_tensors as graph_cf_build_graph_tensors,
)
from src.models_nn.graph_data import (
    PROXIMITY_MAX_MINUTE,
    PROXIMITY_MIN_MINUTE,
    build_graph_tensors,
    graph_feature_columns,
)
from src.models_nn.set_transformer_cf import SetTransformerCF, compute_cf_impacts
from src.models_nn.stage3_common import ROLE_ORDER, STAGE3_EXPERIMENT_NAME
from src.models_nn.student_export import (
    benchmark_numpy_inference as export_benchmark_numpy_inference,
    predict_student_mlp_with_denorm as export_predict_with_denorm,
    predict_tiny_mlp_numpy as export_predict_tiny_mlp_numpy,
)
from src.models_nn.student_mlp import (
    STUDENT_FEATURE_NAMES,
    TinyMLP,
    benchmark_numpy_inference,
    build_student_features,
    export_tiny_mlp_params,
    predict_student_mlp_with_denorm,
    predict_tiny_mlp_numpy,
    predict_tiny_mlp_torch,
    student_feature_columns,
)
from src.models_nn.tabm_lite import TabMLiteRegressor
from src.models_nn.temporal_data import (
    EVENT_FEATURE_DIM,
    STATE_DIM,
    build_temporal_arrays,
    load_temporal_data,
)
from src.models_nn.teacher import (
    DEFAULT_TEACHER_CONTROLS,
    apply_teacher_score_scaler,
    check_teacher_controls,
    compute_teacher_pareto_front,
    fit_teacher_score_scaler,
    fit_zscore,
    apply_zscore,
    short_match_slice_metrics,
    simplex_grid,
    student_teacher_fidelity,
)
from src.features import (
    STAGE3_MACRO_CANDIDATES,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    available_stage3_macro_features,
    stage3_macro_feature_names,
)
from src.tracker import (
    DEFAULT_LOG_TEMPLATE,
    _format_log_row,
    _upsert_log_row,
)

import import_colab_results


# ---------------------------------------------------------------------------
# Synthetic mini dataset: 2 matches x 10 players x 6 minutes + real events
# ---------------------------------------------------------------------------


def _make_synthetic_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    frames = []
    events = []
    match_ids = ["M1", "M2"]
    for mi, mid in enumerate(match_ids):
        blue_win = 1 if mi == 0 else 0
        for team_idx, (side, team_id) in enumerate((("blue", 100), ("red", 200))):
            for role_idx, role in enumerate(ROLE_ORDER):
                node = team_idx * 5 + role_idx
                pid = 1 + node
                rows.append(
                    {
                        "match_id": mid,
                        "player_id": f"P_{mid}_{node}",
                        "participant_id": pid,
                        "team_id": team_id,
                        "side": side,
                        "position": role,
                        "win": blue_win if side == "blue" else 1 - blue_win,
                        "champion_id": 1 + (node % 3),
                        "champion_name": f"Champ{1 + (node % 3)}",
                        "tier_label": "Gold",
                        "tier_numeric": 4.0,
                        "player_rank": 4.0,
                        "cohort": "general",
                        "f1": float(node) * 0.1 + mi,
                        "f2": float(role_idx) - 2.0,
                        "f3": float(team_idx) * 0.5,
                    }
                )
                for minute in range(6):
                    frames.append(
                        {
                            "match_id": mid,
                            "minute": minute,
                            "participant_id": pid,
                            "role": role,
                            "team_id": team_id,
                            "total_gold": 500.0 + minute * (60.0 + node * 2.0 + (20.0 if side == "blue" else 0.0)),
                            "xp": 0.0 + minute * (80.0 + node + (15.0 if side == "blue" else 0.0)),
                            "level": 1.0 + minute * 0.2 + (0.1 if side == "blue" else 0.0),
                            "cs": minute * (6.0 + role_idx),
                            "pos_x": 1000.0 + minute * 100.0 + node * 30.0,
                            "pos_y": 1000.0 + minute * 80.0 + node * 25.0,
                            "team_dragons": 1.0 if (team_idx == 0 and minute >= 3) else 0.0,
                            "team_barons": 0.0,
                            "team_heralds": 1.0 if (team_idx == 1 and minute >= 2) else 0.0,
                            "team_grubs": 0.0,
                            "team_towers": float(team_idx == 0 and minute >= 4),
                            "team_inhibs": 0.0,
                        }
                    )
        events.extend(
            [
                {
                    "match_id": mid,
                    "timestamp_ms": 1.5 * 60_000,
                    "event_type": "CHAMPION_KILL",
                    "actor_pid": 1,
                    "victim_pid": 6,
                    "assist_pids": [2],
                    "shutdown_bounty": 150.0,
                    "objective_bounty": 0.0,
                    "monster_type": None,
                    "building_type": None,
                    "pos_x": 5000.0,
                    "pos_y": 5000.0,
                },
                {
                    "match_id": mid,
                    "timestamp_ms": 2.5 * 60_000,
                    "event_type": "CHAMPION_KILL",
                    "actor_pid": 7,
                    "victim_pid": 3,
                    "assist_pids": [8, 9],
                    "shutdown_bounty": 0.0,
                    "objective_bounty": 0.0,
                    "monster_type": None,
                    "building_type": None,
                    "pos_x": 6000.0,
                    "pos_y": 6000.0,
                },
                {
                    "match_id": mid,
                    "timestamp_ms": 3.2 * 60_000,
                    "event_type": "ELITE_MONSTER_KILL",
                    "actor_pid": 2,
                    "victim_pid": None,
                    "assist_pids": [],
                    "shutdown_bounty": 0.0,
                    "objective_bounty": 100.0,
                    "monster_type": "DRAGON",
                    "building_type": None,
                    "pos_x": 9000.0,
                    "pos_y": 7000.0,
                },
                {
                    "match_id": mid,
                    "timestamp_ms": 4.5 * 60_000,
                    "event_type": "BUILDING_KILL",
                    "actor_pid": 4,
                    "victim_pid": None,
                    "assist_pids": [],
                    "shutdown_bounty": 0.0,
                    "objective_bounty": 250.0,
                    "monster_type": None,
                    "building_type": "TOWER_BUILDING",
                    "pos_x": 8000.0,
                    "pos_y": 9000.0,
                },
            ]
        )
    pm = pd.DataFrame(rows)
    frames = pd.DataFrame(frames)
    events = pd.DataFrame(events)
    return pm, frames, events


@pytest.fixture(scope="module")
def synth_bundle():
    return _make_synthetic_bundle()


# ---------------------------------------------------------------------------
# 1. Frozen split config untouched
# ---------------------------------------------------------------------------


def test_pinned_eval_config_unchanged():
    path = ROOT / "configs" / "pinned_eval_ids.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["test_match_ids"]) == 1000
    assert len(data["val_match_ids"]) == 500
    assert len(data["stability_match_ids"]) == 3408
    assert len(set(data["test_match_ids"]) & set(data["val_match_ids"])) == 0
    assert len(set(data["test_match_ids"]) & set(data["stability_match_ids"])) == 0
    assert len(set(data["val_match_ids"]) & set(data["stability_match_ids"])) == 0


# ---------------------------------------------------------------------------
# 2. Synthetic builders smoke + causal state prefix
# ---------------------------------------------------------------------------


def test_temporal_and_graph_builder_smoke(synth_bundle):
    pm, frames, events = synth_bundle
    data = build_temporal_arrays(pm, frames, events, ["M1", "M2"], keep_event_records=True)
    assert data.states.shape == (2, 6, STATE_DIM)
    assert data.states.shape[-1] == 58
    assert data.event_features.shape[-1] == EVENT_FEATURE_DIM
    assert data.event_features.shape[1] >= 4
    assert data.event_mask.sum() == 8  # 4 events per match
    assert data.node_row_pos.shape == (2, 10)
    assert np.all(np.isfinite(data.states))
    assert np.all(np.isfinite(data.event_features))
    # Future frames/events (> minute 3) must not change state prefixes <= 3.
    future_frames = frames.copy()
    mask_future = future_frames["minute"] > 3
    for col in ("total_gold", "xp", "level", "cs", "team_dragons", "team_towers"):
        future_frames.loc[mask_future, col] = future_frames.loc[mask_future, col] + 999.0
    future_events = events.copy()
    future_events.loc[future_events["timestamp_ms"] > 3.5 * 60_000, "shutdown_bounty"] = 9999.0
    data2 = build_temporal_arrays(pm, future_frames, future_events, ["M1", "M2"], keep_event_records=True)
    np.testing.assert_allclose(data.states[:, :4, :], data2.states[:, :4, :], atol=1e-6)

    gt = build_graph_tensors(
        pm,
        ["M1", "M2"],
        frames=frames,
        events=events,
        feature_columns=["f1", "f2", "f3"],
        attrs_table=pd.DataFrame(),
        champion_vocab={1: 1, 2: 2, 3: 3},
    )
    assert gt.x.shape == (2, 10, 3)
    assert gt.edge.shape == (2, 10, 10, 7)
    assert gt.role_ids.shape == (2, 10)
    assert gt.champ_ids.shape == (2, 10)
    # Direct lane opponents: node 0 (blue TOP) <-> node 5 (red TOP).
    assert gt.edge[0, 0, 5, 3] == 1.0 and gt.edge[0, 5, 0, 3] == 1.0
    # Directed kills: actor pid 1 (node 0) killed victim pid 6 (node 5) once per match.
    assert np.allclose(gt.edge[:, 0, 5, 0], np.log1p(1.0))
    assert np.allclose(gt.edge[:, 5, 0, 1], np.log1p(1.0))
    # Proximity shares are in [0, 1].
    assert float(gt.edge[:, :, :, 5].min()) >= 0.0
    assert float(gt.edge[:, :, :, 5].max()) <= 1.0 + 1e-6
    assert np.allclose(gt.y, [1.0, 0.0])


# ---------------------------------------------------------------------------
# 3. Strict causality: Deep-VAEP GRU
# ---------------------------------------------------------------------------


def test_deep_vaep_gru_strict_causality():
    torch.manual_seed(3)
    model = CausalGRUVAEP(input_dim=6, hidden_dim=12, num_layers=1, dropout=0.0).eval()
    states = torch.randn(3, 8, 6)
    mask = torch.ones(3, 8, dtype=torch.bool)
    times = torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(3, 8)

    logits_before = model(states, mask)
    prefix_before = prefix_win_probs(model, states, times, mask, cutoff_minute=4)

    states_future = states.clone()
    states_future[:, 5:, :] = states_future[:, 5:, :] * 13.0 + 7.0
    logits_after = model(states_future, mask)
    prefix_after = prefix_win_probs(model, states_future, times, mask, cutoff_minute=4)

    # Steps <= 4 unchanged (prefix P(Win | S_{<=4}) uses steps 0..4).
    assert torch.allclose(logits_before[:, :5], logits_after[:, :5], atol=1e-6)
    assert torch.allclose(prefix_before, prefix_after, atol=1e-6)
    # Sanity: future steps were actually modified and are non-trivial.
    assert not torch.allclose(logits_before[:, 5:], logits_after[:, 5:], atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Strict causality: Event-VAEP Transformer
# ---------------------------------------------------------------------------


def test_event_vaep_transformer_strict_causality():
    torch.manual_seed(5)
    model = CausalEventTransformer(
        state_dim=4, event_dim=5, d_model=16, n_heads=2, n_layers=1, dropout=0.0
    ).eval()
    b, t, e = 2, 5, 3
    fs = torch.randn(b, t, 4)
    ft = torch.arange(t, dtype=torch.float32).unsqueeze(0).expand(b, t)
    fm = torch.ones(b, t, dtype=torch.bool)
    ef = torch.randn(b, e, 5)
    et = torch.tensor([[0.5, 2.5, 4.2], [1.2, 3.1, 6.0]], dtype=torch.float32)
    em = torch.ones(b, e, dtype=torch.bool)
    cutoff = 3.0

    p_before = prefix_probs_event(model, fs, ft, fm, ef, et, em, cutoff_minute=cutoff)
    out_before = model.forward_sequence(fs, ft, fm, ef, et, em)
    early_sorted = out_before["valid"] & (out_before["times"] <= cutoff + 1e-6)

    # Modify frames at minute > 3 and events with time > 3 (features and times).
    fs2 = fs.clone()
    fs2[:, 4, :] = fs2[:, 4, :] - 9.0
    ef2 = ef.clone()
    et2 = et.clone()
    future_events = (et > cutoff)
    ef2[future_events] = ef2[future_events] * 5.0 + 3.0
    et2[future_events] = et2[future_events] + 1.5  # still > cutoff, stays after prefix

    p_after = prefix_probs_event(model, fs2, ft, fm, ef2, et2, em, cutoff_minute=cutoff)
    out_after = model.forward_sequence(fs2, ft, fm, ef2, et2, em)

    assert torch.allclose(p_before, p_after, atol=1e-6)
    assert torch.allclose(
        out_before["logits"][early_sorted], out_after["logits"][early_sorted], atol=1e-6
    )
    # Sanity: the final token logits changed after modifying future tokens.
    assert not torch.allclose(out_before["logits"][:, -1], out_after["logits"][:, -1], atol=1e-3)


# ---------------------------------------------------------------------------
# 5. Set-Transformer permutation invariance + CF masking smoke
# ---------------------------------------------------------------------------


def test_set_transformer_permutation_invariance_and_cf():
    torch.manual_seed(7)
    model = SetTransformerCF(
        n_features=6, n_champs=5, d_model=16, n_heads=2, n_layers=1, dropout=0.0
    ).eval()
    n = 3
    x = torch.randn(n, 10, 6)
    role = torch.arange(5).repeat(2).unsqueeze(0).expand(n, 10).clone()
    champ = torch.randint(0, 5, (n, 10))
    logits = model(x, role, champ)

    perm = torch.tensor([2, 0, 4, 1, 3, 9, 5, 8, 6, 7])
    logits_perm = model(x[:, perm], role[:, perm], champ[:, perm])
    assert torch.allclose(logits, logits_perm, atol=1e-5)

    x_np = x.numpy().astype(np.float32)
    role_np = role.numpy().astype(np.int64)
    champ_np = champ.numpy().astype(np.int64)
    pools = {}
    for r in range(5):
        px = x_np.reshape(-1, 6)[:10] + 0.05 * r
        pools[r] = {"x": px.astype(np.float32), "champ": np.full(len(px), r, dtype=np.int64)}
    res = compute_cf_impacts(
        model, x_np, role_np, champ_np, pools, k=3, seed=0, device="cpu", batch_size=4
    )
    assert res["cf_prob_impact"].shape == (n, 10)
    assert res["cf_logit_impact"].shape == (n, 10)
    assert np.all(np.isfinite(res["cf_prob_impact"]))
    assert np.all(np.isfinite(res["cf_logit_impact"]))
    assert np.allclose(res["win_prob"], torch.sigmoid(logits).detach().numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Edge-Graph Transformer permutation invariance + Shapley efficiency
# ---------------------------------------------------------------------------


def test_edge_graph_transformer_permutation_and_shapley_efficiency():
    torch.manual_seed(11)
    model = EdgeBiasedGraphTransformer(
        n_features=5, n_champs=4, edge_dim=4, d_model=16, n_heads=2, n_layers=1, dropout=0.0
    ).eval()
    n = 3
    x = torch.randn(n, 10, 5)
    role = torch.arange(5).repeat(2).unsqueeze(0).expand(n, 10).clone()
    champ = torch.randint(0, 4, (n, 10))
    edge = torch.randn(n, 10, 10, 4)
    logits = model(x, role, champ, edge)

    # Permute players inside both teams, including rows/cols of the edge matrix.
    perm = torch.tensor([2, 0, 4, 1, 3, 9, 5, 8, 6, 7])
    x_p = x[:, perm]
    role_p = role[:, perm]
    champ_p = champ[:, perm]
    edge_p = edge[:, perm][:, :, perm]
    logits_p = model(x_p, role_p, champ_p, edge_p)
    assert torch.allclose(logits, logits_p, atol=1e-5)

    # Empty coalition -> exactly 0.5.
    empty = torch.zeros((n, 10), dtype=torch.bool)
    assert torch.allclose(torch.sigmoid(model(x, role, champ, edge, empty)), torch.full((n,), 0.5), atol=1e-7)

    # Shapley efficiency: sum_i phi_i == P(Blue Win) - 0.5.
    res = monte_carlo_shapley(
        model,
        x.numpy().astype(np.float32),
        role.numpy().astype(np.int64),
        champ.numpy().astype(np.int64),
        edge.numpy().astype(np.float32),
        m_permutations=6,
        seed=7,
        device="cpu",
        chunk_matches=2,
        max_coalition_batch=64,
    )
    shap = res["shapley"]
    probs = res["win_prob"]
    assert shap.shape == (n, 10)
    assert np.all(np.isfinite(shap))
    eff_error = np.abs(shap.sum(axis=1) - (probs - 0.5))
    assert float(eff_error.max()) < 1e-5
    full_probs = predict_edge_graph_probs(
        model, x.numpy(), role.numpy(), champ.numpy(), edge.numpy(), device="cpu", batch_size=2
    )
    assert np.allclose(probs, full_probs, atol=1e-5)


# ---------------------------------------------------------------------------
# 7. TabMLite smoke
# ---------------------------------------------------------------------------


def test_tabm_lite_smoke():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(96, 5)).astype(np.float32)
    y = (x[:, 0] * 2.0 - x[:, 1] + 0.1 * rng.normal(size=96)).astype(np.float32)
    x[rng.random(x.shape) < 0.03] = np.nan
    model = TabMLiteRegressor(
        hidden_dim=16, n_members=4, n_bins=8, ple_dim=2, n_freq=2,
        epochs=2, batch_size=32, seed=0, device="cpu", verbose=False,
    )
    model.fit(x, y)
    pred = model.predict(x)
    members = model.predict_members(x[:5])
    assert pred.shape == (96,)
    assert np.all(np.isfinite(pred))
    assert members.shape == (5, 4)
    assert np.all(np.isfinite(members))


# ---------------------------------------------------------------------------
# 8. Student TinyMLP: PyTorch vs pure NumPy parity + JSON export
# ---------------------------------------------------------------------------


def test_student_tiny_mlp_torch_numpy_parity():
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    n_features = 8
    names = [f"f{i}" for i in range(n_features)]
    model = TinyMLP(n_features, hidden_dims=(12, 6), activation="relu").eval()
    preproc = {
        "median": rng.normal(size=n_features).astype(np.float32),
        "mean": rng.normal(size=n_features).astype(np.float32),
        "scale": (0.5 + rng.random(n_features)).astype(np.float32),
    }
    params = export_tiny_mlp_params(model, preproc, names, extra={"y_mean": 0.0, "y_scale": 1.0})
    params_json = json.loads(json.dumps(params))
    x = rng.normal(size=(15, n_features)).astype(np.float32) * 2.0
    x[0, 2] = np.nan
    x[4, :] = np.nan

    y_numpy = predict_tiny_mlp_numpy(params_json, x)
    y_torch = predict_tiny_mlp_torch(params_json, x, device="cpu")
    assert y_numpy.shape == (15,)
    assert np.allclose(y_numpy, y_torch, atol=1e-5, rtol=0.0)

    # Denormalization helper applies y_scale / y_mean.
    params_scaled = dict(params_json)
    params_scaled["y_mean"] = 3.0
    params_scaled["y_scale"] = 2.0
    assert np.allclose(
        predict_student_mlp_with_denorm(params_scaled, x), y_numpy * 2.0 + 3.0, atol=1e-5
    )

    # Single-row inference is well under 1 ms (allow generous CI margin).
    latency_ms = benchmark_numpy_inference(params_json, x[:1], repeats=50)
    assert latency_ms < 5.0
    assert latency_ms < 1.0, f"student tiny MLP inference too slow: {latency_ms:.4f} ms"


def test_student_feature_builder_no_other_players():
    frame = pd.DataFrame(
        {
            "position": ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT", "UNKNOWN"],
        }
    )
    for i, name in enumerate(STUDENT_FEATURE_NAMES):
        if name.startswith("role_"):
            continue
        frame[name] = np.arange(len(frame), dtype=float) * (i + 1) * 0.01
    x, names = build_student_features(frame)
    assert names == list(STUDENT_FEATURE_NAMES)
    assert x.shape == (6, len(names))
    assert np.all(np.isfinite(x))
    role_cols = [i for i, n in enumerate(names) if n.startswith("role_")]
    assert np.allclose(x[:5, role_cols].sum(axis=1), 1.0)
    assert np.allclose(x[5, role_cols].sum(), 0.0)  # unknown role -> all zeros


# ---------------------------------------------------------------------------
# 9. Teacher blend helper smoke
# ---------------------------------------------------------------------------


def test_teacher_blend_helpers():
    grid = simplex_grid(3, step=0.25)
    assert len(grid) == 15
    assert all(abs(sum(w) - 1.0) < 1e-9 for w in grid)
    stats = fit_zscore(np.array([1.0, 2.0, 3.0, 4.0]))
    z = apply_zscore(np.array([1.0, 2.0, 3.0, 4.0]), stats)
    assert abs(float(z.mean())) < 1e-5 and abs(float(z.std()) - 1.0) < 1e-5
    fid = student_teacher_fidelity(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    assert fid["teacher_fidelity_r2"] == pytest.approx(1.0)
    assert fid["teacher_fidelity_spearman"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 10. import_colab_results.py smoke test (zip + merge + log + zip-slip)
# ---------------------------------------------------------------------------


def _write_stage3_zip(zip_path: Path) -> None:
    exp_dir = "experiments/20261228_010101_abcdef_stage3_test_model"
    row = {
        "timestamp": "2026-12-28T01:01:01Z",
        "run_id": "20261228_010101_abcdef",
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_test_model",
        "model_type": "unit_test_model",
        "data_source": "player_match.parquet",
        "dataset_tag": "snap_20k",
        "n_train_matches": 13644,
        "n_train_rows": 136440,
        "n_val_matches": 500,
        "n_test_matches": 1000,
        "n_stability_players": 151,
        "split_seed": 42,
        "n_test": 10000,
        "win_roc_auc": 0.81,
        "win_logloss": 0.5,
        "win_brier": 0.18,
        "rank_spearman": 0.55,
        "adjacent_tier_auc": 0.57,
        "split_half_r": 0.9,
        "split_half_spearman": 0.9,
        "within_player_win_auc": 0.61,
        "within_player_on_role_win_auc": 0.62,
        "within_player_score_std": 8.0,
        "on_role_split_half_r": 0.91,
        "on_role_split_half_spearman": 0.9,
        "teammate_corr": 0.4,
        "within_tier_teammate_corr": 0.12,
        "teacher_fidelity_r2": 0.82,
        "teacher_fidelity_spearman": 0.9,
        "note": "test row",
        "report_path": f"{exp_dir}/report.md",
        "experiment_dir": exp_dir,
    }
    for col in LEADERBOARD_COLUMNS:
        row.setdefault(col, np.nan)
    lb = pd.DataFrame([row])[LEADERBOARD_COLUMNS]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("reports/leaderboard_stage3.csv", lb.to_csv(index=False))
        zf.writestr("reports/stage3_summary.json", json.dumps({"ok": True}))
        zf.writestr("docs/STAGE3_FULL_REPORT.md", "# Stage 3 draft\n")
        zf.writestr(f"{exp_dir}/report.md", "# report\n")
        zf.writestr(f"{exp_dir}/metrics.json", json.dumps({"model_name": "stage3_test_model"}))
        zf.writestr("reports/figures/03_stage3_neural/vaep_eval_bar_examples.png", b"\x89PNG\r\n\x1a\nfake")
        zf.writestr("artifacts/student_tiny_mlp_weights.json", json.dumps({"format": "student_tiny_mlp_v1"}))
        zf.writestr("artifacts/stage3_student_ebm_curves.json", json.dumps({"curves": []}))
        zf.writestr("../evil.txt", "must not be extracted")
        zf.writestr("/abs_evil.txt", "must not be extracted")
        zf.writestr("data/player_match.parquet", "not allowed")


def test_import_colab_results_smoke(tmp_path):
    root = tmp_path / "repo"
    (root / "reports").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    # Existing leaderboard row that must survive the merge.
    update_leaderboard(
        {
            "experiment_name": "00_cpi_benchmark",
            "model_name": "benchmark_0_cpi_heuristic",
            "model_type": "heuristic",
            "data_source": "player_match.parquet",
            "win_roc_auc": 0.77,
            "rank_spearman": 0.15,
        },
        root / "reports" / "leaderboard.csv",
    )
    (root / "docs" / "EXPERIMENTS_LOG.md").write_text(DEFAULT_LOG_TEMPLATE, encoding="utf-8")
    existing_log_row = _format_log_row(
        timestamp="2026-12-20T21:26:21Z",
        run_id="20261220_212621_1fd4df",
        model_name="benchmark_0_cpi_heuristic",
        experiment_name="00_cpi_benchmark",
        note="existing row",
        metrics={"win_roc_auc": 0.77},
        report_link="../experiments/existing/report.md",
    )
    _upsert_log_row(root / "docs" / "EXPERIMENTS_LOG.md", "20261220_212621_1fd4df", existing_log_row)
    zip_path = tmp_path / "stage3_colab_results.zip"
    _write_stage3_zip(zip_path)

    summary = import_colab_results.import_colab_results(zip_path, root=root)
    assert summary["leaderboard_rows_merged"] == 1
    assert summary["imported_models"] == ["stage3_test_model"]
    assert summary["experiment_log_rows"] == 1
    # Existing rows preserved + new row merged.
    board = load_leaderboard(root / "reports" / "leaderboard.csv")
    names = set(board["model_name"].astype(str))
    assert "benchmark_0_cpi_heuristic" in names
    assert "stage3_test_model" in names
    new_row = board[board["model_name"] == "stage3_test_model"].iloc[0]
    assert float(new_row["win_roc_auc"]) == pytest.approx(0.81)
    assert float(new_row["teacher_fidelity_r2"]) == pytest.approx(0.82)
    # Files extracted.
    assert (root / "docs" / "STAGE3_FULL_REPORT.md").exists()
    assert (root / "artifacts" / "student_tiny_mlp_weights.json").exists()
    assert (root / "reports" / "figures" / "03_stage3_neural" / "vaep_eval_bar_examples.png").exists()
    assert (root / "experiments" / "20261228_010101_abcdef_stage3_test_model" / "report.md").exists()
    assert (root / "reports" / "leaderboard_stage3.csv").exists()
    # Log updated with the imported run.
    log_text = (root / "docs" / "EXPERIMENTS_LOG.md").read_text(encoding="utf-8")
    assert "20261228_010101_abcdef" in log_text
    assert "stage3_test_model" in log_text
    assert "benchmark_0_cpi_heuristic" in log_text
    # Zip-slip / disallowed files must not be written anywhere.
    assert not (tmp_path / "evil.txt").exists()
    assert not (root / "data" / "player_match.parquet").exists()
    assert any("evil" in s for s in summary["unsafe_files"]) or summary["n_skipped"] >= 1


# ---------------------------------------------------------------------------
# 11. Colab notebook JSON structure + Python syntax of every code cell
# ---------------------------------------------------------------------------


def test_colab_notebook_structure_and_python_syntax():
    path = ROOT / "notebooks" / "03_colab_stage3_neural.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert "nbformat_minor" in nb
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8
    assert isinstance(nb.get("metadata"), dict)

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8, "expected at least 8 executable cells (1..8 in the spec)"
    for i, cell in enumerate(code_cells):
        assert "source" in cell and "outputs" in cell and "metadata" in cell
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        assert src.strip(), f"code cell {i} is empty"
        ast.parse(src, filename=f"03_colab_stage3_neural.ipynb::code_cell_{i}")

    all_code = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in code_cells
    )
    first = "".join(code_cells[0]["source"])
    connect = "".join(code_cells[1]["source"])
    last = "".join(code_cells[-1]["source"])

    # Cell 1: GPU check + optional dependency installs with fallbacks.
    assert "nvidia-smi" in first
    for token in ("pip", "install", "pytabkit", "tabpfn", "interpret"):
        assert token in first
    # Cell 2: both Drive data mode and zip upload/unpack mode.
    assert "DRIVE_DATA_DIR" in connect and ("upload" in connect or "zip" in connect.lower())
    assert "git" in connect and "clone" in connect
    # Cells 3-6: all four training scripts.
    for script in (
        "03a_stage3_deep_vaep.py",
        "03b_stage3_graph_and_cf.py",
        "03c_stage3_tabular_sota.py",
        "03d_stage3_distill_student.py",
    ):
        assert script in all_code
    # Cell 7: draft report generation.
    assert "STAGE3_FULL_REPORT.md" in all_code
    assert "stage3_summary.json" in all_code and "leaderboard_stage3.csv" in all_code
    # Cell 8: zip + Drive copy + automatic Colab download.
    assert "stage3_colab_results.zip" in last
    assert "files.download" in last
    assert "student_tiny_mlp_weights.json" in last
    assert "drive" in last.lower()

    try:
        import nbformat

        nbformat.validate(nb)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 12. Dynamic Stage 3 macro columns (15+): present -> used, absent -> fallback
# ---------------------------------------------------------------------------


def test_stage3_macro_features_dynamic_and_safe_fallback():
    assert len(STAGE3_MACRO_CANDIDATES) >= 15
    # No forbidden / leaky macro candidates.
    assert_no_leaky_columns(STAGE3_MACRO_CANDIDATES)
    assert_no_team_or_outcome_proxies(STAGE3_MACRO_CANDIDATES)

    base = pd.DataFrame(
        {
            "position": ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"],
            "cspm": [7.0, 6.0, 8.0, 8.5, 1.5],
        }
    )
    assert available_stage3_macro_features(base) == ()
    assert stage3_macro_feature_names(base) == ()
    x0, names0 = build_student_features(base)
    assert names0 == list(STUDENT_FEATURE_NAMES)
    assert x0.shape == (5, len(STUDENT_FEATURE_NAMES))
    assert graph_feature_columns(base) == graph_feature_columns()

    macro_cols = [
        "mid_lane_15m_plus_pct",
        "side_lane_15m_plus_pct",
        "core_teamfights_presence_pct",
        "overextend_fights_skipped_count",
        "objective_setup_rate_pct",
    ]
    with_macro = base.copy()
    for col in macro_cols:
        with_macro[col] = np.arange(len(base), dtype=float) + 1.0
        with_macro[f"{col}_role_z"] = np.linspace(-1.0, 1.0, len(base))
    present = available_stage3_macro_features(with_macro)
    assert set(macro_cols).issubset(set(present))
    dyn_names = stage3_macro_feature_names(with_macro)
    for col in macro_cols:
        assert col in dyn_names and f"{col}_role_z" in dyn_names
    x1, names1 = build_student_features(with_macro)
    assert names1 == student_feature_columns(with_macro)
    assert len(names1) == len(STUDENT_FEATURE_NAMES) + 2 * len(macro_cols)
    assert x1.shape == (len(base), len(names1))
    # Values are read from the single row's macro columns.
    idx = names1.index("core_teamfights_presence_pct")
    assert np.allclose(x1[:, idx], with_macro["core_teamfights_presence_pct"].to_numpy())
    graph_cols = graph_feature_columns(with_macro)
    for col in macro_cols:
        assert col in graph_cols and f"{col}_role_z" in graph_cols
        assert col not in graph_feature_columns()

    # Partial presence (only some new columns) is handled gracefully.
    partial = base.copy()
    partial["objective_setup_rate_pct"] = np.arange(len(base), dtype=float)
    assert available_stage3_macro_features(partial) == ("objective_setup_rate_pct",)


# ---------------------------------------------------------------------------
# 13. Event-VAEP continuous time encoding (time_sin_cos + delta_t_log)
# ---------------------------------------------------------------------------


def test_event_time_encoding_and_delta_t_log_causality():
    torch.manual_seed(21)
    freqs = torch.tensor([2.0 * np.pi / 60.0, 2.0 * np.pi / 600.0], dtype=torch.float32)
    t_sec = torch.tensor([[0.0, 15.0, 90.0]], dtype=torch.float32)
    enc = time_sin_cos(t_sec, freqs)
    assert enc.shape == (1, 3, 4)
    assert torch.all(enc.abs() <= 1.0 + 1e-6)

    times = torch.tensor([[1.0, 1.5, 3.0, 5.0]], dtype=torch.float32)
    valid = torch.ones_like(times, dtype=torch.bool)
    dlog = delta_t_log(times, valid)
    assert dlog.shape == times.shape
    assert float(dlog[0, 0]) == 0.0
    assert torch.allclose(dlog[0, 1:], torch.log1p(torch.tensor([0.5, 1.5, 2.0])))
    # Changing future timestamps must not change earlier delta_t_log values.
    times2 = times.clone()
    times2[0, 2:] = torch.tensor([3.5, 9.0])
    assert torch.allclose(delta_t_log(times2, valid)[:, :2], dlog[:, :2], atol=1e-6)


# ---------------------------------------------------------------------------
# 14. VAEP positive_plays / blunders components (GRU + Event Transformer)
# ---------------------------------------------------------------------------


def test_vaep_eval_bar_examples_with_blunder(tmp_path, synth_bundle):
    pm, frames, events = synth_bundle
    data = build_temporal_arrays(pm, frames, events, ["M1", "M2"], keep_event_records=True)
    probs = np.full(data.states.shape[:2], 0.6, dtype=np.float32)
    probs[:, 3:] = 0.4
    examples = build_gru_eval_bar_examples(data, probs, [0])
    assert len(examples) == 1
    assert any(ev["label"] == "Blunder" for ev in examples[0]["events"])
    out = plot_eval_bar_examples(examples, tmp_path / "vaep_eval_bar_examples.png")
    assert out.exists() and out.stat().st_size > 0


def test_vaep_attribution_positive_plays_and_blunders(synth_bundle):
    pm, frames, events = synth_bundle
    data = build_temporal_arrays(pm, frames, events, ["M1", "M2"], keep_event_records=True)
    probs = np.array(
        [
            [0.5, 0.62, 0.58, 0.71, 0.55, 0.90],
            [0.5, 0.44, 0.49, 0.35, 0.40, 0.10],
        ],
        dtype=np.float32,
    )
    attr = compute_vaep_attribution_from_minute_probs(data, probs)
    for key in ("net", "early_15", "mid_late", "positive_plays", "blunders"):
        assert key in attr
        assert attr[key].shape == (2, 10)
        assert np.all(np.isfinite(attr[key]))
    assert float(attr["positive_plays"].sum()) > 0.0
    assert float(attr["blunders"].sum()) > 0.0
    assert float(attr["positive_plays"].min()) >= 0.0
    assert float(attr["blunders"].min()) >= 0.0

    torch.manual_seed(23)
    model = CausalEventTransformer(
        state_dim=STATE_DIM, event_dim=EVENT_FEATURE_DIM, d_model=16, n_heads=2, n_layers=1, dropout=0.0
    ).eval()
    ev_attr = compute_event_transformer_attribution(data, model, 1.0, device="cpu")
    for key in ("net", "early_15", "mid_late", "positive_plays", "blunders", "event_blunder"):
        assert key in ev_attr
    for key in ("net", "early_15", "mid_late", "positive_plays", "blunders"):
        assert ev_attr[key].shape == (2, 10)
        assert np.all(np.isfinite(ev_attr[key]))
    assert float(ev_attr["positive_plays"].min()) >= 0.0
    assert float(ev_attr["blunders"].min()) >= 0.0


# ---------------------------------------------------------------------------
# 15. Graph edges: proximity computed only over minutes 2..14
# ---------------------------------------------------------------------------


def test_graph_edge_proximity_minutes_2_to_14(synth_bundle):
    assert (PROXIMITY_MIN_MINUTE, PROXIMITY_MAX_MINUTE) == (2, 14)
    pm, frames, events = synth_bundle
    fr = frames.copy()
    # Minutes 0..1 artificially close for everyone, minutes >= 2 far apart.
    early = fr["minute"] <= 1
    fr.loc[early, "pos_x"] = 0.0
    fr.loc[early, "pos_y"] = 0.0
    late = fr["minute"] >= 2
    fr.loc[late, "pos_x"] = 1000.0
    fr.loc[late, "pos_y"] = 1000.0
    fr.loc[late & (fr["participant_id"] == 1), "pos_x"] = 9000.0
    fr.loc[late & (fr["participant_id"] == 1), "pos_y"] = 9000.0
    gt = build_graph_tensors(
        pm,
        ["M1", "M2"],
        frames=fr,
        events=events,
        feature_columns=["f1"],
        attrs_table=pd.DataFrame(),
        champion_vocab={1: 1},
    )
    # Node 0 (participant 1) vs node 1 (participant 2) are far in minutes 2..5.
    assert float(gt.edge[0, 0, 1, 5]) == 0.0
    # Self proximity remains 1.
    assert float(gt.edge[0, 0, 0, 5]) == 1.0
    assert gt.edge.shape[-3:-1] == (10, 10)


# ---------------------------------------------------------------------------
# 16. Edge-Graph Shapley with role-baseline coalition profiles
# ---------------------------------------------------------------------------


def test_edge_graph_shapley_role_baseline_efficiency():
    torch.manual_seed(31)
    model = EdgeBiasedGraphTransformer(
        n_features=5, n_champs=4, edge_dim=4, d_model=16, n_heads=2, n_layers=1, dropout=0.0
    ).eval()
    n = 2
    x = torch.randn(n, 10, 5)
    role = torch.arange(5).repeat(2).unsqueeze(0).expand(n, 10).clone()
    champ = torch.randint(0, 4, (n, 10))
    edge = torch.rand(n, 10, 10, 4)
    baseline_x = torch.randn(5, 5).numpy().astype(np.float32)
    baseline_champ = np.arange(5, dtype=np.int64)
    res = monte_carlo_shapley(
        model,
        x.numpy().astype(np.float32),
        role.numpy().astype(np.int64),
        champ.numpy().astype(np.int64),
        edge.numpy().astype(np.float32),
        m_permutations=5,
        seed=3,
        device="cpu",
        chunk_matches=2,
        max_coalition_batch=48,
        baseline_x=baseline_x,
        baseline_champ_ids=baseline_champ,
    )
    shap = res["shapley"]
    probs = res["win_prob"]
    assert shap.shape == (n, 10)
    assert np.all(np.isfinite(shap))
    eff_error = np.abs(shap.sum(axis=1) - (probs - 0.5))
    assert float(eff_error.max()) < 1e-5
    full_probs = predict_edge_graph_probs(
        model, x.numpy(), role.numpy(), champ.numpy(), edge.numpy(), device="cpu", batch_size=2
    )
    assert np.allclose(probs, full_probs, atol=1e-5)


# ---------------------------------------------------------------------------
# 17. Public module paths graph_cf / student_export + torch-free NumPy parity
# ---------------------------------------------------------------------------


def test_graph_cf_and_student_export_modules():
    assert GraphCFSetModel is SetTransformerCF
    assert GraphCFEdgeModel is EdgeBiasedGraphTransformer
    assert graph_cf_build_graph_tensors is build_graph_tensors
    source = (ROOT / "src" / "models_nn" / "student_export.py").read_text(encoding="utf-8")
    assert "import torch" not in source and "from torch" not in source

    torch.manual_seed(37)
    rng = np.random.default_rng(37)
    n_features = 7
    names = [f"f{i}" for i in range(n_features)]
    model = TinyMLP(n_features, hidden_dims=(10, 5), activation="relu").eval()
    preproc = {
        "median": rng.normal(size=n_features).astype(np.float32),
        "mean": rng.normal(size=n_features).astype(np.float32),
        "scale": (0.5 + rng.random(n_features)).astype(np.float32),
    }
    params = json.loads(
        json.dumps(
            export_tiny_mlp_params(model, preproc, names, extra={"y_mean": 55.0, "y_scale": 12.0})
        )
    )
    x = rng.normal(size=(11, n_features)).astype(np.float32)
    x[1, 3] = np.nan
    y_export = export_predict_with_denorm(params, x)
    y_mlp = predict_student_mlp_with_denorm(params, x)
    y_torch = predict_tiny_mlp_torch(params, x, device="cpu") * 12.0 + 55.0
    assert np.allclose(y_export, y_mlp, atol=1e-5)
    assert np.allclose(y_export, y_torch, atol=1e-4)
    assert np.allclose(
        export_predict_tiny_mlp_numpy(params, x),
        predict_tiny_mlp_numpy(params, x),
        atol=1e-6,
    )
    latency = export_benchmark_numpy_inference(params, x[:1], repeats=50)
    assert latency < 1.0


# ---------------------------------------------------------------------------
# 18. Teacher scaling 0..100 (~56), honesty thresholds, Pareto front, <22m slice
# ---------------------------------------------------------------------------


def test_teacher_scaling_pareto_and_short_match_slice():
    z_val = np.linspace(-2.5, 2.5, 200, dtype=np.float32)
    scaler = fit_teacher_score_scaler(z_val)
    scaled = apply_teacher_score_scaler(z_val, scaler)
    assert float(scaled.min()) >= 0.0 and float(scaled.max()) <= 100.0
    assert abs(float(scaled.mean()) - 56.0) < 0.5
    assert np.all(np.diff(scaled) >= -1e-6)
    # Constant scores do not crash.
    const_scaler = fit_teacher_score_scaler(np.ones(10, dtype=np.float32))
    assert np.allclose(apply_teacher_score_scaler(np.ones(3), const_scaler), 56.0)

    # Honesty thresholds follow the Stage 3 target profile.
    assert DEFAULT_TEACHER_CONTROLS["min_rank_spearman"] == pytest.approx(0.55)
    assert DEFAULT_TEACHER_CONTROLS["min_player_rank_spearman"] == pytest.approx(0.88)
    assert DEFAULT_TEACHER_CONTROLS["min_on_role_split_half_r"] == pytest.approx(0.80)
    assert DEFAULT_TEACHER_CONTROLS["min_within_player_win_auc"] == pytest.approx(0.80)
    assert DEFAULT_TEACHER_CONTROLS["max_abs_within_tier_teammate_corr"] <= 0.25
    good = {
        "val_rank_spearman": 0.60,
        "val_adjacent_tier_auc": 0.56,
        "val_win_auc": 0.80,
        "val_within_tier_teammate_corr": 0.15,
        "within_player_win_auc": 0.85,
        "on_role_split_half_r": 0.90,
        "player_rank_spearman": 0.91,
        "split_half_r": 0.90,
    }
    assert check_teacher_controls(good)["all_passed"] is True
    bad = dict(good, val_within_tier_teammate_corr=0.30)
    assert check_teacher_controls(bad)["all_passed"] is False

    row_a = dict(good, weights={"graph": 0.5, "vaep": 0.25, "skill": 0.25})
    row_b = dict(good, val_rank_spearman=0.65, val_within_tier_teammate_corr=0.20, weights={"graph": 1.0})
    row_c = dict(good, val_rank_spearman=0.50, val_within_tier_teammate_corr=0.25, weights={"vaep": 1.0})
    front = compute_teacher_pareto_front([row_a, row_b, row_c])
    assert len(front) == 2
    assert all(r["val_rank_spearman"] >= 0.60 for r in front)

    # Short-match slice (duration < 22m = 1320s).
    rows = []
    for mi, (mid, dur) in enumerate((("MS", 1000.0), ("ML", 2000.0))):
        for node in range(10):
            side_win = 1.0 if (mi == 0 and node < 5) or (mi == 1 and node >= 5) else 0.0
            rows.append(
                {
                    "match_id": mid,
                    "player_id": f"{mid}_{node}",
                    "team_id": 100 if node < 5 else 200,
                    "position": ROLE_ORDER[node % 5],
                    "win": side_win,
                    "tier_label": "Gold",
                    "player_rank": 4.0,
                    "duration_seconds": dur,
                }
            )
    frame = pd.DataFrame(rows)
    idx = frame[frame["match_id"] == "MS"].index.to_numpy()
    scores = frame.iloc[idx]["win"].to_numpy() + 0.1 * np.arange(len(idx))
    win_prob = np.clip(scores, 0.05, 0.95)
    out = short_match_slice_metrics(frame, np.arange(len(frame)), np.r_[scores, np.zeros(len(frame) - len(idx))], max_duration_sec=1320.0)
    assert out["n_matches"] == 1 and out["n_rows"] == 10
    assert out["mean_score"] is not None
    out2 = short_match_slice_metrics(frame, idx, scores, win_prob=win_prob)
    assert out2["n_matches"] == 1
    assert out2["win_roc_auc"] == pytest.approx(1.0)
