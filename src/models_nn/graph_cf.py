"""Stage 3 10-player graph / counterfactual models (public module).

This file is the canonical import path requested by the Stage 3 specification
(``src/models_nn/graph_cf.py``).  The implementation is split into focused
modules and re-exported here:

* :mod:`src.models_nn.graph_data` -- 10x10 node/edge tensor builder, champion
  attributes, replacement pools (no team totals / no tier / no outcome leaks);
* :mod:`src.models_nn.set_transformer_cf` -- permutation-invariant
  Set-Transformer with Leave-One-Out counterfactual masking (``2A``);
* :mod:`src.models_nn.edge_graph_shapley` -- Edge-Biased Graph Attention
  Transformer + Monte-Carlo Shapley credit assignment (``2B``).
"""

from __future__ import annotations

from .edge_graph_shapley import (
    EdgeBiasedGraphTransformer,
    monte_carlo_shapley,
    predict_edge_graph_probs,
    train_edge_graph_transformer,
)
from .graph_data import (
    EDGE_FEATURE_DIM,
    EDGE_FEATURE_NAMES,
    GRAPH_FEATURE_NUMERIC,
    GraphTensors,
    build_champion_attribute_table,
    build_champion_vocab,
    build_edge_tensor,
    build_graph_tensors,
    build_replacement_pools,
    champion_attribute_columns,
    compute_interaction_counts,
    compute_proximity_features,
    graph_feature_columns,
)
from .set_transformer_cf import (
    SetTransformerCF,
    compute_cf_impacts,
    predict_set_transformer_probs,
    train_set_transformer,
)

__all__ = [
    "EDGE_FEATURE_DIM",
    "EDGE_FEATURE_NAMES",
    "GRAPH_FEATURE_NUMERIC",
    "EdgeBiasedGraphTransformer",
    "GraphTensors",
    "SetTransformerCF",
    "build_champion_attribute_table",
    "build_champion_vocab",
    "build_edge_tensor",
    "build_graph_tensors",
    "build_replacement_pools",
    "champion_attribute_columns",
    "compute_cf_impacts",
    "compute_interaction_counts",
    "compute_proximity_features",
    "graph_feature_columns",
    "monte_carlo_shapley",
    "predict_edge_graph_probs",
    "predict_set_transformer_probs",
    "train_edge_graph_transformer",
    "train_set_transformer",
]
