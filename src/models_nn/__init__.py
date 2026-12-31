"""Stage 3 neural, graph, tabular-SOTA and Student distillation models.

Everything in this package is import-safe: no dataset is loaded and no GPU is
touched at import time.  Scripts ``03a``..``03d`` and the Colab notebook build
on these reusable modules.
"""

from __future__ import annotations

__all__ = [
    "deep_vaep",
    "edge_graph_shapley",
    "event_vaep",
    "graph_cf",
    "graph_data",
    "set_transformer_cf",
    "stage3_common",
    "student_export",
    "student_mlp",
    "tabm_lite",
    "temporal_data",
    "teacher",
]
