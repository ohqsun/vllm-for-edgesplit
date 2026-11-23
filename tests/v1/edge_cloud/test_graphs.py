# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.edge_cloud.graphs import select_graph
from vllm.v1.edge_cloud.protocol import Work


def test_graph_selection_is_stage_and_phase_specific():
    d = Work("d", 1, 0, 8, 1, "decode", True)
    p = Work("p", 0, 0, 0, 1, "prefill", True)
    keys = {(0, 2), (1, 4)}
    assert select_graph(0, (d,), keys) == (2, "graph/2")
    assert select_graph(1, (d, p), keys) == (None, "eager/prefill")
    assert select_graph(2, (d,), keys) == (None, "eager/shape")
