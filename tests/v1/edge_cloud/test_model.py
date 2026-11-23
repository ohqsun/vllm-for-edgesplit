# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.edge_cloud.model import local_stages
from vllm.v1.edge_cloud.protocol import Layout


def test_owned_layers_cover_each_request_once():
    layout = Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7))
    for entry in range(4):
        edge = local_stages(layout, [entry])
        cloud = local_stages(layout, None)[entry:]
        path = (*edge[:-1], *cloud, edge[-1])
        assert [i for s in path for i in range(*layout.layers(s, 32))] == list(range(32))
