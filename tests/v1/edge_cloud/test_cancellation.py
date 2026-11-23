# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm.v1.edge_cloud.cloud import Cloud
from vllm.v1.edge_cloud.protocol import Layout, Message, Work


def test_protected_cancel_waits_for_paired_b_before_releasing_kv():
    layout = Layout((1, 3), (1, 3), (1, 3))
    model = SimpleNamespace(hf_text_config=SimpleNamespace(hidden_size=1), dtype=torch.float16)
    engine = SimpleNamespace(layout=layout, config=SimpleNamespace(model_config=model),
                             rpc=Mock(return_value=[10000]))
    cloud = Cloud(engine, "weights")
    socket = Mock()
    for r, entry in [("a", 0), ("b", 1)]:
        cloud.open(b"peer", Message("open", r, model_key="weights", entry=entry, length=3))
        cloud.admit(socket)
        u = Work(r, 0, entry, 0, 1, "prefill", True)
        cloud.ledger.begin(u)
        cloud.plan.offer(u, 0)
    first = cloud.plan.next_action()
    assert first.stage == 0
    cloud.receive(socket, b"peer", Message("cancel", "b"), [])
    assert "b" in cloud.ledger.sessions
    final = cloud.plan.next_action()
    assert [u.request for u in final.members] == ["a", "b"]
    key = (final.cycle, final.stage)
    cloud.inflight[key] = final
    engine.rpc.side_effect = [[[key]], [{"s_ns": 10, "e_ns": 20, "f_ns": 22,
                                         "frames": (bytes(4), bytes(4))}], [None]]
    socket.reset_mock()
    cloud.retire(socket)
    socket.send_multipart.assert_called_once()
    assert "b" not in cloud.ledger.sessions
    assert cloud.ledger.sessions["a"].position == 1
