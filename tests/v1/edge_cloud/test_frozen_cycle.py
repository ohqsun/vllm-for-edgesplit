# SPDX-License-Identifier: Apache-2.0
"""Check the production dispatch entry point without requiring an accelerator."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.v1.edge_cloud.cloud import Cloud
from vllm.v1.edge_cloud.protocol import Layout, Message, Work


def service():
    layout = Layout(
        (2, 4, 6, 8), (2, 4, 6, 8), (2, 4, 6, 8), inflight=1, frozen_cycle_graph=True
    )
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(hidden_size=8), dtype=SimpleNamespace(itemsize=2)
    )
    engine = SimpleNamespace(
        layout=layout,
        config=SimpleNamespace(model_config=model),
        rpc=Mock(return_value=[100_000]),
    )
    return Cloud(engine, "weights", observe=Mock())


def offer(cloud, name, entry, phase="decode"):
    cloud.open(
        b"edge", Message("open", name, model_key="weights", entry=entry, length=4)
    )
    cloud.admit(Mock())
    unit = Work(name, 0, entry, 0, 1, phase, True)
    cloud.ledger.begin(unit)
    cloud.plan.offer(unit, 100)


@pytest.mark.parametrize("first", range(4))
def test_one_dispatch_per_suffix_and_late_arrival(first):
    cloud = service()
    for entry in range(first, 4):
        offer(cloud, str(entry), entry)
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    method, plan = cloud.engine.rpc.call_args.args
    assert method == "launch_cycle"
    assert [a.stage for a, _ in plan] == list(range(first, 4))
    assert [a.inherited for a, _ in plan] == list(range(4 - first))
    for a, tables in plan:
        assert [u.request for u in a.members] == list(
            map(str, range(first, a.stage + 1))
        )
        assert tables == tuple(cloud.ledger.table(u, a.stage) for u in a.members)
    offer(cloud, "late", 3)
    cloud.dispatch()
    assert cloud.engine.rpc.call_count == 1
    assert cloud.plan.queued == {"late"}
    final = plan[-1][0]
    reports = [
        dict(
            s_ns=10,
            e_ns=20,
            f_ns=30,
            frames=(bytes(16 * a.rows), bytes(16 * a.rows)) if a == final else None,
        )
        for a, _ in plan
    ]
    cloud.engine.rpc.side_effect = [
        [[], [(final.cycle, final.stage)]],
        [[(final.cycle, final.stage)]] * 2,
        [reports, [dict(r, frames=None) for r in reports]],
    ]
    cloud.retire(Mock())
    assert cloud.inflight
    sink = Mock()
    cloud.retire(sink)
    assert not cloud.inflight
    assert sink.send_multipart.call_count == len(final.members)
    assert cloud.engine.rpc.call_args.args[0] == "retire_cycle"
    cloud.engine.rpc.side_effect = None
    cloud.dispatch()
    _, second = cloud.engine.rpc.call_args.args
    assert len(second) == 1 and second[0][0].members[0].request == "late"


def test_mixed_prefill_keeps_original_members_until_b():
    cloud = service()
    offer(cloud, "prefix", 0, "prefill")
    offer(cloud, "deep", 3)
    cloud.engine.rpc.reset_mock()
    cloud.dispatch()
    offer(cloud, "late", 1)
    cloud.receive(Mock(), b"edge", Message("cancel", "deep"), [])
    for _ in range(3):
        cloud.inflight.clear()
        cloud.dispatch()
    actions = [call.args[1] for call in cloud.engine.rpc.call_args_list]
    assert [a.stage for a in actions] == [0, 1, 2, 3]
    assert [u.request for u in actions[-1].members] == ["prefix", "deep"]
    assert cloud.plan.queued == {"late"}
    assert "deep" in cloud.ledger.sessions


def test_excess_ready_heads_keep_fcfs_order_for_next_cycle():
    cloud = service()
    for i in range(3):
        offer(cloud, f"shallow-{i}", 0)
    offer(cloud, "deep", 3)
    planned = cloud.plan.freeze_cycle()
    a, b = planned[0][0], planned[-1][0]
    assert [u.request for u in a.members] == ["shallow-0", "shallow-1"]
    assert [u.request for u in b.members] == ["shallow-0", "shallow-1", "deep"]
    offer(cloud, "new", 0)
    second = cloud.plan.freeze_cycle()[0][0]
    assert [u.request for u in second.members] == ["shallow-2", "new"]
