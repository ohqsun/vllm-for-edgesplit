# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.edge_cloud.protocol import Layout, Work
from vllm.v1.edge_cloud.scheduler import FixedAB


def test_four_independent_freezes():
    scheduler = FixedAB(Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7), 2))
    arrivals = [(8,"1a"), (30,"1b"), (13,"2a"), (36,"2b"), (46,"2c"),
                (11,"3a"), (56,"3b"), (60,"3c"), (2,"4a"), (12,"4b"), (80,"4c")]
    previous = 0
    for freeze, inherited, added in [
        (20, 0, ["1a"]), (40, 1, ["2a","2b"]), (70, 3, ["3a","3b"]),
        (100, 5, ["4a","4b"]),
    ]:
        for t, name in arrivals:
            if previous < t <= freeze:
                scheduler.offer(Work(name, 0, int(name[0])-1, 0, 1, "decode", True), t)
        action = scheduler.next_action()
        assert action.inherited == inherited
        assert [u.request for u in action.members[inherited:]] == added
        previous = freeze
    assert scheduler.queued == {"1b", "2c", "3c", "4c"}


def test_deep_reservation_forces_b_only():
    p = FixedAB(Layout((2, 4), (2, 3), (2, 3), 3))
    for name, entry in [("deep", 1), ("shallow", 0)]:
        p.offer(Work(name, 0, entry, 0, 1, "decode", True), 0)
    assert [p.next_action().stage for _ in range(3)] == [1, 0, 1]


def test_can_start_at_later_entries_and_reject_a_head_by_cost():
    cfg = Layout((2, 4, 6, 8), (1, 2, 3, 4), (1, 2, 3, 4), gamma_a_ms=2)
    for entry in (1, 2):
        p = FixedAB(cfg, lambda s, batch: 1.0)
        for label, idx in [("blocked", 0), ("chosen", entry)]:
            p.offer(Work(label, 0, idx, 0, 1, "decode", True), 1)
        assert p.next_action().stage == entry
        assert "blocked" in p.queued
