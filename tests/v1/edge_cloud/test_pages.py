# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.edge_cloud.pages import BatchRows, PageLedger
from vllm.v1.edge_cloud.protocol import Layout, Work


def test_growth_and_release_are_per_session_and_segment():
    cfg = Layout((1, 3), (4, 8), (4, 8), blocks=4, block_size=2)
    pool = PageLedger(cfg, (0, 1))
    assert pool.open("a", 0, 5, (0, 1))
    assert not pool.open("b", 1, 2, (1,))
    a = Work("a", 0, 0, 0, 3, "prefill", True)
    pool.begin(a)
    first = pool.table(a, 1)
    assert first == (1, 2)
    with pytest.raises(ValueError):
        pool.begin(a)
    pool.finish(a)
    b = Work("a", 1, 0, 3, 1, "decode", True)
    pool.begin(b)
    assert pool.table(b, 1) == first
    rows = BatchRows.pack((b,), (first,), 2, 3)
    assert (rows.positions, rows.slots, rows.tables) == ([3], [5], [[1, 2, 0]])
    pool.finish(b)
    pool.release("a")
    assert pool.open("b", 1, 6, (1,))
    assert pool.claimed[0] == 0
