# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.edge_cloud.pages import BatchRows
from vllm.v1.edge_cloud.protocol import Work


def test_inherited_chunk_rows_and_decode_slot_alignment():
    a = Work("a", 0, 0, 0, 3, "prefill", False)
    b = Work("b", 2, 1, 5, 1, "decode", True)
    rows = BatchRows.pack((a, b), ((3,), (5, 6)), 4, 2)
    assert rows.offsets == [0, 3, 4]
    assert rows.slots == [12, 13, 14, 25]
    assert rows.positions == [0, 1, 2, 5]
