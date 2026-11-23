# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import pytest

from vllm.v1.edge_cloud.protocol import Layout, Message, Work


def test_half_open_layer_ranges():
    layout = Layout((4, 8, 16, 24), (2, 4, 6, 7), (2, 4, 6, 7))
    assert [layout.layers(i, 32) for i in range(-1, 5)] == [
        (0, 4), (4, 8), (8, 16), (16, 24), (24, 31), (31, 32)
    ]
    with pytest.raises(ValueError):
        layout.layers(0, 25)


def test_work_round_trip():
    work = Work("r", 2, 1, 9, 1, "decode", True)
    msg = Message("work", "r", work=work)
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(msg), type=Message) == msg
    with pytest.raises(ValueError):
        Work("r", 2, 1, 9, 2, "decode", True)
