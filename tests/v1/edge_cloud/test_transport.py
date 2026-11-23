# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.edge_cloud.protocol import Message, Work
from vllm.v1.edge_cloud.transport import check_frames, pack, split_frames, unpack


def test_variable_length_prefill_rows_return_to_their_owner():
    unit = Work("r", 0, 0, 0, 3, "prefill", False)
    message = Message("result", "r", work=unit)
    payload = (b"abcdef", b"ABCDEF")
    header, frames = unpack(pack(message, payload))
    assert header == message
    check_frames(frames, 3, 1, 2)
    assert list(split_frames(frames, [2, 1], 2)) == [(b"abcd", b"ABCD"), (b"ef", b"EF")]
    with pytest.raises(ValueError):
        unpack(pack(message, payload[:1]))
