# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.edge_cloud.metrics import cloud_accounting
from vllm.v1.edge_cloud.profile import Costs, signature
from vllm.v1.edge_cloud.protocol import Work
from vllm.v1.edge_cloud.scheduler import MissingEstimate


def test_measured_profile_rejects_missing_shapes():
    unit = Work("r", 1, 2, 9, 1, "decode", True)
    key = signature(2, (unit,), 128, set())
    c = Costs({key: 1.2}, 128, set())
    assert c(2, (unit,)) == 1.2
    with pytest.raises(MissingEstimate):
        c(3, (unit,))


def test_four_stage_accounting():
    a = {"request": "4a", "step": 0, "entry": 3}
    rows = [{"kind": "ready", "unit": a, "ready_ns": 200000, "enq_ns": 200000}]
    def ns(ms):
        return round(ms * 1e6)
    for i, (s, e) in enumerate([(2.5, 4.5), (5, 7.5), (8, 10.5), (11, 14)]):
        action = {"cycle": 0, "stage": i, "inherited": 0,
                  "members": [a] if i == 3 else []}
        rows.extend([{"kind": "plan", "action": action, "pick_ns": ns(10)},
                     {"kind": "completed", "action": action, "s_ns": ns(s),
                      "gpu_ms": e-s}])
    stats = cloud_accounting(rows)
    assert stats["cloud_gpu_ms"] == 10
    assert rows[-1]["s_ns"] / 1e6 + rows[-1]["gpu_ms"] - 2 == 12
    assert stats["by_entry"][3]["queue_ms"] == [9.8]
