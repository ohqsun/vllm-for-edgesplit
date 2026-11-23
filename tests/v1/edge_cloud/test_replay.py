# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.v1.edge_cloud.replay import device_accounting, latency, native_accounting


def test_tp_counts_each_forward_and_sample_once():
    events = []
    for rank in (0, 1):
        events.append({"kind": "native_config", "rank": rank, "tp": 2})
        events.append({
            "kind": "native_batch", "rank": rank, "batch": 1, "members": ["cmpl-abcd-0"],
            "scheduled_tokens": {"cmpl-abcd-0": 4},
            "forward_start": rank * 100000, "forward_end": 2000000 + rank * 100000,
            "sample_start": 3000000, "sample_end": 4000000,
        })
    stats = native_accounting(events, {"abcd": 4})
    assert stats["cloud_gpu_ms"] == pytest.approx(3.1)
    with pytest.raises(ValueError):
        native_accounting(events[:-1], {"abcd": 4})
    with pytest.raises(ValueError):
        native_accounting(events, {"abcd": 5})


def test_latency_uses_client_receipts_and_keeps_single_token_requests():
    items = [
        {"cut": 4, "submitted_ns": 0, "received_ns": [1000000], "ttft_ms": 2, "itl_ms": 1},
        {"cut": 4, "submitted_ns": 0, "received_ns": [4000000, 7000000], "ttft_ms": 2, "itl_ms": 1},
    ]
    by_cut = latency(items)["4"]
    assert by_cut["ttft_assessed"] == 2 and by_cut["ttft_violations"] == 1
    assert by_cut["itl_assessed"] == 1 and by_cut["itl_violations"] == 1


def test_split_accounting_requires_the_whole_layer_path(tmp_path):
    unit = dict(request="ab", step=0, entry=0, start=0, count=2, phase="prefill", emit=True)
    events = [
        dict(kind="configuration", role="cloud", layout={"cuts": [1, 3]}, tp=1),
        dict(kind="ready", unit=unit, ready_ns=1, enq_ns=2),
    ]
    for stage in (0, 1):
        action = dict(cycle=0, stage=stage, members=[unit], inherited=stage)
        events.extend([
            dict(kind="plan", action=action, pick_ns=3 + 10 * stage),
            dict(kind="completed", action=action, s_ns=4 + 10 * stage,
                 f_ns=10 + 10 * stage, gpu_ms=0.000006,
                 ranks=[{"layout_ms": 0, "graph_staging_ms": 0}]),
        ])
    result = {"backend": "fixed-ab", "requests": [
        {"wire_id": "ab", "cut": 1, "prompt_tokens": 2, "tokens": [42]}]}
    path = tmp_path / "cloud.jsonl"
    path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    assert device_accounting([path], result)["actions"] == 2
    del events[2:4]
    path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    with pytest.raises(ValueError, match="missing layer segments"):
        device_accounting([path], result)
