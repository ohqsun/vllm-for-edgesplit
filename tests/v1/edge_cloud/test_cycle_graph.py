# SPDX-License-Identifier: Apache-2.0
"""Exercise static inputs and repeated device replays, including in-place residuals."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.edge_cloud import cycle_graph
from vllm.v1.edge_cloud.pages import BatchRows
from vllm.v1.edge_cloud.protocol import Layout, Work
from vllm.v1.edge_cloud.scheduler import FixedAB


class Segment:
    def __init__(self, stage):
        self.stage = stage

    def prepare(self, rows, max_context, fixed_fields):
        positions, lengths, slots, tables = fixed_fields
        return SimpleNamespace(
            positions=positions,
            lengths=lengths,
            slots=slots,
            tables=tables,
        )

    def forward(self, model, batch, hidden, residual):
        residual.add_(hidden)
        return residual + self.stage + batch.positions[:, None], residual


@contextmanager
def single_device_capture(device):
    yield SimpleNamespace(stream=torch.cuda.Stream(device=device))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("first", range(4))
def test_reuse_with_padding_and_inplace_residual(first, monkeypatch):
    monkeypatch.setattr(cycle_graph, "graph_capture", single_device_capture)
    layout = Layout((2, 4, 6, 8), (3, 5, 7, 9), (3, 5, 7, 9), max_model_len=32)
    worker = SimpleNamespace(
        layout=layout,
        device=torch.device("cuda"),
        dtype=torch.float32,
        width=8,
        attn=[Segment(s) for s in range(4)],
        model=None,
        compute=torch.cuda.current_stream(),
        inputs={},
        _rows=lambda members, tables: BatchRows.pack(members, tables, 16, 2),
    )
    cap = cycle_graph.CycleGraph.capture(worker, first)
    for round_id, counts in enumerate(((1, 1, 1, 1), (2, 0, 0, 2), (1, 0, 1, 1))):
        planner = FixedAB(layout)
        expected = {}
        for entry in range(first, 4):
            for k in range(max(int(entry == first), counts[entry])):
                name = f"{entry}/{k}"
                pos = round_id + entry
                unit = Work(name, round_id, entry, pos, 1, "decode", True)
                planner.offer(unit, k)
                h, r = 10 + 3 * entry + k, 50 + round_id
                tensors = tuple(
                    torch.full((1, 8), n, device="cuda", dtype=torch.float32)
                    for n in (h, r)
                )
                worker.inputs[name] = (tensors, worker.compute.record_event())
                for stage in range(entry, 4):
                    r += h
                    h = r + stage + pos
                expected[name] = (h, r)
        plan = tuple(
            (a, tuple((i + 1,) for i in range(len(a.members))))
            for a, _ in planner.freeze_cycle()
        )
        refs = cap.stage_inputs(worker, plan)
        cap.graph.replay()
        for i, unit in enumerate(plan[-1][0].members):
            for output, value in zip(cap.output, expected[unit.request], strict=True):
                assert output[i].tolist() == [value] * 8
        assert all(start.elapsed_time(end) >= 0 for start, end in cap.stamps)
        assert len(refs) == len(expected)
