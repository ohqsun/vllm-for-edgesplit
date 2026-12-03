# SPDX-License-Identifier: Apache-2.0
"""Matched, cloud-only decode cycles. Run each mode in a fresh process."""

import argparse
import json
import time
from pathlib import Path

import torch
from vllm.v1.edge_cloud.cloud import Cloud
from vllm.v1.edge_cloud.executor import SegmentExecutor
from vllm.v1.edge_cloud.protocol import Layout, Message, Work


class Sink:
    def send_multipart(self, frames):
        pass


def measure(model, frozen):
    layout = Layout(
        (2, 4, 6, 8),
        (4, 6, 8, 10),
        (2, 3, 4, 5),
        blocks=32,
        max_model_len=64,
        frozen_cycle_graph=frozen,
        graph_sizes=() if frozen else (1, 2, 3, 4, 5),
    )
    engine = SegmentExecutor(model, layout, entries=None)
    events = []
    cloud = Cloud(
        engine, "local", observe=lambda kind, **row: events.append((kind, row))
    )
    sink = Sink()
    data = []
    try:
        for i in range(4):
            cloud.open(
                b"edge", Message("open", str(i), model_key="local", entry=i, length=40)
            )
        cloud.admit(sink)
        width = engine.config.model_config.hf_text_config.hidden_size
        generator = torch.Generator().manual_seed(123)
        for step in range(40):
            events.clear()
            for i in range(4):
                u = Work(str(i), step, i, step, 1, "decode", True)
                frames = [
                    torch.randn(width, dtype=torch.bfloat16, generator=generator)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                    for _ in range(2)
                ]
                cloud.receive(sink, b"edge", Message("work", str(i), work=u), frames)
            deadline = time.monotonic() + 30
            while cloud.uploads:
                cloud.ready()
                if time.monotonic() > deadline:
                    raise TimeoutError("upload")
            begin = time.monotonic_ns()
            while any(s.active is not None for s in cloud.ledger.sessions.values()):
                cloud.dispatch()
                cloud.retire(sink)
                if time.monotonic() > deadline:
                    raise TimeoutError("dispatch")
            wall = (time.monotonic_ns() - begin) / 1e6
            stages = [r for k, r in events if k == "completed"]
            plans = [r for k, r in events if k == "plan"]
            assert [len(r["action"].members) for r in stages] == [1, 2, 3, 4]
            assert all(
                r["ranks"][0]["mode"] == ("graph/cycle" if frozen else f"graph/{i + 1}")
                for i, r in enumerate(stages)
            )
            data.append(
                dict(
                    step=step,
                    wall_ms=wall,
                    assignments=len({r["freeze_ns"] for r in plans}),
                    submissions=len({r["v_ns"] for r in plans}),
                    span_ms=(stages[-1]["e_ns"] - stages[0]["s_ns"]) / 1e6,
                    segment_ms=[r["gpu_ms"] for r in stages],
                    gaps_ms=[
                        (b["s_ns"] - a["e_ns"]) / 1e6
                        for a, b in zip(stages, stages[1:])
                    ],
                    graph_staging_ms=[
                        r["ranks"][0]["graph_staging_ms"] for r in stages
                    ],
                )
            )
    finally:
        engine.close()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("mode", choices=["staged", "frozen"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = measure(args.model, args.mode == "frozen")
    args.output.write_text(
        json.dumps({"mode": args.mode, "warmup": 8, "cycles": records}, indent=2)
    )
