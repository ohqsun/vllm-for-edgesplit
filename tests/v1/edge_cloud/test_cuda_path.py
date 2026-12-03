# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Target-machine integration. Set VLLM_EDGE_CLOUD_TEST_MODEL to Qwen3-0.6B."""

import multiprocessing as mp
import os
import time
import traceback
from contextlib import contextmanager

import pytest
import torch

from vllm.v1.edge_cloud.model import local_stages
from vllm.v1.edge_cloud.pages import PageLedger
from vllm.v1.edge_cloud.protocol import Layout, Work
from vllm.v1.edge_cloud.scheduler import FixedAB
from vllm.v1.edge_cloud.transport import split_frames

CHECKPOINT = os.getenv("VLLM_EDGE_CLOUD_TEST_MODEL")
pytestmark = pytest.mark.skipif(not CHECKPOINT, reason="target Qwen3 checkpoint required")


def run_role(conn, layout, entries, tp):
    from vllm.v1.edge_cloud.executor import SegmentExecutor
    engine = None
    try:
        engine = SegmentExecutor(CHECKPOINT, layout, entries, tp)
        conn.send((True, None))
        while (call := conn.recv()) is not None:
            method, args = call
            conn.send((True, engine.rpc(method, *args)))
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if engine is not None:
            engine.close()
        conn.close()


@contextmanager
def role(layout, entries, tp):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=run_role, args=(child, layout, entries, tp))
    process.start()
    child.close()

    def read():
        assert parent.poll(600), "target worker timed out"
        ok, data = parent.recv()
        assert ok, data
        return data

    def rpc(method, *args):
        parent.send((method, args))
        return read()

    try:
        read()
        yield rpc
    finally:
        if process.is_alive():
            try:
                parent.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()


@pytest.mark.parametrize("tp,buckets,frozen", [
    (1, (), False), (1, (1, 2, 4), False), (2, (1, 2, 4), False),
    (1, (), True), (2, (), True),
])
def test_all_cuts_logits_kv_and_replay(tp, buckets, frozen, monkeypatch):
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() < tp:
        pytest.skip(f"requires {tp} CUDA devices")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    reference = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, dtype=torch.bfloat16, attn_implementation="eager"
    ).cpu().eval()
    layout = Layout((2, 4, 6, 8), (4, 6, 8, 10), (2, 3, 4, 5),
                    blocks=32, max_model_len=64, graph_sizes=buckets,
                    frozen_cycle_graph=frozen)
    entries = tuple(range(4))
    edge_pages = PageLedger(layout, local_stages(layout, entries))
    cloud_pages = PageLedger(layout, tuple(range(4)))
    tokens = [[100 + i, 200 + i, 300 + i] for i in entries]
    planner = FixedAB(layout)
    for i in entries:
        assert edge_pages.open(str(i), i, 8, (*range(-1, i), 4))
        assert cloud_pages.open(str(i), i, 8, tuple(range(i, 4)))
    with role(layout, entries, 1) as edge, role(layout, None, tp) as cloud:
        if frozen:
            sample = Work("calibration", 0, 0, 0, 1, "decode", True)
            reports = cloud("profile_cycle_stage", -1, 0, (sample,), ((1,),))
            assert all(r["mode"] == "graph/cycle" and r["gpu_ms"] > 0 for r in reports)
        for step in range(4):
            units = {}
            for i in entries:
                start, count = (0, 2) if step == 0 else (step + 1, 1)
                unit = Work(str(i), step, i, start, count,
                            "prefill" if step < 2 else "decode", step > 0)
                edge_pages.begin(unit)
                cloud_pages.begin(unit)
                prefix = {s: edge_pages.table(unit, s) for s in range(-1, i)}
                frames = edge("edge_prefix", unit, tokens[i][start:unit.end], prefix)[0]
                cloud("put_input", unit, frames)
                units[unit.request] = unit
            # Each put schedules asynchronous H2D and TP distribution.
            deadline = time.monotonic() + 30
            while True:
                ready = cloud("input_ready", list(units))
                if all(set(rank) == set(units) for rank in ready):
                    break
                assert time.monotonic() < deadline
            for r, unit in units.items():
                planner.offer(unit, max(rank[r] for rank in ready))
            pending = []
            def retire():
                key = pending.pop(0)
                limit = time.monotonic() + 90
                while not all(key in rank for rank in cloud("poll", [key])):
                    assert time.monotonic() < limit
                return cloud("retire", key)
            planned = [a for a, _ in planner.freeze_cycle()] if frozen else None
            commands = []
            for s in range(4):
                a = planned[s] if frozen else planner.next_action()
                assert a.stage == s
                assert a.inherited == s
                tables = tuple(cloud_pages.table(u, s) for u in a.members)
                if frozen and step >= 2:
                    commands.append((a, tables))
                elif len(pending) == layout.inflight:
                    retire()
                if not (frozen and step >= 2):
                    cloud("launch", a, tables)
                pending.append((a.cycle, s))
            if commands:
                cloud("launch_cycle", tuple(commands))
            while pending:
                reports = retire()
            if frozen and step >= 2:
                assert all(r["mode"] == "graph/cycle" for r in reports)
            elif buckets and step >= 2:
                assert all(r["mode"] == "graph/4" for r in reports)
            else:
                assert all(r["mode"].startswith("eager") for r in reports)
            frames = reports[0]["frames"]
            counts = [u.count for u in a.members]
            row_bytes = reference.config.hidden_size * 2
            for u, pair in zip(a.members, split_frames(frames, counts, row_bytes), strict=True):
                i = u.entry
                result = edge("edge_tail", u, tuple(map(bytes, pair)), edge_pages.table(u, 4),
                              0.0, 0, True)[0]
                edge_pages.finish(u)
                cloud_pages.finish(u)
                if u.emit:
                    with torch.inference_mode():
                        logits = reference(torch.tensor([tokens[i]])).logits[:, -1].float()
                    token, actual = result
                    torch.testing.assert_close(torch.tensor(actual), logits, rtol=0.035, atol=0.25)
                    assert token == logits.argmax(-1).item()
                    tokens[i].append(token)
                else:
                    assert result is None
