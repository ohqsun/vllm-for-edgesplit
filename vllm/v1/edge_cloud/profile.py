# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline upper-envelope measurements for the fixed-chain admission checks."""

import json
import math
from pathlib import Path

import msgspec

from .graphs import select_graph
from .protocol import Action, Work
from .scheduler import MissingEstimate


def identity(engine, key):
    layout = engine.layout
    return json.loads(msgspec.json.encode({
        "format": 1, "checkpoint": key, "tp": engine.tp, "hardware": engine.rpc("hardware"),
        "backend": "TRITON_ATTN", "block_size": layout.block_size,
        "max_model_len": layout.max_model_len, "graphs": sorted(engine.graph_keys),
        **({"cycle_graph_rows": [min(t, s) for t, s in zip(layout.tokens, layout.sequences)]}
           if layout.frozen_cycle_graph else {}),
    }))


def context_bucket(unit, max_len):
    return min(max_len, 1 << (unit.end - 1).bit_length())


def signature(stage, members, max_len, keys):
    shape = sorted((u.phase, u.count, context_bucket(u, max_len)) for u in members)
    _, mode = select_graph(stage, members, keys)
    return json.dumps([stage, mode, shape], separators=(",", ":"))


class Costs:
    def __init__(self, rows, max_len, keys):
        if not rows or any(not math.isfinite(ms) or ms <= 0 for ms in rows.values()):
            raise ValueError("expected positive measured GPU durations")
        self.rows, self.max_len, self.keys = rows, max_len, keys

    @classmethod
    def load(cls, path, engine, key):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["identity"] != identity(engine, key):
            raise ValueError("profile does not match checkpoint, CUDA ranks, graph or KV configuration")
        return cls(data["cost_ms"], engine.layout.max_model_len, engine.graph_keys)

    def __call__(self, stage, members):
        key = signature(stage, members, self.max_len, self.keys)
        try:
            return self.rows[key]
        except KeyError:
            raise MissingEstimate(f"unmeasured action {key}") from None


def _levels(limit):
    return sorted({limit, *(1 << n for n in range(limit.bit_length()) if (1 << n) <= limit)})


def shapes(layout, path):
    if path:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if "kind" in row and row["kind"] != "plan":
                    continue
                record = row.get("action", row)
                members = record["members"]
                for n in range(1, len(members) + 1):
                    yield record["stage"], members[:n]
                for m in members:
                    for stage in range(m.get("entry", record["stage"]), layout.b + 1):
                        yield stage, [m]
        return
    for s, cap in enumerate(layout.tokens):
        for ctx in _levels(layout.max_model_len):
            for n in _levels(min(cap, layout.sequences[s])):
                yield s, [{"phase": "decode", "count": 1, "start": ctx - 1}] * n
            for q in _levels(min(cap, ctx)):
                yield s, [{"phase": "prefill", "count": q, "start": ctx - q}]


def calibrate(engine, key, args):
    if args.warmup < 1 or args.repeat < 1:
        raise ValueError("warmup and repeat must be positive")
    layout = engine.layout
    costs = {}
    run = 0
    for stage, descriptors in shapes(layout, args.shapes):
        if not 0 <= stage <= layout.b or not descriptors:
            raise ValueError("invalid profile shape")
        members = []
        tables = []
        next_page = 1
        for i, d in enumerate(descriptors):
            unit = Work(f"profile-{i}", 0, stage, d["start"], d["count"], d["phase"], True)
            if unit.end > layout.max_model_len:
                raise ValueError("calibration history exceeds context limit")
            end = context_bucket(unit, layout.max_model_len)
            unit = msgspec.structs.replace(unit, start=end - unit.count)
            pages = (end + layout.block_size - 1) // layout.block_size
            tables.append(tuple(range(next_page, next_page + pages)))
            next_page += pages
            members.append(unit)
        members = tuple(members)
        if (next_page > layout.blocks or len(members) > layout.sequences[stage]
                or sum(u.count for u in members) > layout.tokens[stage]):
            continue
        skey = signature(stage, members, layout.max_model_len, engine.graph_keys)
        if skey in costs:
            continue
        samples = []
        # Probe every feasible split between contiguous inherited rows and
        # independent ingress tensors. Charge the largest observed layout cost.
        for inherited in range((len(members) if stage else 0) + 1):
            for i in range(args.warmup + args.repeat):
                run += 1
                action = Action(run, stage, members, inherited)
                reports = engine.rpc("profile_action", action, tuple(tables))
                if i >= args.warmup:
                    samples.append((max(r["e_ns"] for r in reports)
                                    - min(r["s_ns"] for r in reports)) / 1e6)
        if layout.frozen_cycle_graph and all(u.phase == "decode" for u in members):
            # A decode prefix can also belong to a mixed (eager) cycle. Cover both.
            for i in range(args.warmup + args.repeat):
                run += 1
                reports = engine.rpc("profile_cycle_stage", run, stage, members, tuple(tables))
                if i >= args.warmup:
                    samples.append((max(r["e_ns"] for r in reports)
                                    - min(r["s_ns"] for r in reports)) / 1e6)
        costs[skey] = max(samples)
    if not costs:
        raise ValueError("no requested calibration shape fits the configured capacity")
    output = {"identity": identity(engine, key), "cost_ms": costs,
              "warmup": args.warmup, "repeat": args.repeat}
    with open(args.output, "x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
