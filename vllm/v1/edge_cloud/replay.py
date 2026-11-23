# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Replay one arrival trace over real transports and account for completed work."""

import asyncio
import hashlib
import json
import math
import time
import uuid
from collections import defaultdict
from pathlib import Path

import aiohttp
import msgspec
import zmq
import zmq.asyncio

from .metrics import cloud_accounting
from .protocol import Generate, Message
from .transport import pack, unpack


class Arrival(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    request: str
    at_ms: float
    edge: str
    cut: int
    prompt_ids: tuple[int, ...]
    max_tokens: int
    temperature: float = 0
    seed: int = 0
    ignore_eos: bool = True
    ttft_ms: float | None = None
    itl_ms: float | None = None

    def __post_init__(self):
        if not 0 <= self.at_ms < math.inf:
            raise ValueError("arrival must be finite and non-negative")


async def edge_tokens(ctx, addr, req):
    sock = ctx.socket(zmq.DEALER)
    sock.connect(addr)
    done = False
    try:
        await sock.send_multipart(pack(Message("generate", req.request, generate=req)))
        while True:
            msg, _ = unpack(await sock.recv_multipart())
            if msg.request != req.request:
                raise ValueError("mismatched response ID")
            if msg.kind == "done":
                done = True
                return
            if msg.kind != "token" or msg.token is None:
                raise ValueError(msg.detail or "invalid token response")
            yield msg.token, time.monotonic_ns()
    finally:
        if not done:
            await sock.send_multipart(pack(Message("cancel", req.request)))
        sock.close(linger=1000)


async def native_tokens(client, url, model, req):
    body = {"model": model, "prompt": list(req.prompt_ids), "max_tokens": req.max_tokens,
            "request_id": req.request, "temperature": req.temperature, "seed": req.seed,
            "ignore_eos": req.ignore_eos, "stream": True, "return_token_ids": True,
            "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "add_special_tokens": False}
    async with client.post(url.rstrip("/") + "/completions", json=body) as response:
        response.raise_for_status()
        async for raw in response.content:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                return
            row = json.loads(payload)
            if "error" in row:
                raise ValueError(row["error"])
            stamp = time.monotonic_ns()
            for choice in row["choices"]:
                for token in choice.get("token_ids") or ():
                    yield token, stamp
    raise ValueError("native stream closed before [DONE]")


def distribution(values):
    if not values:
        return {"count": 0}
    values = sorted(values)
    return {"count": len(values), **{f"p{p}": values[math.ceil(len(values) * p / 100) - 1]
                                     for p in (50, 95, 99)}, "max": values[-1]}


def latency(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["cut"])].append(row)
    result = {}
    for cut, group in groups.items():
        first, gaps, e2e = [], [], []
        f_checks, d_checks, f_bad, d_bad = 0, 0, 0, 0
        for r in group:
            times = r["received_ns"]
            f = (times[0] - r["submitted_ns"]) / 1e6
            d = [(b-a) / 1e6 for a, b in zip(times, times[1:])]
            first.append(f)
            gaps.extend(d)
            e2e.append((times[-1] - r["submitted_ns"]) / 1e6)
            if r["ttft_ms"] is not None:
                f_checks += 1
                f_bad += f > r["ttft_ms"]
            if r["itl_ms"] is not None:
                d_checks += len(d)
                d_bad += sum(x > r["itl_ms"] for x in d)
        result[cut] = {"ttft_ms": distribution(first), "itl_ms": distribution(gaps),
                       "e2e_ms": distribution(e2e), "ttft_assessed": f_checks,
                       "itl_assessed": d_checks, "ttft_violations": f_bad,
                       "itl_violations": d_bad}
    return result


def native_accounting(records, expected):
    ids = set(expected)
    batches = defaultdict(dict)
    config = {}
    observed = set()
    for row in records:
        if row["kind"] == "native_config":
            if row["rank"] in config:
                raise ValueError("duplicate rank log")
            config[row["rank"]] = row
            continue
        if row["kind"] != "native_batch":
            continue
        # vLLM adds the completion prefix, prompt index and optionally an engine suffix.
        names = {s.removeprefix("cmpl-").split("-", 1)[0] for s in row["members"]}
        if not names.intersection(ids):
            continue
        if not names.issubset(ids):
            raise ValueError("a native batch also served requests outside the trace")
        observed.update(names)
        part = batches[row["batch"]]
        if row["rank"] in part:
            raise ValueError("duplicate native batch record")
        part[row["rank"]] = row
    if observed != ids or not config:
        raise ValueError("incomplete native event logs for this trace")
    ranks = set(range(next(iter(config.values()))["tp"]))
    if set(config) != ranks:
        raise ValueError("missing a native TP rank log")
    total = 0.0
    positions = defaultdict(int)
    for part in batches.values():
        if set(part) != ranks or len({tuple(r["members"]) for r in part.values()}) != 1:
            raise ValueError("native TP ranks disagree on a batch")
        for name, count in part[0]["scheduled_tokens"].items():
            positions[name.removeprefix("cmpl-").split("-", 1)[0]] += count
        for region in ("forward", "sample"):
            total += (max(r[region+"_end"] for r in part.values())
                      - min(r[region+"_start"] for r in part.values())) / 1e6
    if any(positions[request] < count for request, count in expected.items()):
        raise ValueError("native events end before all prompt and decode positions were served")
    return {"cloud_gpu_ms": total, "actions": len(batches), "processed_positions": dict(positions),
            "configuration": list(config.values())}


def device_accounting(paths, result):
    ids = {r["wire_id"] for r in result["requests"]}
    records = []
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream)
    if result["backend"] == "native":
        return native_accounting(records, {r["wire_id"]: r["prompt_tokens"] + len(r["tokens"]) - 1
                                          for r in result["requests"]})
    config = [r for r in records if r["kind"] == "configuration" and r["role"] == "cloud"]
    if len(config) != 1:
        raise ValueError("expected one cloud executor event log")
    cuts = config[0]["layout"]["cuts"]
    b = len(cuts) - 1
    selected, ready = [], {}
    plans, completions = {}, {}
    visited = defaultdict(set)
    for row in records:
        if row["kind"] == "ready" and row["unit"]["request"] in ids:
            unit = row["unit"]
            key = (unit["request"], unit["step"])
            if key in ready:
                raise ValueError("duplicate ready event")
            ready[key] = unit
            selected.append(row)
        if row["kind"] not in ("plan", "completed"):
            continue
        a = row["action"]
        names = {u["request"] for u in a["members"]}
        if not names.intersection(ids):
            continue
        if not names.issubset(ids):
            raise ValueError("a cloud action also served requests outside the trace")
        selected.append(row)
        key = (a["cycle"], a["stage"])
        bucket = plans if row["kind"] == "plan" else completions
        if key in bucket:
            raise ValueError("duplicate action record")
        bucket[key] = a
        if row["kind"] == "completed":
            if len(row["ranks"]) != config[0]["tp"]:
                raise ValueError("incomplete fixed-TP action")
            for u in a["members"]:
                rid = (u["request"], u["step"])
                if u != ready.get(rid) or a["stage"] in visited[rid]:
                    raise ValueError("inconsistent work unit or repeated layer segment")
                visited[rid].add(a["stage"])
    if plans != completions:
        raise ValueError("cloud action plans and completions differ")
    units_by_request = defaultdict(list)
    for rid, u in ready.items():
        if visited[rid] != set(range(u["entry"], b + 1)):
            raise ValueError("missing layer segments for a completed work unit")
        units_by_request[u["request"]].append(u)
    for row in result["requests"]:
        position = emitted = 0
        units = sorted(units_by_request[row["wire_id"]], key=lambda u: u["step"])
        for step, u in enumerate(units):
            if u["step"] != step or u["start"] != position or cuts[u["entry"]] != row["cut"]:
                raise ValueError("work units do not cover the requested cut and positions")
            position += u["count"]
            emitted += int(u["emit"])
        if emitted != len(row["tokens"]) or position != row["prompt_tokens"] + emitted - 1:
            raise ValueError("cloud events do not cover the complete output workload")
    return {**cloud_accounting(selected), "configuration": config[0]}


async def run_trace(args):
    raw = Path(args.trace).read_bytes()
    arrivals = [msgspec.json.decode(line, type=Arrival) for line in raw.splitlines() if line.strip()]
    if not arrivals or len({a.request for a in arrivals}) != len(arrivals):
        raise ValueError("provide a nonempty trace with distinct request IDs")
    digest = hashlib.sha256(raw).hexdigest()
    run_id = uuid.uuid4()
    edges = dict(spec.split("=", 1) for spec in args.edge)
    if args.backend == "fixed-ab" and any(a.edge not in edges for a in arrivals):
        raise ValueError("provide --edge NAME=tcp://host:port for every trace edge")
    ctx = zmq.asyncio.Context()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                         connector=aiohttp.TCPConnector(limit=0)) as client:
            epoch = time.monotonic_ns()
            async def one(a):
                wire_id = uuid.uuid5(run_id, a.request).hex
                req = Generate(wire_id, a.prompt_ids, a.cut, a.max_tokens, a.temperature,
                               a.seed, a.ignore_eos)
                due = epoch + round(a.at_ms * 1e6)
                await asyncio.sleep(max(0, due - time.monotonic_ns()) / 1e9)
                stream = (edge_tokens(ctx, edges[a.edge], req) if args.backend == "fixed-ab"
                          else native_tokens(client, args.native_url, args.model, req))
                tokens, received = [], []
                submitted = time.monotonic_ns()
                async for token, stamp in stream:
                    tokens.append(token)
                    received.append(stamp)
                if not tokens or (a.ignore_eos and len(tokens) != a.max_tokens):
                    raise ValueError(f"incomplete token workload for {a.request}")
                return {"request": a.request, "wire_id": wire_id, "cut": a.cut, "edge": a.edge,
                        "scheduled_ns": due, "submitted_ns": submitted, "received_ns": received,
                        "prompt_tokens": len(a.prompt_ids),
                        "tokens": tokens, "ttft_ms": a.ttft_ms, "itl_ms": a.itl_ms}
            jobs = [asyncio.create_task(one(a)) for a in arrivals]
            try:
                rows = await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    if not job.done():
                        job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
    finally:
        ctx.destroy(linger=0)
    return {"backend": args.backend, "trace_sha256": digest, "requests": rows,
            "by_cut": latency(rows), "device": None}


def compare(a, b):
    if a["trace_sha256"] != b["trace_sha256"] or a["backend"] == b["backend"]:
        raise ValueError("comparison needs both backends and the same trace")
    split, native = (a, b) if a["backend"] == "fixed-ab" else (b, a)
    def lengths(run):
        return {r["request"]: len(r["tokens"]) for r in run["requests"]}
    if lengths(split) != lengths(native) or not split["device"] or not native["device"]:
        raise ValueError("comparison needs equal completed workloads and both device logs")
    cloud_cfg = split["device"]["configuration"]
    ranks = sorted(native["device"]["configuration"], key=lambda r: r["rank"])
    if any(r["prefix_caching"] or any(r[k] != cloud_cfg[k] for k in
               ("model", "revision", "dtype", "tp", "max_model_len", "memory_fraction"))
           for r in ranks):
        raise ValueError("align checkpoint, precision, TP, context and prefix cache settings")
    if [r["gpu"] for r in ranks] != [hw[0] for hw in cloud_cfg["hardware"]]:
        raise ValueError("the compared cloud GPU models differ")
    groups = split["by_cut"].values()
    passed = all(g["ttft_violations"] == g["itl_violations"] == 0 for g in groups)
    covered = all(g["ttft_assessed"] == g["ttft_ms"]["count"] and
                  g["itl_assessed"] == g["itl_ms"]["count"] for g in groups)
    return {"gpu_time_reduction": 1 - split["device"]["cloud_gpu_ms"] / native["device"]["cloud_gpu_ms"],
            "all_split_slos_met": passed if covered else None}


async def replay(args):
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    result = (json.loads(Path(args.from_result).read_text(encoding="utf-8"))
              if args.from_result else await run_trace(args))
    try:
        if args.device_events:
            result["device"] = device_accounting(args.device_events, result)
        if args.compare:
            other = json.loads(Path(args.compare).read_text(encoding="utf-8"))
            result["comparison"] = compare(result, other)
    finally:
        # Keep completed client observations even when remote device logs have
        # not finished transferring. They can be joined again with --from-result.
        with open(args.output, "x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
