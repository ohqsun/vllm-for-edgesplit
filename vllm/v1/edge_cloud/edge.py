# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Concurrent edge sessions with one serial device queue for prefix and tail."""

import asyncio
import functools
import time
from concurrent.futures import ThreadPoolExecutor

import msgspec
import zmq
import zmq.asyncio

from .model import local_stages
from .pages import PageLedger
from .protocol import Generate, Message, Work
from .transport import pack, unpack


def steps(req: Generate, entry: int, chunk: int):
    start = step = 0
    while start < len(req.prompt_ids):
        ids = req.prompt_ids[start:start + chunk]
        emit = start + len(ids) == len(req.prompt_ids)
        yield Work(req.request, step, entry, start, len(ids), "prefill", emit), ids
        start += len(ids)
        step += 1


class Edge:
    def __init__(self, engine, key, entries, endpoint, chunk=None, observe=None):
        self.engine, self.key, self.entries = engine, key, entries
        self.endpoint, self.chunk = endpoint, chunk
        if chunk is not None and chunk < 1:
            raise ValueError("prefill chunk must be positive")
        self.layout = engine.layout
        self.ledger = PageLedger(self.layout, local_stages(self.layout, entries))
        self.cond = asyncio.Condition()
        self.device_queue = ThreadPoolExecutor(max_workers=1)
        self.observe = observe or (lambda *a, **kw: None)
        eos = engine.config.model_config.hf_text_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        extra_eos = engine.config.model_config.try_get_generation_config().get("eos_token_id")
        if extra_eos is not None:
            self.eos.update(extra_eos if isinstance(extra_eos, list) else [extra_eos])

    async def rpc(self, method, *args):
        call = functools.partial(self.engine.rpc, method, *args)
        return (await asyncio.get_running_loop().run_in_executor(self.device_queue, call))[0]

    async def device_step(self, method, unit, *args):
        def run():
            start = time.monotonic_ns()
            value = self.engine.rpc(method, unit, *args)[0]
            return value, start, time.monotonic_ns()
        value, start, end = await asyncio.get_running_loop().run_in_executor(self.device_queue, run)
        self.observe(method, unit=unit, start_ns=start, end_ns=end)
        return value

    async def generate(self, ctx, frontend, peer, req):
        r = req.request
        entry = self.layout.cuts.index(req.cut)
        if entry not in self.entries:
            raise ValueError("cut is not hosted by this edge")
        if min(req.prompt_ids) < 0 or max(req.prompt_ids) >= self.engine.config.model_config.hf_text_config.vocab_size:
            raise ValueError("prompt ID outside the checkpoint vocabulary")
        length = len(req.prompt_ids) + req.max_tokens - 1
        path = (*range(-1, entry), self.layout.b + 1)
        async with self.cond:
            await self.cond.wait_for(lambda: self.ledger.open(r, entry, length, path))
        cloud = ctx.socket(zmq.DEALER)
        cloud.connect(self.endpoint)
        normal = False

        async def exchange(message, frames=()):
            await cloud.send_multipart(pack(message, frames))
            result, tensors = unpack(await cloud.recv_multipart())
            if result.request != r or result.kind == "error":
                raise ValueError(result.detail or "cloud response ID mismatch")
            return result, tensors

        async def run_step(unit, ids):
            self.ledger.begin(unit)
            self.observe("prefix_queue", unit=unit, ns=time.monotonic_ns())
            tables = {s: self.ledger.table(unit, s) for s in path}
            frames = await self.device_step("edge_prefix", unit, ids, tables)
            self.observe("upload", unit=unit, ns=time.monotonic_ns())
            result, pair = await exchange(Message("work", r, work=unit), frames)
            if result.kind != "result" or result.work != unit:
                raise ValueError("out-of-order cloud result")
            self.observe("tail_queue", unit=unit, ns=time.monotonic_ns())
            token = await self.device_step("edge_tail", unit, pair, tables[path[-1]],
                                           req.temperature, req.seed)
            self.ledger.finish(unit)
            self.observe("edge_done", unit=unit, ns=time.monotonic_ns(), token=token)
            return token

        try:
            accepted, _ = await exchange(Message("open", r, model_key=self.key,
                                                 entry=entry, length=length))
            if accepted.kind != "accepted":
                raise ValueError("missing cloud session admission")
            cap = min(self.chunk or self.layout.tokens[entry], self.layout.tokens[entry])
            for unit, ids in steps(req, entry, cap):
                token = await run_step(unit, ids)
            for index in range(req.max_tokens):
                await frontend.send_multipart([peer, *pack(Message("token", r, token=token))])
                if index + 1 == req.max_tokens or (not req.ignore_eos and token in self.eos):
                    break
                unit = Work(r, unit.step + 1, entry, unit.end, 1, "decode", True)
                token = await run_step(unit, (token,))
            await frontend.send_multipart([peer, *pack(Message("done", r))])
            normal = True
        finally:
            await cloud.send_multipart(pack(Message("close" if normal else "cancel", r)))
            cloud.close(linger=1000)
            # The serial device queue retires earlier work before pages are reusable.
            await self.rpc("drop_input", r)
            async with self.cond:
                self.ledger.release(r)
                self.cond.notify_all()

    async def serve(self, endpoint):
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(endpoint)
        tasks = {}

        async def handle(peer, req):
            try:
                await self.generate(ctx, sock, peer, req)
            except Exception as exc:
                await sock.send_multipart([peer, *pack(Message("error", req.request, detail=str(exc)))])
            finally:
                tasks.pop(req.request, None)

        try:
            while True:
                peer, *frames = await sock.recv_multipart()
                msg = None
                try:
                    msg, _ = unpack(frames)
                    if msg.kind == "cancel" and msg.request in tasks:
                        owner, task = tasks[msg.request]
                        if owner == peer:
                            task.cancel()
                        continue
                    if msg.kind != "generate" or not msg.generate or msg.generate.request != msg.request:
                        raise ValueError("expected a matching generation request")
                    if msg.request in tasks:
                        raise ValueError("duplicate request ID")
                    tasks[msg.request] = (peer, asyncio.create_task(handle(peer, msg.generate)))
                except (ValueError, msgspec.DecodeError) as exc:
                    await sock.send_multipart([peer, *pack(Message("error", msg.request if msg else "invalid",
                                                                  detail=str(exc)))])
        finally:
            pending = [task for _, task in tasks.values()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self.device_queue.shutdown()
            sock.close(linger=0)
            ctx.term()
