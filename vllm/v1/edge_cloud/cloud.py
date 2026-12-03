# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single owner of ingress queues, session reservations and the TP command order."""

import time
from collections import deque
from dataclasses import dataclass

import msgspec
import zmq

from .pages import PageLedger
from .protocol import Action, Message
from .scheduler import FixedAB
from .transport import check_frames, pack, split_frames, unpack


@dataclass
class Admission:
    peer: bytes
    message: Message
    ingress_bytes: int


class Cloud:
    def __init__(self, engine, model_key, estimate=None, observe=None):
        self.engine, self.key, self.layout = engine, model_key, engine.layout
        self.ledger = PageLedger(self.layout, tuple(range(self.layout.b + 1)))
        self.plan = FixedAB(self.layout, estimate, self.reserved)
        self.observe = observe or (lambda *a, **kw: None)
        self.row_bytes = engine.config.model_config.hf_text_config.hidden_size * (
            engine.config.model_config.dtype.itemsize)
        self.memory = min(engine.rpc("capacity"))
        self.sessions: dict[str, Admission] = {}
        self.waiting: dict[str, Admission] = {}
        self.uploads = {}
        self.inflight: dict[tuple[int, int], Action] = {}
        self.cancelled: set[str] = set()
        self.frozen = deque()
        self.cycle_completion = None
        self.history_ready = {}

    def reserved(self, unit, stage):
        session = self.ledger.sessions[unit.request]
        return session.active == unit and stage in session.tables

    def open(self, peer, msg):
        if msg.model_key != self.key:
            raise ValueError("edge/cloud checkpoint, dtype or partition mismatch")
        if msg.request in self.sessions or msg.request in self.waiting:
            raise ValueError("session ID is already in use")
        if not 0 <= msg.entry <= self.layout.b:
            raise ValueError("unknown cut")
        if not 0 < msg.length <= min(self.layout.max_model_len,
                                     (self.layout.blocks - 1) * self.layout.block_size):
            raise ValueError("session length cannot fit configured KV capacity")
        ingress = min(msg.length, self.layout.tokens[msg.entry]) * 2 * self.row_bytes
        if ingress > self.memory:
            raise ValueError("session activation exceeds per-rank memory budget")
        self.waiting[msg.request] = Admission(peer, msg, ingress)

    def admit(self, sock):
        used = sum(s.ingress_bytes for s in self.sessions.values())
        for request, admission in list(self.waiting.items()):
            msg = admission.message
            path = tuple(range(msg.entry, self.layout.b + 1))
            if used + admission.ingress_bytes > self.memory:
                continue
            if self.ledger.open(request, msg.entry, msg.length, path):
                self.sessions[request] = self.waiting.pop(request)
                self.history_ready[request] = time.monotonic_ns()
                used += admission.ingress_bytes
                sock.send_multipart([admission.peer, *pack(Message("accepted", request))])

    def release(self, request):
        self.engine.rpc("drop_input", request)
        self.ledger.release(request)
        self.sessions.pop(request, None)
        self.history_ready.pop(request, None)
        self.cancelled.discard(request)

    def receive(self, sock, peer, msg, frames):
        r = msg.request
        if msg.kind == "open":
            self.open(peer, msg)
            return
        if r in self.waiting and self.waiting[r].peer == peer and msg.kind == "cancel":
            del self.waiting[r]
            return
        if r not in self.sessions or self.sessions[r].peer != peer:
            raise ValueError("unknown session or wrong edge")
        if msg.kind in ("close", "cancel"):
            self.cancelled.add(r)
            waiting = self.plan.discard_waiting(r)
            uploading = self.uploads.pop(r, None)
            if waiting or uploading or self.ledger.sessions[r].active is None:
                self.release(r)
            return
        unit = msg.work
        if msg.kind != "work" or unit is None or unit.request != r:
            raise ValueError("expected work for the open session")
        if unit.entry != self.ledger.sessions[r].entry or unit.count > self.layout.tokens[unit.entry]:
            raise ValueError("work exceeds entry budget")
        check_frames(frames, unit.count, self.row_bytes, 1)
        self.plan.check_singleton(unit)
        self.ledger.begin(unit)
        self.observe("ingress", unit=unit, received_ns=time.monotonic_ns())
        self.engine.rpc("put_input", unit, frames)
        self.uploads[r] = unit

    def ready(self):
        if not self.uploads:
            return
        ranks = self.engine.rpc("input_ready", list(self.uploads))
        for r in list(self.uploads):
            if all(r in rank for rank in ranks):
                unit = self.uploads.pop(r)
                activation_ns = max(rank[r] for rank in ranks)
                ready_ns = max(self.history_ready[r], activation_ns)
                self.plan.offer(unit, ready_ns)
                self.observe("ready", unit=unit, ready_ns=ready_ns, activation_ns=activation_ns,
                             kv_ns=self.history_ready[r],
                             enq_ns=time.monotonic_ns())

    def dispatch(self):
        if self.layout.frozen_cycle_graph:
            self.dispatch_frozen()
            return
        if len(self.inflight) >= self.layout.inflight:
            return
        prep_ns = time.monotonic_ns()
        action = self.plan.next_action()
        if action is None:
            return
        frozen = time.monotonic_ns()
        tables = tuple(self.ledger.table(u, action.stage) for u in action.members)
        submitted = time.monotonic_ns()
        self.engine.rpc("launch", action, tables)
        self.inflight[action.cycle, action.stage] = action
        self.observe("plan", action=action, prep_ns=prep_ns, freeze_ns=frozen,
                     v_ns=submitted, pick_ns=frozen,
                     kv_pages=sum(len(t) for t in tables), **self.plan.last_decision)

    def dispatch_frozen(self):
        # A captured bank and its timing events stay owned until B has retired on all ranks.
        if not self.frozen:
            if self.inflight:
                return
            begin = time.monotonic_ns()
            planned = self.plan.freeze_cycle()
            if not planned:
                return
            freeze = time.monotonic_ns()
            for a, decision in planned:
                tables = tuple(self.ledger.table(u, a.stage) for u in a.members)
                self.frozen.append((a, tables, decision, begin, freeze))
            fused = all(u.phase == "decode" and u.count == 1 for u in planned[-1][0].members)
            if fused:
                issued = time.monotonic_ns()
                self.engine.rpc("launch_cycle", tuple((a, t) for a, t, *_ in self.frozen))
                final = planned[-1][0]
                self.cycle_completion = (final.cycle, final.stage)
                while self.frozen:
                    self.record_frozen(self.frozen.popleft(), issued, True)
                return
        if len(self.inflight) < self.layout.inflight:
            item = self.frozen.popleft()
            issued = time.monotonic_ns()
            self.engine.rpc("launch", item[0], item[1])
            self.record_frozen(item, issued, False)

    def record_frozen(self, item, issued, graphed):
        action, tables, decision, begin, freeze = item
        self.inflight[action.cycle, action.stage] = action
        self.observe("plan", action=action, prep_ns=begin, freeze_ns=freeze, pick_ns=freeze,
                     v_ns=issued, cycle_graph=graphed, kv_pages=sum(map(len, tables)), **decision)

    def retire(self, sock):
        if not self.inflight:
            return
        keys = list(self.inflight)
        if self.cycle_completion is not None:
            final = self.cycle_completion
            if not all(final in rank for rank in self.engine.rpc("poll", [final])):
                return
            by_rank = self.engine.rpc("retire_cycle", keys)
            completed = [(key, [rank[i] for rank in by_rank]) for i, key in enumerate(keys)]
            self.cycle_completion = None
        else:
            ranks = self.engine.rpc("poll", keys)
            completed = [(key, self.engine.rpc("retire", key)) for key in keys
                         if all(key in rank for rank in ranks)]
        for key, reports in completed:
            action = self.inflight.pop(key)
            frames = reports[0]["frames"]
            for report in reports:
                del report["frames"]
            start = min(r["s_ns"] for r in reports)
            end = max(r["e_ns"] for r in reports)
            available = max(r["f_ns"] for r in reports)
            self.observe("completed", action=action, ranks=reports, s_ns=start, e_ns=end,
                         f_ns=available, gpu_ms=(end - start) / 1e6, omega_ns=time.monotonic_ns(),
                         layout_bytes=2 * action.rows * self.row_bytes)
            if action.stage != self.layout.b:
                continue
            counts = [u.count for u in action.members]
            for unit, pair in zip(action.members, split_frames(frames, counts, self.row_bytes),
                                  strict=True):
                r = unit.request
                self.ledger.finish(unit)
                self.history_ready[r] = end
                if r in self.cancelled:
                    self.release(r)
                else:
                    sock.send_multipart([self.sessions[r].peer,
                                         *pack(Message("result", r, work=unit), pair)])
                    self.observe("egress", unit=unit, sent_ns=time.monotonic_ns())

    def serve(self, endpoint):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(endpoint)
        try:
            while True:
                busy = bool(self.inflight or self.frozen or self.uploads
                            or self.plan.queued or self.plan.chain)
                if sock.poll(0 if busy else -1):
                    peer, *wire = sock.recv_multipart()
                    msg = None
                    try:
                        msg, frames = unpack(wire)
                        self.receive(sock, peer, msg, frames)
                    except (ValueError, msgspec.DecodeError) as exc:
                        request = msg.request if msg else "invalid"
                        sock.send_multipart([peer, *pack(Message("error", request, detail=str(exc)))])
                self.retire(sock)
                self.admit(sock)
                self.ready()
                self.dispatch()
        finally:
            sock.close(linger=0)
            ctx.term()
