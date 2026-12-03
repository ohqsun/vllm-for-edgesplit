# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""An event-loop-owned planner. One call freezes exactly one device action."""

import heapq
import itertools
from collections.abc import Callable
from dataclasses import dataclass

from .protocol import Action, Layout, Work

Batch = tuple[Work, ...]
Estimate = Callable[[int, Batch], float]
Reservation = Callable[[Work, int], bool]


class MissingEstimate(ValueError):
    """No measurements cover the proposed device action."""


@dataclass
class Chain:
    stage: int
    members: Batch = ()
    protected: Batch = ()
    reserved_tokens: int = 0
    frozen_a_ms: float = 0.0


class FixedAB:
    def __init__(self, layout: Layout, estimate: Estimate | None = None,
                 reserved: Reservation | None = None):
        self.layout = layout
        if (layout.gamma_a_ms is not None or layout.gamma_b_ms is not None) and estimate is None:
            raise ValueError("finite duration limits require a measured cost profile")
        self.estimate = estimate
        self.reserved = reserved
        self.queues: list[list[tuple[int, int, Work]]] = [[] for _ in layout.cuts]
        self.serial = itertools.count()
        self.queued: set[str] = set()
        self.cycle = 0
        self.chain: Chain | None = None
        self.last_decision = {}

    def check_singleton(self, unit: Work) -> None:
        if self.estimate is None:
            return
        b = self.layout.b
        if self.layout.gamma_a_ms is not None:
            ms = sum(self.estimate(s, (unit,)) for s in range(unit.entry, b))
            if ms > self.layout.gamma_a_ms:
                raise ValueError(f"even the singleton A chain requires {ms:g} ms")
        if self.layout.gamma_b_ms is not None:
            ms = self.estimate(b, (unit,))
            if ms > self.layout.gamma_b_ms:
                raise ValueError(f"even singleton B requires {ms:g} ms")

    def offer(self, unit: Work, ready_ns: int):
        if not 0 <= unit.entry <= self.layout.b or unit.request in self.queued:
            raise ValueError("invalid or duplicate ready unit")
        if unit.count > min(self.layout.tokens[unit.entry:]):
            raise ValueError("unit exceeds a downstream token limit")
        heapq.heappush(self.queues[unit.entry], (ready_ns, next(self.serial), unit))
        self.queued.add(unit.request)

    def discard_waiting(self, request: str) -> bool:
        # Protected cK heads and all inherited members must finish their chain.
        if self.chain and any(u.request == request for u in self.chain.protected):
            return False
        if request not in self.queued:
            return False
        for queue in self.queues:
            queue[:] = [item for item in queue if item[2].request != request]
            heapq.heapify(queue)
        self.queued.remove(request)
        return True

    def _limits(self, stage: int, batch: Batch) -> bool:
        if len(batch) > self.layout.sequences[stage]:
            return self._blocked(stage, "sequence_limit")
        if sum(u.count for u in batch) > self.layout.tokens[stage]:
            return self._blocked(stage, "token_limit")
        if self.reserved is not None and not all(self.reserved(u, stage) for u in batch):
            return self._blocked(stage, "kv_reservation")
        return True

    def _blocked(self, stage: int, reason: str) -> bool:
        self.last_decision["blocked_by"] = {"stage": stage, "reason": reason}
        return False

    def _cost(self, stage: int, batch: Batch) -> float:
        try:
            return self.estimate(stage, batch) if self.estimate else 0.0
        except MissingEstimate as exc:
            self.last_decision["missing_estimate"] = str(exc)
            return float("inf")

    def _b_fits(self, batch: Batch) -> bool:
        b = self.layout.b
        if not self._limits(b, batch):
            return False
        if self.layout.gamma_b_ms is not None and self._cost(b, batch) > self.layout.gamma_b_ms:
            return self._blocked(b, "b_duration_limit")
        return True

    def _fits(self, chain: Chain, members: Batch) -> bool:
        b = self.layout.b
        if sum(u.count for u in members) > self.layout.tokens[b] - chain.reserved_tokens:
            return self._blocked(b, "deep_entry_reservation")
        remaining = range(chain.stage, b)
        if not all(self._limits(s, members) for s in remaining):
            return False
        if self.layout.gamma_a_ms is not None:
            cost = chain.frozen_a_ms + sum(self._cost(s, members) for s in remaining)
            if cost > self.layout.gamma_a_ms:
                return self._blocked(chain.stage, "a_duration_limit")
        return self._b_fits(members + chain.protected)

    def _start(self) -> Chain | None:
        b = self.layout.b
        reserve = 0
        protected: Batch = ()
        if self.queues[b]:
            reserve = max(self.layout.reserve_tokens, self.queues[b][0][2].count)
            for _, _, unit in sorted(self.queues[b]):
                prefix = (*protected, unit)
                if sum(j.count for j in prefix) > reserve or not self._b_fits(prefix):
                    break
                protected = prefix
            if not protected:
                return None
        for stage, queue in enumerate(self.queues[:b]):
            chain = Chain(stage, protected=protected, reserved_tokens=reserve)
            if queue and self._fits(chain, (queue[0][2],)):
                return chain
        return Chain(b, protected=protected) if protected else None

    def freeze_cycle(self):
        """Take one FCFS snapshot on the queue owner, including every downstream admission."""
        if self.chain is not None:
            raise RuntimeError("cannot freeze a partially dispatched chain")
        result = []
        while (action := self.next_action()) is not None:
            result.append((action, self.last_decision))
            if action.stage == self.layout.b:
                break
        return result

    def next_action(self) -> Action | None:
        self.last_decision = {}
        chain = self.chain or self._start()
        if chain is None:
            return None
        self.last_decision.clear()
        stage, members = chain.stage, chain.members
        inherited = len(members)
        queue = self.queues[stage]
        if stage == self.layout.b:
            for expected in chain.protected:
                unit = heapq.heappop(queue)[2]
                if unit != expected:
                    raise RuntimeError("protected deep-entry prefix changed")
                self.queued.remove(unit.request)
            members += chain.protected
        while queue:
            unit = queue[0][2]
            trial = (*members, unit)
            fits = self._b_fits(trial) if stage == self.layout.b else self._fits(chain, trial)
            if not fits:
                break
            heapq.heappop(queue)
            self.queued.remove(unit.request)
            members = trial
        action = Action(self.cycle, stage, members, inherited)
        self.last_decision.update(reserved_tokens=chain.reserved_tokens,
                                  protected=[u.request for u in chain.protected],
                                  waiting_head=queue[0][2].request if queue else None)
        if stage == self.layout.b:
            self.chain = None
            self.cycle += 1
        else:
            chain.members = members
            if self.layout.gamma_a_ms is not None:
                chain.frozen_a_ms += self._cost(stage, members)
            chain.stage += 1
            self.chain = chain
        return action
