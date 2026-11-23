# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU ownership of the paged KV physically resident on each CUDA rank."""

from dataclasses import dataclass, field

from .protocol import Layout, Work


@dataclass
class SessionPages:
    entry: int
    length: int
    claim: int
    tables: dict[int, list[int]]
    position: int = 0
    next_step: int = 0
    active: Work | None = None


class PageLedger:
    """Reserve growth at session admission, assign actual page IDs at each step."""

    def __init__(self, layout: Layout, stages: tuple[int, ...]):
        self.layout = layout
        self.free = {s: list(range(layout.blocks - 1, 0, -1)) for s in stages}
        self.claimed = dict.fromkeys(stages, 0)
        self.sessions: dict[str, SessionPages] = {}

    def open(self, request: str, entry: int, length: int, stages: tuple[int, ...]) -> bool:
        if request in self.sessions or not stages or len(set(stages)) != len(stages):
            raise ValueError("duplicate session or invalid KV path")
        if not 0 <= entry <= self.layout.b or not 0 < length <= self.layout.max_model_len:
            raise ValueError("request exceeds configured entry or context bounds")
        claim = (length + self.layout.block_size - 1) // self.layout.block_size
        if claim >= self.layout.blocks:
            raise ValueError("a single session cannot fit the KV pool")
        if any(self.claimed[s] + claim >= self.layout.blocks for s in stages):
            return False
        for stage in stages:
            self.claimed[stage] += claim
        self.sessions[request] = SessionPages(entry, length, claim, {s: [] for s in stages})
        return True

    def begin(self, unit: Work) -> None:
        session = self.sessions[unit.request]
        if (session.active is not None or unit.step != session.next_step
                or unit.entry != session.entry or unit.start != session.position
                or unit.end > session.length):
            raise ValueError("stale, duplicate or out-of-order unit")
        needed = (unit.end + self.layout.block_size - 1) // self.layout.block_size
        for stage, table in session.tables.items():
            table.extend(self.free[stage].pop() for _ in range(needed - len(table)))
        session.active = unit

    def table(self, unit: Work, stage: int) -> tuple[int, ...]:
        session = self.sessions[unit.request]
        if session.active != unit:
            raise ValueError("no reservation for this unit")
        return tuple(session.tables[stage])

    def finish(self, unit: Work) -> None:
        session = self.sessions[unit.request]
        if session.active != unit:
            raise ValueError("completion does not match active unit")
        session.position = unit.end
        session.next_step += 1
        session.active = None

    def release(self, request: str) -> None:
        # The service calls this after the last submitted consumer has retired.
        session = self.sessions.pop(request, None)
        if session is not None:
            for stage, table in session.tables.items():
                self.free[stage].extend(table)
                self.claimed[stage] -= session.claim


@dataclass
class BatchRows:
    """Token order used for activations, RoPE, paged attention and output slicing."""

    offsets: list[int] = field(default_factory=lambda: [0])
    positions: list[int] = field(default_factory=list)
    seq_lens: list[int] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)
    tables: list[list[int]] = field(default_factory=list)

    @classmethod
    def pack(cls, units: tuple[Work, ...], tables: tuple[tuple[int, ...], ...],
             block_size: int, table_width: int) -> "BatchRows":
        rows = cls()
        for unit, table in zip(units, tables, strict=True):
            if len(table) > table_width or not table:
                raise ValueError("invalid attention block table")
            positions = range(unit.start, unit.end)
            rows.positions.extend(positions)
            rows.slots.extend(table[p // block_size] * block_size + p % block_size
                              for p in positions)
            rows.seq_lens.append(unit.end)
            rows.offsets.append(rows.offsets[-1] + unit.count)
            rows.tables.append([*table, *([0] * (table_width - len(table)))])
        return rows
