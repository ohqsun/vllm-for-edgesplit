# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration and wire types shared by the edge, cloud and trace client."""

from pathlib import Path
from typing import Literal

import msgspec


class Layout(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    # Public cuts count completed model layers; internal stage indices start at 0.
    cuts: tuple[int, ...]
    tokens: tuple[int, ...]
    sequences: tuple[int, ...]
    reserve_tokens: int = 1
    blocks: int = 256  # Physical KV pages per layer, including scratch page zero.
    block_size: int = 16
    max_model_len: int = 2048
    inflight: int = 2
    gamma_a_ms: float | None = None
    gamma_b_ms: float | None = None
    graph_sizes: tuple[int, ...] = ()
    frozen_cycle_graph: bool = False

    def __post_init__(self):
        if self.frozen_cycle_graph and self.graph_sizes:
            raise ValueError("choose whole-cycle graphs or per-stage graph sizes")
        if not self.cuts or min(self.cuts) < 1 or any(
            b <= a for a, b in zip(self.cuts, self.cuts[1:])
        ):
            raise ValueError("cuts must be strictly increasing positive depths")
        if len(self.tokens) != len(self.cuts) or len(self.sequences) != len(self.cuts):
            raise ValueError("supply one token and sequence limit per cut")
        if min(self.tokens + self.sequences) < 1 or any(
            b <= a for a, b in zip(self.tokens, self.tokens[1:])
        ) or any(b < a for a, b in zip(self.sequences, self.sequences[1:])):
            raise ValueError("invalid per-stage batch limits")
        if not 1 <= self.reserve_tokens <= self.tokens[-1]:
            raise ValueError("invalid deep-entry reservation")
        if self.blocks < 2 or min(self.block_size, self.inflight, self.max_model_len) < 1:
            raise ValueError("invalid KV or in-flight capacity")
        if any(x is not None and not 0 < x < float("inf")
               for x in (self.gamma_a_ms, self.gamma_b_ms)):
            raise ValueError("duration budgets must be positive finite milliseconds")
        if any(x < 1 or x > self.tokens[-1] for x in self.graph_sizes):
            raise ValueError("graph sizes must fit the largest stage")

    @classmethod
    def load(cls, path: str) -> "Layout":
        return msgspec.json.decode(Path(path).read_bytes(), type=cls)

    @property
    def b(self) -> int:
        return len(self.cuts) - 1

    def layers(self, stage: int, depth: int) -> tuple[int, int]:
        if self.cuts[-1] >= depth - 1 or not -1 <= stage <= self.b + 1:
            raise ValueError("partition must leave a cloud suffix and an edge tail")
        bounds = (0, *self.cuts, depth - 1, depth)
        return bounds[stage + 1], bounds[stage + 2]


class Work(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    request: str
    step: int
    entry: int
    start: int
    count: int
    phase: Literal["prefill", "decode"]
    emit: bool

    def __post_init__(self):
        if not self.request or min(self.step, self.entry, self.start) < 0 or self.count < 1:
            raise ValueError("invalid work unit")
        if self.phase == "decode" and (self.count != 1 or not self.emit):
            raise ValueError("ordinary decode processes one token and emits one token")

    @property
    def end(self) -> int:
        return self.start + self.count


class Action(msgspec.Struct, frozen=True):
    cycle: int
    stage: int
    members: tuple[Work, ...]
    inherited: int

    @property
    def rows(self) -> int:
        return sum(unit.count for unit in self.members)


class Generate(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    request: str
    prompt_ids: tuple[int, ...]
    cut: int
    max_tokens: int
    temperature: float = 0.0
    seed: int = 0
    ignore_eos: bool = False

    def __post_init__(self):
        if not self.request or not self.prompt_ids or self.max_tokens < 1:
            raise ValueError("generation needs input IDs and a positive output limit")
        if not 0 <= self.temperature < float("inf"):
            raise ValueError("invalid sampling temperature")


class Message(msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True):
    """A typed control frame, optionally followed by two contiguous tensor frames."""

    kind: Literal["open", "accepted", "work", "result", "close", "cancel",
                  "generate", "token", "done", "error"]
    request: str
    version: int = 1
    model_key: str = ""
    entry: int = 0
    length: int = 0
    work: Work | None = None
    generate: Generate | None = None
    token: int | None = None
    detail: str = ""

    def __post_init__(self):
        if self.version != 1 or not self.request:
            raise ValueError("unsupported protocol version or empty request ID")
