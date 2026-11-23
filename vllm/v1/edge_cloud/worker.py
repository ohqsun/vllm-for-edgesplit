# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Segment RPCs run in the same persistent vLLM workers on every TP rank."""

import time
from dataclasses import dataclass

import msgspec
import torch

from vllm.config import set_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.v1.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.worker.workspace import init_workspace_manager

from .device import SegmentAttention
from .graphs import DecodeGraphs
from .model import load_partition, local_stages
from .pages import BatchRows
from .protocol import Action, Layout, Work

Tables = tuple[tuple[int, ...], ...]


def event():
    return torch.cuda.Event(enable_timing=True)


@dataclass
class Running:
    start: torch.cuda.Event
    packed: torch.cuda.Event
    end: torch.cuda.Event
    safe: torch.cuda.Event
    host: torch.Tensor | None
    refs: tuple
    slot: int
    mode: str = "eager"


class SegmentWorker(WorkerBase):
    def init_device(self):
        self.device = torch.device("cuda", self.local_rank)
        torch.cuda.set_device(self.device)
        init_worker_distributed_environment(self.vllm_config, self.rank,
                                            self.distributed_init_method, self.local_rank)
        init_workspace_manager(self.device)
        self.compute = torch.cuda.current_stream(self.device)
        self.upload = torch.cuda.Stream(device=self.device)
        self.download = torch.cuda.Stream(device=self.device)
        self.prepare_stream = torch.cuda.Stream(device=self.device)

    @torch.inference_mode()
    def load_model(self, *, load_dummy_weights=False):
        extra = self.vllm_config.additional_config["edge_cloud"]
        self.layout = layout = msgspec.convert(extra["layout"], type=Layout)
        self.stages = local_stages(layout, extra["entries"])
        self.width = self.model_config.hf_text_config.hidden_size
        self.dtype = self.model_config.dtype
        with set_current_vllm_config(self.vllm_config):
            self.model = load_partition(self.vllm_config, layout, self.stages, self.device)
            self.attn = {s: SegmentAttention(self.vllm_config, self.model, layout, s,
                                             self.device) for s in self.stages}
        self.scratch = torch.empty(
            (layout.inflight, 2, layout.tokens[-1], self.width),
            dtype=self.dtype, device=self.device,
        )
        self.free_slots = list(range(layout.inflight))
        self.inputs = {}
        self.carry = {}
        self.running: dict[tuple[int, int], Running] = {}
        self.generators = {}
        self.graphs = DecodeGraphs(self)
        self.anchor = event()
        torch.cuda.synchronize(self.device)
        before = time.monotonic_ns()
        self.anchor.record(self.compute)
        self.anchor.synchronize()
        after = time.monotonic_ns()
        self.anchor_ns = (before + after) // 2
        self.anchor_error_ns = (after - before) // 2

    def clock(self, stamp) -> int:
        return self.anchor_ns + round(self.anchor.elapsed_time(stamp) * 1e6)

    def capacity(self):
        free, total = torch.cuda.mem_get_info(self.device)
        spare = int(total * (1 - self.cache_config.gpu_memory_utilization))
        return max(0, free - spare)

    def hardware(self):
        return (torch.cuda.get_device_name(self.device),
                torch.cuda.get_device_capability(self.device), torch.version.cuda,
                str(torch.__version__))

    @torch.inference_mode()
    def profile_action(self, action, tables):
        """Seed representative device inputs on an isolated calibration executor."""
        chunks = []
        if action.inherited:
            chunks.append((None, sum(u.count for u in action.members[:action.inherited])))
        chunks.extend((u.request, u.count) for u in action.members[action.inherited:])
        with torch.cuda.stream(self.compute):
            for request, rows in chunks:
                pair = tuple(torch.zeros((rows, self.width), device=self.device,
                                         dtype=self.dtype) for _ in range(2))
                ready = event()
                ready.record()
                if request is None:
                    self.carry[action.cycle] = (pair, ready)
                else:
                    self.inputs[request] = (pair, ready)
        self.launch(action, tables)
        key = (action.cycle, action.stage)
        self.running[key].safe.synchronize()
        report = self.retire(key)
        report.pop("frames")
        self.carry.pop(action.cycle, None)
        return report

    def _from_wire(self, raw, count):
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return data.view(self.dtype).reshape(count, self.width).pin_memory().to(
            self.device, non_blocking=True
        )

    def _to_host(self, pair):
        host = torch.empty((2, *pair[0].shape), dtype=self.dtype, pin_memory=True)
        for dst, src in zip(host, pair, strict=True):
            dst.copy_(src, non_blocking=True)
        return host

    @staticmethod
    def frames(host):
        return tuple(t.view(torch.uint8).numpy().tobytes() for t in host)

    @torch.inference_mode()
    def put_input(self, unit: Work, frames):
        if unit.request in self.inputs:
            raise ValueError("duplicate activation upload")
        with torch.cuda.stream(self.upload):
            if self.rank == 0:
                pair = tuple(self._from_wire(f, unit.count) for f in frames)
            else:
                pair = tuple(torch.empty((unit.count, self.width), device=self.device,
                                         dtype=self.dtype) for _ in range(2))
            group = get_tp_group()
            for tensor in pair:
                group.broadcast(tensor)
            ready = event()
            ready.record()
        self.inputs[unit.request] = (pair, ready)

    def input_ready(self, requests):
        return {r: self.clock(self.inputs[r][1]) for r in requests
                if r in self.inputs and self.inputs[r][1].query()}

    def drop_input(self, request):
        # A cancelled transfer may still own device buffers on its upload stream.
        self.inputs.pop(request, None)
        self.generators.pop(request, None)

    def _rows(self, units, tables):
        width = (self.layout.max_model_len + self.layout.block_size - 1) // self.layout.block_size
        return BatchRows.pack(units, tables, self.layout.block_size, width)

    def _cloud_forward(self, action, batch, hidden, residual):
        return self.graphs.forward(action, batch, hidden, residual)

    def graph_candidates(self):
        return self.graphs.candidates()

    @torch.inference_mode()
    def capture_graphs(self, keys):
        with set_current_vllm_config(self.vllm_config):
            self.graphs.capture(keys)

    @torch.inference_mode()
    def launch(self, action: Action, tables: Tables):
        rows = self._rows(action.members, tables)
        with torch.cuda.stream(self.prepare_stream):
            batch = self.attn[action.stage].prepare(rows)
            prepared = self.prepare_stream.record_event()
        slot = self.free_slots.pop()
        start, packed, end = event(), event(), event()
        chunks = []
        if action.inherited:
            chunks.append(self.carry.pop(action.cycle))
        for unit in action.members[action.inherited:]:
            chunks.append(self.inputs.pop(unit.request))
        target = self.scratch[slot, :, :action.rows]
        with torch.cuda.stream(self.compute), set_current_vllm_config(self.vllm_config):
            self.compute.wait_event(prepared)
            for _, ready in chunks:
                self.compute.wait_event(ready)
            start.record()
            offset = 0
            for (hidden, residual), _ in chunks:
                size = hidden.shape[0]
                target[0, offset:offset + size].copy_(hidden)
                target[1, offset:offset + size].copy_(residual)
                offset += size
            packed.record()
            output, mode = self._cloud_forward(action, batch, target[0], target[1])
            end.record()
        host = None
        safe = end
        if action.stage < self.layout.b:
            self.carry[action.cycle] = (output, end)
        elif self.rank == 0:
            with torch.cuda.stream(self.download):
                self.download.wait_event(end)
                host = self._to_host(output)
                safe = self.download.record_event()
        self.running[action.cycle, action.stage] = Running(
            start, packed, end, safe, host, (batch, chunks, output), slot, mode
        )

    def poll(self, keys):
        return [key for key in keys if self.running[key].safe.query()]

    def retire(self, key):
        item = self.running.pop(key)
        self.free_slots.append(item.slot)
        return {
            "s_ns": self.clock(item.start), "e_ns": self.clock(item.end),
            "gpu_ms": item.start.elapsed_time(item.end),
            "layout_ms": item.start.elapsed_time(item.packed),
            "clock_error_ns": self.anchor_error_ns, "mode": item.mode,
            "frames": self.frames(item.host) if item.host is not None else None,
        }

    @torch.inference_mode()
    def edge_prefix(self, unit: Work, ids, tables):
        with torch.cuda.stream(self.compute), set_current_vllm_config(self.vllm_config):
            tokens = torch.tensor(ids, dtype=torch.long, device=self.device)
            hidden, residual = self.model.embed_input_ids(tokens), None
            for stage in range(-1, unit.entry):
                batch = self.attn[stage].prepare(self._rows((unit,), (tables[stage],)))
                hidden, residual = self.attn[stage].forward(self.model, batch, hidden, residual)
            host = self._to_host((hidden, residual))
            self.compute.synchronize()
        return self.frames(host)

    @torch.inference_mode()
    def edge_tail(self, unit: Work, frames, table, temperature, seed, return_logits=False):
        stage = self.layout.b + 1
        with torch.cuda.stream(self.compute), set_current_vllm_config(self.vllm_config):
            hidden, residual = (self._from_wire(f, unit.count) for f in frames)
            batch = self.attn[stage].prepare(self._rows((unit,), (table,)))
            hidden, residual = self.attn[stage].forward(self.model, batch, hidden, residual)
            if not unit.emit:
                self.compute.synchronize()
                return None
            logits = self.model.last_logits(hidden[-1:], residual[-1:])
            if return_logits:
                return logits.float().cpu()
            if temperature == 0:
                return logits.argmax(dim=-1).item()
            if unit.request not in self.generators:
                self.generators[unit.request] = torch.Generator(device=self.device).manual_seed(seed)
            probs = (logits.float() / temperature).softmax(dim=-1)
            return random_sample(probs, {0: self.generators[unit.request]}).item()
