# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native vLLM paged attention for one physical layer segment."""

from dataclasses import dataclass

import torch

from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata, get_kv_cache_spec, init_attn_backend, init_kv_cache,
)

from .model import PartitionedQwen3
from .pages import BatchRows
from .protocol import Layout


@dataclass
class DeviceBatch:
    positions: torch.Tensor
    offsets: torch.Tensor
    lengths: torch.Tensor
    tables: torch.Tensor
    slots: torch.Tensor
    metadata: dict
    layer_slots: dict[str, torch.Tensor]


class SegmentAttention:
    def __init__(self, cfg: VllmConfig, model: PartitionedQwen3,
                 layout: Layout, stage: int, device: torch.device):
        self.cfg, self.device = cfg, device
        self.layout, self.stage = layout, stage
        specs = get_kv_cache_spec(cfg)
        lo, hi = model.ranges[stage]
        self.names = [f"model.layers.{i}.self_attn.attn" for i in range(lo, hi)]
        spec = specs[self.names[0]]
        if spec.block_size != layout.block_size or any(specs[n] != spec for n in self.names):
            raise ValueError("partition requires uniform dense-attention pages")
        self.cache = KVCacheConfig(layout.blocks, [
            KVCacheTensor(layout.blocks * spec.page_size_bytes, [n]) for n in self.names
        ], [KVCacheGroupSpec(self.names, spec)])
        self.groups, self.cg_support, kernel = init_attn_backend(self.cache, cfg, device)
        if kernel != [layout.block_size]:
            raise ValueError(f"set block_size to a native kernel page size: {kernel}")
        self.physical = init_kv_cache(
            [], cfg.compilation_config.static_forward_context, self.cache, self.groups,
            device, cfg.cache_config.cache_dtype, kernel, cfg,
        )

    def prepare(self, rows: BatchRows, max_context: int | None = None,
                fixed_fields=None) -> DeviceBatch:
        def upload(values, dtype):
            cpu = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
            return cpu.to(self.device, non_blocking=True)

        offsets_cpu = torch.tensor(rows.offsets, dtype=torch.int32, pin_memory=True)
        lengths_cpu = torch.tensor(rows.seq_lens, dtype=torch.int32, pin_memory=True)
        offsets = offsets_cpu.to(self.device, non_blocking=True)
        if fixed_fields is None:
            lengths = lengths_cpu.to(self.device, non_blocking=True)
            tables = upload(rows.tables, torch.int32)
            slots = upload(rows.slots, torch.int64)
            positions = upload(rows.positions, torch.int64)
        else:
            positions, lengths, slots, tables = fixed_fields
        max_query = max(b - a for a, b in zip(rows.offsets, rows.offsets[1:]))
        metadata = build_attn_metadata(
            self.groups, len(rows.seq_lens), len(rows.positions), offsets, offsets_cpu,
            max_query, lengths, max_context or max(rows.seq_lens), [tables],
            slots.unsqueeze(0), self.cache, seq_lens_cpu_upper_bound=lengths_cpu,
            positions=positions,
        )
        return DeviceBatch(positions, offsets, lengths, tables, slots, metadata,
                           dict.fromkeys(self.names, slots))

    def forward(self, model, batch: DeviceBatch, hidden, residual):
        with set_forward_context(batch.metadata, self.cfg, num_tokens=hidden.shape[0],
                                 slot_mapping=batch.layer_slots):
            return model.forward_segment(self.stage, batch.positions, hidden, residual)
