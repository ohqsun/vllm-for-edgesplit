# SPDX-License-Identifier: Apache-2.0
"""One captured decode suffix per possible starting entrance on each CUDA rank."""

from dataclasses import dataclass

import torch

from vllm.distributed.parallel_state import graph_capture

from .pages import BatchRows


def metadata_fields(storage, capacities, width):
    """Make aligned typed views of one transfer buffer for all stages."""
    offset = 0
    for n in capacities:
        positions = storage[offset : offset + n]
        slots = storage[offset + n : offset + 2 * n]
        offset += 2 * n
        words = (n * (width + 1) + 1) // 2
        ints = storage[offset : offset + words].view(torch.int32)
        lengths = ints[:n]
        tables = ints[n : n + n * width].view(n, width)
        yield positions, lengths, slots, tables
        offset += words


@dataclass
class CycleGraph:
    graph: torch.cuda.CUDAGraph
    inputs: list[torch.Tensor]
    host_metadata: torch.Tensor
    device_metadata: torch.Tensor
    host_fields: list
    batches: list  # Own captured attention metadata and its static query offsets.
    stamps: list
    output: tuple

    @classmethod
    def capture(cls, worker, first):
        layout = worker.layout
        width = (layout.max_model_len + layout.block_size - 1) // layout.block_size
        capacities = [
            min(t, s) for t, s in zip(layout.tokens[first:], layout.sequences[first:])
        ]
        words = sum(2 * n + (n * (width + 1) + 1) // 2 for n in capacities)
        host = torch.zeros(words, dtype=torch.int64, pin_memory=True)
        device = torch.empty_like(host, device=worker.device)
        host_fields = []
        for fields in metadata_fields(host, capacities, width):
            _, lengths, slots, _ = fields
            lengths.fill_(1)
            slots.fill_(-1)
            host_fields.append(tuple(t.numpy() for t in fields))
        device.copy_(host, non_blocking=True)
        inputs, batches, stamps = [], [], []
        for i, fields in enumerate(metadata_fields(device, capacities, width)):
            stage, n = first + i, capacities[i]
            inputs.append(
                torch.zeros(
                    (2, n, worker.width), device=worker.device, dtype=worker.dtype
                )
            )
            rows = BatchRows(
                list(range(n + 1)),
                [0] * n,
                [1] * n,
                [-1] * n,
                [[0] * width for _ in range(n)],
            )
            batches.append(
                worker.attn[stage].prepare(
                    rows, max_context=layout.max_model_len, fixed_fields=fields
                )
            )
            stamps.append(
                tuple(
                    torch.cuda.Event(enable_timing=True, external=True)
                    for _ in range(2)
                )
            )

        def body():
            for i, (bank, batch, (start, end)) in enumerate(
                zip(inputs, batches, stamps, strict=True)
            ):
                stage = first + i
                start.record()
                hidden, residual = worker.attn[stage].forward(
                    worker.model, batch, bank[0], bank[1]
                )
                if stage != layout.b:
                    # Fused RMSNorm can modify the current residual in place. The next
                    # stage owns separate storage for its preloaded deeper entrances.
                    n = batch.positions.shape[0]
                    valid = (batch.slots >= 0).view(n, 1)
                    for dst, src in zip(
                        inputs[i + 1][:, :n].unbind(), (hidden, residual), strict=True
                    ):
                        torch.where(valid, src, dst, out=dst)
                end.record()
            return hidden, residual

        init_stream = torch.cuda.current_stream(worker.device)
        with graph_capture(worker.device) as ctx:
            ctx.stream.wait_stream(init_stream)
            with torch.cuda.stream(ctx.stream):
                body()
            ctx.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                outputs = body()
        return cls(graph, inputs, host, device, host_fields, batches, stamps, outputs)

    def stage_inputs(self, worker, plan):
        refs = []
        for (action, tables), fields, bank in zip(
            plan, self.host_fields, self.inputs, strict=True
        ):
            rows = worker._rows(action.members, tables)
            n = len(rows.positions)
            for dst, values, pad in zip(
                fields,
                (rows.positions, rows.seq_lens, rows.slots, rows.tables),
                (0, 1, -1, 0),
                strict=True,
            ):
                dst[:n] = values
                dst[n:] = pad
            for i, unit in enumerate(
                action.members[action.inherited :], action.inherited
            ):
                pair, ready = worker.inputs.pop(unit.request)
                worker.compute.wait_event(ready)
                for dst, src in zip(bank[:, i : i + 1].unbind(), pair, strict=True):
                    dst.copy_(src)
                refs.append(pair)
        self.device_metadata.copy_(self.host_metadata, non_blocking=True)
        return refs
