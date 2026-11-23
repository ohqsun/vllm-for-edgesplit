# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One static decode graph per supported (layer segment, padded row count)."""

from dataclasses import dataclass

import torch

from vllm.distributed.parallel_state import graph_capture
from vllm.v1.attention.backend import AttentionCGSupport

from .device import DeviceBatch
from .pages import BatchRows
from .protocol import Action


def select_graph(stage, members, keys):
    if not keys:
        return None, "eager/no-capture"
    if any(unit.phase != "decode" or unit.count != 1 for unit in members):
        return None, "eager/prefill"
    size = min((k for s, k in keys if s == stage and k >= len(members)), default=None)
    return (size, f"graph/{size}") if size else (None, "eager/shape")


@dataclass
class Captured:
    graph: torch.cuda.CUDAGraph
    batch: DeviceBatch
    inputs: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor]


class DecodeGraphs:
    def __init__(self, worker):
        self.worker = worker
        self.graphs: dict[tuple[int, int], Captured] = {}

    def candidates(self):
        w = self.worker
        return [(s, n) for s in w.stages for n in w.layout.graph_sizes
                if 0 <= s <= w.layout.b and n <= min(w.layout.tokens[s], w.layout.sequences[s])
                and w.attn[s].cg_support.min_cg_support != AttentionCGSupport.NEVER]

    def capture(self, keys):
        w = self.worker
        width = (w.layout.max_model_len + w.layout.block_size - 1) // w.layout.block_size
        with graph_capture(w.device) as context:
            for stage, n in keys:
                # Page zero is reserved on every rank. A negative slot suppresses writes.
                rows = BatchRows(list(range(n + 1)), [0] * n, [1] * n, [-1] * n,
                                 [[0] * width for _ in range(n)])
                attn = w.attn[stage]
                batch = attn.prepare(rows, max_context=w.layout.max_model_len)
                inputs = torch.zeros((2, n, w.width), device=w.device, dtype=w.dtype)
                attn.forward(w.model, batch, inputs[0], inputs[1])
                context.stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=context.stream):
                    outputs = attn.forward(w.model, batch, inputs[0], inputs[1])
                self.graphs[stage, n] = Captured(graph, batch, inputs, outputs)
        torch.cuda.synchronize(w.device)

    def forward(self, action: Action, batch: DeviceBatch, hidden, residual):
        size, mode = select_graph(action.stage, action.members, self.graphs)
        if size is None:
            return self.worker.attn[action.stage].forward(
                self.worker.model, batch, hidden, residual), mode, ()
        cap = self.graphs[action.stage, size]
        n = action.rows
        # The Triton single-token path has fixed query offsets. Its remaining
        # data-dependent fields are these four tensors and the input pair.
        before, staged, replayed, saved = (torch.cuda.Event(enable_timing=True) for _ in range(4))
        before.record()
        for name, pad in (("positions", 0), ("lengths", 1), ("slots", -1), ("tables", 0)):
            target = getattr(cap.batch, name)
            target[:n].copy_(getattr(batch, name))
            target[n:].fill_(pad)
        cap.inputs[0, :n].copy_(hidden)
        cap.inputs[1, :n].copy_(residual)
        cap.inputs[:, n:].zero_()
        staged.record()
        cap.graph.replay()
        replayed.record()
        # Another cycle may replay this graph while rank zero is downloading B.
        outputs = tuple(t[:n].clone() for t in cap.outputs)
        saved.record()
        return outputs, mode, ((before, staged), (replayed, saved))
