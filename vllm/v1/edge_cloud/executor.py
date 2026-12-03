# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch an opt-in segment worker through vLLM's native uni/MP executors."""

import msgspec

from vllm.engine.arg_utils import EngineArgs
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.executor.abstract import Executor

from .protocol import Layout


class SegmentExecutor:
    def __init__(self, model: str, layout: Layout, entries: tuple[int, ...] | None,
                 tp: int = 1, dtype: str = "bfloat16", revision: str | None = None,
                 memory: float = 0.9):
        if entries is not None and tp != 1:
            raise ValueError("edge workers use one CUDA device per process")
        args = EngineArgs(
            model=model, revision=revision, dtype=dtype, tensor_parallel_size=tp,
            max_model_len=layout.max_model_len, block_size=layout.block_size,
            max_num_batched_tokens=layout.tokens[-1],
            max_num_seqs=min(layout.sequences[-1], layout.tokens[-1]),
            enable_prefix_caching=False, enforce_eager=True, enable_chunked_prefill=True,
            async_scheduling=False, gpu_memory_utilization=memory,
            attention_backend=AttentionBackendEnum.TRITON_ATTN,
            worker_cls="vllm.v1.edge_cloud.worker.SegmentWorker",
            distributed_executor_backend="mp" if tp > 1 else "uni",
            additional_config={"edge_cloud": {
                "layout": msgspec.to_builtins(layout), "entries": entries,
            }},
        )
        self.config = args.create_engine_config()
        self.engine = Executor.get_class(self.config)(self.config)
        self.layout = layout
        self.tp = tp
        self.graph_keys = set()
        if entries is None and layout.frozen_cycle_graph:
            try:
                self.rpc("capture_cycle_graphs")
            except BaseException:
                self.close()
                raise
        if entries is None and layout.graph_sizes:
            try:
                supported = self.rpc("graph_candidates")
                common = set.intersection(*(set(keys) for keys in supported))
                for key in sorted(common):
                    if all(self.rpc("graph_room", key)):
                        self.rpc("capture_graphs", [key])
                        self.graph_keys.add(key)
            except BaseException:
                self.close()
                raise

    def rpc(self, method, *args):
        return self.engine.collective_rpc(method, args=args)

    def close(self):
        self.engine.shutdown()
