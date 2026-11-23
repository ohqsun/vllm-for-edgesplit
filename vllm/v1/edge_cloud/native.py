# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Timing-only worker for the stock vllm serve scheduler, forward and sampler.

Select --worker-cls vllm.v1.edge_cloud.native.TimedWorker and provide
--additional-config '{"edge_cloud_native_events":"/path/to/run"}'.
The directory receives one JSONL file per rank of a dedicated baseline run.
"""

import queue
import threading
import time
from collections import deque
from pathlib import Path

import msgspec
import torch

from vllm.v1.worker.gpu_worker import Worker


class NativeMeter:
    def __init__(self, worker, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.stream = (path / f"rank-{worker.rank}.jsonl").open("xb")
        cfg = worker.vllm_config
        self.rank, self.device = worker.rank, worker.device
        self.write({"kind": "native_config", "rank": self.rank,
                    "tp": cfg.parallel_config.tensor_parallel_size,
                    "model": cfg.additional_config.get("edge_cloud_model_id", cfg.model_config.model),
                    "revision": cfg.model_config.revision,
                    "dtype": str(cfg.model_config.dtype), "max_model_len": cfg.model_config.max_model_len,
                    "gpu": torch.cuda.get_device_name(self.device),
                    "memory_fraction": cfg.cache_config.gpu_memory_utilization,
                    "prefix_caching": cfg.cache_config.enable_prefix_caching,
                    "token_limit": cfg.scheduler_config.max_num_batched_tokens,
                    "graphs": str(cfg.compilation_config.cudagraph_mode)})
        self.anchor = torch.cuda.Event(enable_timing=True)
        torch.cuda.current_stream().synchronize()
        before = time.monotonic_ns()
        self.anchor.record()
        self.anchor.synchronize()
        after = time.monotonic_ns()
        self.anchor_ns = (before + after) // 2
        self.error_ns = (after - before) // 2
        self.number = 0
        self.active = deque()
        self.queue = queue.Queue()
        self.writer = threading.Thread(target=self.collect, daemon=True)
        self.writer.start()

    def write(self, row):
        self.stream.write(msgspec.json.encode(row) + b"\n")
        self.stream.flush()

    def begin(self, scheduled):
        self.number += 1
        self.active.append((self.number, dict(scheduled.num_scheduled_tokens), {}))
        self.mark("forward_start")

    def mark(self, key):
        stamp = torch.cuda.Event(enable_timing=True)
        stamp.record()
        # A queued forward belongs to the newest action, sampling retires the oldest.
        current = self.active[-1] if key.startswith("forward") else self.active[0]
        current[2][key] = stamp

    def finish(self):
        self.mark("sample_end")
        self.queue.put(self.active.popleft())

    def collect(self):
        torch.cuda.set_device(self.device)
        while (item := self.queue.get()) is not None:
            batch, tokens, stamps = item
            stamps["sample_end"].synchronize()
            times = {k: self.anchor_ns + round(self.anchor.elapsed_time(t) * 1e6)
                     for k, t in stamps.items()}
            self.write({"kind": "native_batch", "batch": batch, "members": list(tokens),
                        "scheduled_tokens": tokens,
                        "rank": self.rank, "clock_error_ns": self.error_ns, **times})

    def close(self):
        self.queue.put(None)
        self.writer.join()
        self.stream.close()


class TimedWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        cfg = self.vllm_config
        if (cfg.parallel_config.pipeline_parallel_size != 1
                or cfg.parallel_config.data_parallel_size != 1 or cfg.speculative_config is not None):
            raise ValueError("the baseline uses a single executor with fixed TP")
        directory = cfg.additional_config.get("edge_cloud_native_events")
        if not directory:
            raise ValueError("set additional_config.edge_cloud_native_events to a fresh run directory")
        self.edge_cloud_meter = NativeMeter(self, directory)
        self.model_runner.edge_cloud_timing = self.edge_cloud_meter

    def shutdown(self):
        if (meter := getattr(self, "edge_cloud_meter", None)) is not None:
            meter.close()
            self.edge_cloud_meter = None
        super().shutdown()
