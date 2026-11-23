# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Independent CUDA edge and cloud services."""

import asyncio

from vllm.entrypoints.cli.types import CLISubcommand


class EdgeCloudCommand(CLISubcommand):
    name = "edge-cloud"

    def subparser_init(self, subparsers):
        parser = subparsers.add_parser(self.name, help="Run partitioned Qwen3 inference")
        roles = parser.add_subparsers(dest="role", required=True)
        cloud = roles.add_parser("cloud", help="Launch the shared multi-entry executor")
        edge = roles.add_parser("edge", help="Serve generations on one CUDA edge")
        profile = roles.add_parser("profile", help="Calibrate segment costs on the target TP group")
        replay = roles.add_parser("replay", help="Replay a token-ID trace or join saved results with GPU events")
        source = replay.add_mutually_exclusive_group(required=True)
        source.add_argument("--trace", help="Input JSONL of arrivals, prompts, cuts and SLOs")
        source.add_argument("--from-result", help="Previously saved client result for offline accounting")
        replay.add_argument("--backend", choices=["fixed-ab", "native"], default="fixed-ab")
        replay.add_argument("--edge", action="append", default=[], metavar="NAME=TCP_ENDPOINT")
        replay.add_argument("--native-url", default="http://127.0.0.1:8000/v1")
        replay.add_argument("--model", default="Qwen/Qwen3-0.6B")
        replay.add_argument("--output", required=True)
        replay.add_argument("--device-events", nargs="+", help="Cloud JSONL or all native rank JSONL files")
        replay.add_argument("--compare", help="Result for the other backend with matching workload")
        for role in (cloud, edge, profile):
            role.add_argument("--layout", required=True, help="Path to the Layout JSON configuration")
            role.add_argument("--model", default="Qwen/Qwen3-0.6B")
            role.add_argument("--revision")
            role.add_argument("--model-id", help="Shared checkpoint identity for local model paths")
            role.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
            role.add_argument("--gpu-memory-utilization", type=float, default=0.9)
        for role in (edge, cloud):
            role.add_argument("--bind", required=True, help="ZeroMQ TCP bind endpoint")
            role.add_argument("--events", help="Write per-unit and device events as JSONL")
        for role in (cloud, profile):
            role.add_argument("--tensor-parallel-size", type=int, default=1)
        cloud.add_argument("--cost-profile", help="Measured costs from the profile command")
        profile.add_argument("--output", required=True, help="Destination cost-table JSON")
        profile.add_argument("--shapes", help="JSONL of {stage, members: [{phase, count, start}]} or plan events")
        profile.add_argument("--warmup", type=int, default=2)
        profile.add_argument("--repeat", type=int, default=5)
        edge.add_argument("--cloud", required=True, help="Cloud TCP endpoint")
        edge.add_argument("--cuts", type=int, nargs="+", required=True,
                          help="Supported prefix depths (counts of completed layers)")
        edge.add_argument("--prefill-chunk", type=int, help="Additional per-chunk token limit")
        return parser

    @staticmethod
    def cmd(args):
        if args.role == "replay":
            from vllm.v1.edge_cloud.replay import replay
            asyncio.run(replay(args))
            return
        from vllm.v1.edge_cloud.executor import SegmentExecutor
        from vllm.v1.edge_cloud.metrics import EventLog
        from vllm.v1.edge_cloud.profile import Costs, calibrate
        from vllm.v1.edge_cloud.protocol import Layout
        from vllm.v1.edge_cloud.transport import checkpoint_key

        layout = Layout.load(args.layout)
        entries = tuple(layout.cuts.index(c) for c in args.cuts) if args.role == "edge" else None
        engine = SegmentExecutor(args.model, layout, entries,
                                 getattr(args, "tensor_parallel_size", 1),
                                 args.dtype, args.revision, args.gpu_memory_utilization)
        try:
            key = checkpoint_key(engine, args.model_id or args.model)
            if args.role == "profile":
                calibrate(engine, key, args)
                return
            with EventLog(args.events) as observe:
                observe("configuration", role=args.role, model=args.model_id or args.model,
                        revision=args.revision, hardware=engine.rpc("hardware"),
                        max_model_len=layout.max_model_len, dtype=str(engine.config.model_config.dtype),
                        tp=engine.tp, layout=layout, memory_fraction=args.gpu_memory_utilization,
                        key=key, graph_keys=sorted(engine.graph_keys))
                if args.role == "cloud":
                    from vllm.v1.edge_cloud.cloud import Cloud
                    estimate = Costs.load(args.cost_profile, engine, key) if args.cost_profile else None
                    Cloud(engine, key, estimate, observe).serve(args.bind)
                else:
                    from vllm.v1.edge_cloud.edge import Edge
                    edge = Edge(engine, key, entries, args.cloud, args.prefill_chunk, observe)
                    asyncio.run(edge.serve(args.bind))
        finally:
            engine.close()


def cmd_init():
    return [EdgeCloudCommand()]
