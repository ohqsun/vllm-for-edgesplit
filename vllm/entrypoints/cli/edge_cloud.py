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
        for role in (cloud, edge):
            role.add_argument("--layout", required=True, help="Path to the Layout JSON configuration")
            role.add_argument("--model", default="Qwen/Qwen3-0.6B")
            role.add_argument("--revision")
            role.add_argument("--model-id", help="Shared checkpoint identity for local model paths")
            role.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
            role.add_argument("--gpu-memory-utilization", type=float, default=0.9)
            role.add_argument("--bind", required=True, help="ZeroMQ TCP bind endpoint")
        cloud.add_argument("--tensor-parallel-size", type=int, default=1)
        edge.add_argument("--cloud", required=True, help="Cloud TCP endpoint")
        edge.add_argument("--cuts", type=int, nargs="+", required=True,
                          help="Supported prefix depths (counts of completed layers)")
        edge.add_argument("--prefill-chunk", type=int, help="Additional per-chunk token limit")
        return parser

    @staticmethod
    def cmd(args):
        from vllm.v1.edge_cloud.executor import SegmentExecutor
        from vllm.v1.edge_cloud.protocol import Layout
        from vllm.v1.edge_cloud.transport import checkpoint_key

        layout = Layout.load(args.layout)
        entries = tuple(layout.cuts.index(c) for c in args.cuts) if args.role == "edge" else None
        engine = SegmentExecutor(args.model, layout, entries,
                                 getattr(args, "tensor_parallel_size", 1),
                                 args.dtype, args.revision, args.gpu_memory_utilization)
        try:
            key = checkpoint_key(engine, args.model_id or args.model)
            if args.role == "cloud":
                from vllm.v1.edge_cloud.cloud import Cloud
                Cloud(engine, key).serve(args.bind)
            else:
                from vllm.v1.edge_cloud.edge import Edge
                edge = Edge(engine, key, entries, args.cloud, args.prefill_chunk)
                asyncio.run(edge.serve(args.bind))
        finally:
            engine.close()


def cmd_init():
    return [EdgeCloudCommand()]
