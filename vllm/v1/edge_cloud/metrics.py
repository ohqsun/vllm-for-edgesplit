# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""JSONL uses host-monotonic nanoseconds and calibrated per-device event times."""

from pathlib import Path

import msgspec


class EventLog:
    def __init__(self, path):
        self.path = path
        self.stream = None

    def __enter__(self):
        if self.path:
            self.stream = Path(self.path).open("xb", buffering=0)
        return self

    def __call__(self, kind, **fields):
        if self.stream is not None:
            self.stream.write(msgspec.json.encode({"kind": kind, **fields}) + b"\n")

    def __exit__(self, *_):
        if self.stream:
            self.stream.close()


def cloud_accounting(events):
    """Join records after a completed trace; charge a shared action once."""
    ready, picked, first, actions = {}, {}, {}, {}
    for row in events:
        if row["kind"] == "ready":
            u = row["unit"]
            ready[u["request"], u["step"]] = row
        elif row["kind"] in ("plan", "completed"):
            a = row["action"]
            aid = (a["cycle"], a["stage"])
            if row["kind"] == "completed":
                if aid in actions:
                    raise ValueError(f"duplicate action completion {aid}")
                actions[aid] = row
            else:
                for u in a["members"][a["inherited"]:]:
                    rid = (u["request"], u["step"])
                    picked[rid] = row["pick_ns"]
                    first[rid] = aid
    by_entry = {}
    for rid, row in ready.items():
        bucket = by_entry.setdefault(row["unit"]["entry"], {
            "queue_ms": [], "ready_to_first_ms": [], "after_pick_ms": [], "pending": 0})
        if rid not in first or first[rid] not in actions:
            bucket["pending"] += 1
            continue
        s = actions[first[rid]]["s_ns"]
        bucket["queue_ms"].append((picked[rid] - row["enq_ns"]) / 1e6)
        bucket["ready_to_first_ms"].append((s - row["ready_ns"]) / 1e6)
        bucket["after_pick_ms"].append((s - picked[rid]) / 1e6)
    by_stage, previous = {}, {}
    for (_, stage), row in sorted(actions.items()):
        a = row["action"]
        bucket = by_stage.setdefault(stage, {"actions": 0, "gpu_ms": 0, "tokens": [],
                                             "between_stages_ms": [], "rank_layout_ms": [],
                                             "rank_graph_staging_ms": []})
        bucket["actions"] += 1
        bucket["gpu_ms"] += row["gpu_ms"]
        bucket["tokens"].append(sum(u.get("count", 1) for u in a["members"]))
        bucket["rank_layout_ms"].append([r["layout_ms"] for r in row.get("ranks", ())])
        bucket["rank_graph_staging_ms"].append(
            [r["graph_staging_ms"] for r in row.get("ranks", ())])
        for index, unit in enumerate(a["members"]):
            rid = (unit["request"], unit["step"])
            if index < a["inherited"] and rid in previous:
                bucket["between_stages_ms"].append((row["s_ns"] - previous[rid]) / 1e6)
            previous[rid] = row.get("f_ns", row["s_ns"] + row["gpu_ms"] * 1e6)
    return {"cloud_gpu_ms": sum(r["gpu_ms"] for r in actions.values()),
            "actions": len(actions), "by_entry": by_entry, "by_stage": by_stage}
