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
            self.stream = Path(self.path).open("xb")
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
    return {"cloud_gpu_ms": sum(r["gpu_ms"] for r in actions.values()),
            "actions": len(actions), "by_entry": by_entry}
