"""The live run: Instruments' Shader Timeline as Perfetto tracks, per-kernel statistics, and replay-against-live
timing."""

from collections import defaultdict
import json
import re
from statistics import median

_INSTANCE = re.compile(r" \(\d+\)$")
LIVE_PID = 9000


def normalise(name):
    """Kernel name without Instruments' instance number or MLX's `custom_kernel_` prefix."""
    name = _INSTANCE.sub("", name or "")
    return name[len("custom_kernel_"):] if name.startswith("custom_kernel_") else name


def live_report(intervals, output):
    """Write live-perfetto.json; return per-kernel interval statistics."""
    events = [{"ph": "M", "pid": LIVE_PID, "tid": 0, "name": "process_name",
               "args": {"name": "Live run (Instruments Shader Timeline)"}}]
    lanes = []
    stats = defaultdict(list)
    for item in intervals:
        start, end = item["start_ns"], item["start_ns"] + item["duration_ns"]
        name = normalise(item["name"])
        stats[name].append(item["duration_ns"])
        for lane, until in enumerate(lanes):
            if start >= until:
                lanes[lane] = end
                break
        else:
            lanes.append(end)
            lane = len(lanes) - 1
            events.append({"ph": "M", "pid": LIVE_PID, "tid": lane + 1, "name": "thread_name",
                           "args": {"name": f"kernel intervals, lane {lane + 1}"}})
        events.append({"ph": "X", "pid": LIVE_PID, "tid": lane + 1, "cat": "Live kernel", "name": name[:90],
                       "ts": start / 1000, "dur": max(item["duration_ns"], 1) / 1000, "args": {"pc": f"0x{item['pc']:x}"}})
    (output / "live-perfetto.json").write_text(
        json.dumps({"traceEvents": events, "displayTimeUnit": "ns"}, separators=(",", ":")) + "\n")
    return {name: {"intervals": len(values), "median_ns": median(values), "min_ns": min(values), "max_ns": max(values),
                   "total_ns": sum(values)} for name, values in stats.items()}


def calibrate(live, replay_activity):
    """Per kernel in both runs: the replay's active time over the live median interval. Comparable only when the
    capture launched the kernel once."""
    rows = {}
    for replay_name, facts in replay_activity.items():
        key = normalise(replay_name)
        match = next((name for name in live if name == key), None) or \
            next((name for name in live if key and (key in name or name in key)), None)
        if match is None:
            continue
        rows[replay_name] = {
            "live_kernel": match, "live_median_ns": live[match]["median_ns"], "live_intervals": live[match]["intervals"],
            "replay_active_ns": facts["active_ns"],
            "replay_over_live": round(facts["active_ns"] / live[match]["median_ns"], 3) if live[match]["median_ns"] else None,
        }
    return rows
