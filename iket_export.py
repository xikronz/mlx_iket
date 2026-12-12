#!/usr/bin/env python3
"""Turn iket_decode's output into a per-core Perfetto timeline and a summary."""

from collections import Counter, defaultdict
import json
from pathlib import Path

try:
    import numpy as np
except ImportError:  # only the all-groups tracks need numpy
    np = None

UNKNOWN = 0xFFFFFFFF
MAX_SPANS_PER_TRACK = 4000
MAX_COUNTER_POINTS = 600
CLOCK_NOTE = (
    "Times are the replay's own timestamps (nanoseconds). The instruction trace carries one timestamp per window "
    "of 128 GPU clock cycles; inside a window the order of retired instructions is known, their exact cycles are not. "
    "A window that retired instructions counts as retiring for its whole length; the rest of a group's lifetime is "
    "'nothing retired', charged to the instruction that retired next."
)
EVENTS_NOTE = (
    "Groups are timed from the raw trace's events: each advance of a group's program counter sits in the window it "
    "was reported in, and a stretch with nothing retired carries the reason of the event before it."
)
XCODE_TIMES_NOTE = (
    "{count} of {total} sampled groups are timed by Xcode's history ({why}). It draws the instructions that follow a "
    "stall at the start of the stall, so for these groups a stall is charged a few instructions late and has no reason."
)
TABLE = [("core", "<u4"), ("group", "<u4"), ("begin", "<u8"), ("end", "<u8"), ("pc", "<u8"), ("instructions", "<u4"),
         ("valid", "<u4"), ("tg_x", "<u4"), ("tg_y", "<u4"), ("tg_z", "<u4"), ("simdgroup", "<u4"), ("dispatch", "<u4")]


def short(name, limit=60):
    name = name or "?"
    return name if len(name) <= limit else name[: limit - 1] + "…"


class Binaries:
    """Instruction facts from the debug tables. A range's locations run from the kernel line to the innermost
    inlined function; `where` returns both ends."""

    def __init__(self, raw):
        self.raw = raw
        self._cache = {}

    def where(self, binary, instruction):
        key = (binary, instruction)
        if key not in self._cache:
            entry = self.raw.get(str(binary), {})
            facts = entry.get("instructions", {}).get(str(instruction), {})
            ranges, locations = entry.get("ranges") or [], entry.get("locations") or []
            index = facts.get("range")
            chain = []
            if isinstance(index, int) and index < len(ranges):
                start, length = ranges[index][3], ranges[index][4] if entry.get("inline_chains") else 1
                if start + max(length, 1) <= len(locations):
                    chain = locations[start:start + max(length, 1)]
            inner, outer = (chain[-1], chain[0]) if chain else (None, None)
            lineless = bool(inner) and inner[2] == 0
            if lineless:  # line 0 is compiler-generated: use the nearest enclosing line
                inner = next((location for location in reversed(chain) if location[2] > 0), inner)
            self._cache[key] = {
                "lineless": lineless and inner[2] > 0, "info": facts.get("info"),
                "function": inner[1] if inner else None, "file": inner[0] if inner else None,
                "line": inner[2] if inner else None, "column": inner[3] if inner else None,
                "kernel": outer[1] if outer else None, "kernel_line": outer[2] if outer else None,
                "inline_depth": len(chain) - 1 if chain else 0,
                "address": facts.get("address"), "matrix": bool(facts.get("accelerator")),
            }
        return self._cache[key]

    def label(self, binary, instruction):
        if binary is None or instruction is None:
            return "?"
        d = self.where(binary, instruction)
        if d["line"] is None:
            return f"0x{d['address']:x}" if d["address"] is not None else f"instruction {instruction}"
        text = f"{short(d['function'], 48)}:{d['line']}" + (" (line-less code inside)" if d["lineless"] else "")
        if d["inline_depth"]:
            text += f" ← kernel line {d['kernel_line']}"
        return text

    def keys(self, binary, instruction):
        """Summary-table keys: by line, by function, by kernel line."""
        d = self.where(binary, instruction)
        if d["line"] is None:
            address = self.label(binary, instruction)
            return (None, address, None), "(no debug information)", None
        line = d["line"] if d["line"] else "compiler-generated code (no line)"
        if d["lineless"]:
            line = f"{d['line']} (line-less code inside)"
        return (d["function"], line, d["kernel_line"] if d["inline_depth"] else None), d["function"], d["kernel_line"]


def read_groups(directory):
    with (directory / "groups.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def group_name(group, labels):
    """The group's shader: its outermost named function, else its entry PC."""
    for start, end, depth, label in group["spans"]:
        facts = labels[label]
        if depth == 0 and facts["kind"] == "function":
            name = facts.get("name") or ""
            if name and name not in ("Binary", "(no debug information)"):
                return name
            break
    return f"shader@0x{group['pc']:x}"


def span_label(facts):
    if facts["kind"] == "loop":
        return (f"loop ×{facts['loop_count']} [instructions {facts['instruction_begin']}..{facts['instruction_end']}]",
                {k: facts[k] for k in ("loop_count", "instruction_begin", "instruction_end")})
    args = {k: facts[k] for k in ("line", "column", "inlined") if k in facts}
    args["file"] = (facts.get("file") or "").rsplit("/", 1)[-1]
    return short(facts.get("name"), 90), args


def cause_text(cause, events):
    """A blocked stretch's reason in words; None without raw events."""
    if cause is None or not events.get("reasons"):
        return None
    if cause >= len(events["reasons"]):
        return "before the first instruction"
    if cause in events.get("deactivating_reasons", ()):
        return f"descheduled: {events['reasons'][cause]}"
    return "scheduled, retiring nothing"


def lane_spans(group, binaries, limit, events):
    """Retirement-lane spans (start, end, kind, label, args), merged to at most `limit`."""
    out = []

    def add(start, end, kind, label, args):
        last = out[-1] if out else None
        if last and last[2] == kind and last[3] == label and last[1] == start:
            last[1] = end
            for key, value in args.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    last[4][key] = last[4].get(key, 0) + value
        else:
            out.append([start, end, kind, label, dict(args)])

    for start, end, retire, instructions, windows, top_binary, top_instruction, next_binary, next_instruction, *rest in group["lane"]:
        retire = min(retire, end - start)
        if retire > 0:
            add(start, start + retire, "retire", binaries.label(top_binary, top_instruction),
                {"instructions": instructions, "windows": windows})
        if end - start - retire > 0:
            label = binaries.label(next_binary, next_instruction) if next_instruction is not None else "group ending"
            matrix = next_instruction is not None and binaries.where(next_binary, next_instruction)["matrix"]
            cause = cause_text(rest[0] if rest else None, events)
            add(start + retire, end, "blocked", f"{cause or 'nothing retired'}; next: {label}", {"next_is_matrix_unit": matrix})
    if len(out) > limit:  # over the limit: equal time buckets
        begin, end = out[0][0], out[-1][1]
        buckets = max(limit // 2, 1)
        width = (end - begin) / buckets
        retire, blocked = [0.0] * buckets, [0.0] * buckets
        top = [(0.0, "")] * buckets
        waiting = [(0.0, "")] * buckets
        counts = [[0, 0] for _ in range(buckets)]
        for start, stop, kind, label, args in out:
            first, last = min(int((start - begin) / width), buckets - 1), min(int((stop - 1 - begin) / width), buckets - 1)
            counts[first][0] += args.get("instructions", 0)
            counts[first][1] += args.get("windows", 0)
            for b in range(first, last + 1):
                share = min(stop, begin + (b + 1) * width) - max(start, begin + b * width)
                if share <= 0:
                    continue
                if kind == "retire":
                    retire[b] += share
                    top[b] = max(top[b], (share, label))
                else:
                    blocked[b] += share
                    waiting[b] = max(waiting[b], (share, label))
        out = []
        for b in range(buckets):
            start = begin + b * width
            if retire[b] > 0:
                out.append([start, start + retire[b], "retire", top[b][1], {"instructions": counts[b][0], "windows": counts[b][1],
                                                                              "averaged_over_ns": round(width)}])
            if blocked[b] > 0:
                out.append([start + retire[b], start + retire[b] + blocked[b], "blocked", waiting[b][1], {"averaged_over_ns": round(width)}])
    return out


def progressing(groups, grid):
    """Per bin of `grid`: retirement time and lifetime of one core's sampled groups."""
    retire, alive = np.zeros(len(grid) - 1), np.zeros(len(grid) - 1)
    width = np.diff(grid)
    for group in groups:
        lane = np.array([row[:3] for row in group["lane"]], dtype=np.float64).reshape(-1, 3)
        if not len(lane):
            continue
        # cumulative retirement along the lane, read at the bin edges
        edges = np.concatenate((lane[:1, 0], lane[:, 1]))
        cumulative = np.concatenate(([0.0], np.cumsum(lane[:, 2])))
        retire += np.diff(np.interp(grid, edges, cumulative))
        alive += np.clip(np.minimum(grid[1:], group["end"]) - np.maximum(grid[:-1], group["begin"]), 0, width)
    return retire, alive


def occupancy(directory, names, events, report, application, sampled):
    """Per-core shader spans, groups in flight and progressing, replay idle gaps and threadgroup facts, from the
    all-groups table. `application`: entry PCs of application shaders. `sampled`: core -> decoded groups."""
    path = directory / "cliques.bin"
    if np is None or not path.is_file():
        report["occupancy"] = "unavailable (needs numpy and the decoder's group table)"
        return
    table = np.fromfile(path, dtype=np.dtype(TABLE))
    table = table[table["valid"] == 1]
    if not len(table):
        report["occupancy"] = "the group table is empty"
        return
    cores = {}
    for core in np.unique(table["core"]):
        rows = table[table["core"] == core]
        pid = int(core) + 1
        first, last = int(rows["begin"].min()), int(rows["end"].max())
        for track, pc in enumerate(np.unique(rows["pc"])):
            mine = rows[rows["pc"] == pc]
            order = np.argsort(mine["begin"], kind="stable")
            begins, ends = mine["begin"][order].astype(np.int64), np.maximum.accumulate(mine["end"][order].astype(np.int64))
            gap = 256  # ns; closer groups of one shader merge into a span
            while True:
                breaks = np.flatnonzero(begins[1:] > ends[:-1] + gap) + 1
                if len(breaks) < MAX_SPANS_PER_TRACK:
                    break
                gap *= 4
            starts = np.concatenate(([0], breaks))
            stops = np.concatenate((breaks, [len(begins)]))
            name = names.get(int(pc), f"shader@0x{int(pc):x}")
            if int(pc) not in application:
                name = f"[replay / driver helper] {name}"
            tid = 100 + track
            events.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name",
                           "args": {"name": f"all groups: {short(name, 70)}"}})
            for a, b in zip(starts, stops):
                s, e = int(begins[a]), int(ends[b - 1])
                events.append({"ph": "X", "pid": pid, "tid": tid, "cat": "Shader", "name": short(name, 70),
                               "ts": s / 1000, "dur": max(e - s, 1) / 1000,
                               "args": {"simd_groups": int(b - a), "entry_pc": f"0x{int(pc):x}", "merge_gap_ns": gap}})
        edges = np.concatenate((rows["begin"].astype(np.int64), rows["end"].astype(np.int64)))
        steps = np.concatenate((np.ones(len(rows), np.int64), -np.ones(len(rows), np.int64)))
        order = np.argsort(edges, kind="stable")
        edges, level = edges[order], np.cumsum(steps[order])
        widths = np.diff(edges)
        busy = int(widths[level[:-1] > 0].sum())
        area = float((widths * level[:-1]).sum())
        bins = min(MAX_COUNTER_POINTS, max(len(edges) // 2, 1))
        grid = np.linspace(first, last, bins + 1)
        cumulative = np.concatenate(([0.0], np.cumsum(widths * level[:-1])))
        mean = np.diff(np.interp(grid, edges, cumulative)) / np.maximum(np.diff(grid), 1e-9)
        for x, value in zip(grid[:-1], mean):
            events.append({"ph": "C", "pid": pid, "name": "SIMD groups in flight", "ts": float(x) / 1000,
                           "args": {"groups": round(float(value), 3)}})
        events.append({"ph": "C", "pid": pid, "name": "SIMD groups in flight", "ts": last / 1000, "args": {"groups": 0}})
        entry = {"groups": int(len(rows)), "first_ns": first, "last_ns": last,
                 "busy_fraction": round(busy / max(last - first, 1), 4),
                 "mean_groups_in_flight": round(area / max(last - first, 1), 3)}
        mine = sampled.get(int(core)) or []
        if mine:  # scale the sampled groups' retiring share to all groups in flight
            retire, alive = progressing(mine, grid)
            share = np.divide(retire, alive, out=np.zeros_like(retire), where=alive > 0)
            estimate = mean * share
            for x, value, known in zip(grid[:-1], estimate, alive > 0):
                if known:
                    events.append({"ph": "C", "pid": pid, "name": "SIMD groups progressing (estimate from sampled groups)",
                                   "ts": float(x) / 1000, "args": {"groups": round(float(value), 3)}})
            covered = float(np.diff(grid)[alive > 0].sum())
            entry["mean_groups_progressing_estimate"] = round(float((estimate * np.diff(grid)).sum() / covered), 3) if covered else None
            entry["progressing_estimate_coverage"] = round(covered / max(last - first, 1), 3)
            entry["sampled_groups"] = len(mine)
        cores[int(core)] = entry
    span = (int(table["begin"].min()), int(table["end"].max()))
    # Time with no application group in flight. A replay adds dispatches and waits, so these are not
    # the live run's gaps.
    app = table[np.isin(table["pc"], np.array(sorted(application), dtype=np.uint64))] if application else table
    idle = {"note": "no application SIMD group in flight on any core; a replay inserts its own dispatches and waits, "
                    "so these are not the live run's gaps between kernels"}
    if len(app):
        order = np.argsort(app["begin"], kind="stable")
        begins, ends = app["begin"][order].astype(np.int64), np.maximum.accumulate(app["end"][order].astype(np.int64))
        gaps = begins[1:] - ends[:-1]
        where = np.flatnonzero(gaps > 0)
        largest = where[np.argsort(-gaps[where])][:10]
        idle.update(span_ns=int(ends[-1] - begins[0]), idle_ns=int(gaps[where].sum()), gaps=int(len(where)),
                    largest=[{"start_ns": int(ends[i]), "duration_ns": int(gaps[i])} for i in largest])
    helpers = table[~np.isin(table["pc"], np.array(sorted(application), dtype=np.uint64))] if application else table[:0]
    idle["replay_or_driver_helper_groups"] = int(len(helpers))
    report["replay_idle"] = idle
    activity = {}
    for pc in np.unique(table["pc"]):  # time with any of the shader's groups in flight
        mine = table[table["pc"] == pc]
        order = np.argsort(mine["begin"], kind="stable")
        begins, ends = mine["begin"][order].astype(np.int64), np.maximum.accumulate(mine["end"][order].astype(np.int64))
        starts = np.concatenate(([True], begins[1:] > ends[:-1]))
        run_begin = begins[starts]
        run_end = np.concatenate((ends[:-1][starts[1:]], ends[-1:]))
        name = names.get(int(pc), f"shader@0x{int(pc):x}")
        entry = {"entry_pc": f"0x{int(pc):x}", "application_shader": int(pc) in application or not application,
                 "groups": int(len(mine)), "first_ns": int(begins[0]),
                 "last_ns": int(ends[-1]), "active_ns": int((run_end - run_begin).sum()),
                 "cores": int(len(np.unique(mine["core"])))}
        placed = mine[mine["simdgroup"] != UNKNOWN]
        if len(placed):  # threadgroup: the simdgroups sharing a position
            keys = np.stack([placed["dispatch"], placed["tg_x"], placed["tg_y"], placed["tg_z"]], axis=1)
            _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            inverse = inverse.reshape(-1)
            order = np.argsort(inverse, kind="stable")
            edges = np.concatenate(([0], np.cumsum(counts)))[:-1]
            begins, ends = placed["begin"][order].astype(np.int64), placed["end"][order].astype(np.int64)
            first_begin, last_begin = np.minimum.reduceat(begins, edges), np.maximum.reduceat(begins, edges)
            first_end, last_end = np.minimum.reduceat(ends, edges), np.maximum.reduceat(ends, edges)
            entry["threadgroups"] = {
                "count": int(len(counts)), "dispatches": int(len(np.unique(placed["dispatch"]))),
                "simdgroups_per_threadgroup": {str(int(k)): int(v) for k, v in zip(*np.unique(counts, return_counts=True))},
                "grid": [int(placed["tg_x"].max()) + 1, int(placed["tg_y"].max()) + 1, int(placed["tg_z"].max()) + 1],
                "lifetime_ns_median": int(np.median(last_end - first_begin)),
                "start_skew_ns_median": int(np.median(last_begin - first_begin)),
                "end_skew_ns_median": int(np.median(last_end - first_end)),
            }
        activity[name] = entry
    report["shader_activity"] = activity
    report["occupancy"] = {
        "groups": int(len(table)), "cores": len(cores), "span_ns": span[1] - span[0],
        "busy_fraction_mean": round(float(np.mean([c["busy_fraction"] for c in cores.values()])), 4),
        "busy_fraction_min": min(c["busy_fraction"] for c in cores.values()),
        "busy_fraction_max": max(c["busy_fraction"] for c in cores.values()),
        "note": "busy_fraction: share of a core's own first-to-last span with at least one SIMD group in flight",
        "per_core": cores,
    }


def counter_tracks(directory, events, report):
    """The replay's GPU-wide counter series as Perfetto counters. Unnamed ones keep their hashed names."""
    path = directory / "counters.json"
    counters = json.loads(path.read_text()) if path.is_file() else {}
    if not counters:
        report["counters"] = "the replay carries no counter series"
        return
    pid = 8000
    events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_name", "args": {"name": "GPU-wide counters (replay)"}})
    events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_sort_index", "args": {"sort_index": -1}})
    summary = {}
    for name in sorted(counters, key=lambda n: (len(n) == 64 and all(c in "0123456789ABCDEF" for c in n), n)):
        series = counters[name]
        times, values = series["timestamps"], series["values"]
        if not any(values):
            continue
        hashed = len(name) == 64 and all(c in "0123456789ABCDEF" for c in name)
        label = f"unnamed hardware counter {name[:12]}…" if hashed else name
        for t, v in zip(times, values):
            events.append({"ph": "C", "pid": pid, "name": label, "ts": t / 1000, "args": {"value": v}})
        summary[name] = {"samples": len(values), "total": sum(values), "max": max(values),
                         "sample_period_ns": (times[-1] - times[0]) / max(len(times) - 1, 1) if len(times) > 1 else None}
    report["counters"] = {"note": "GPU-wide, per sample period; Xcode does not name the hashed ones and does not "
                                  "populate limiter counters (cache, TLB, DRAM) in a replay", "series": summary}


def export(directory, output, *, replay=None, max_spans=400):
    """Write iket-perfetto.json, summary.json and summary.txt."""
    directory, output = Path(directory), Path(output)
    trace_facts = json.loads((directory / "trace.json").read_text())
    binaries = Binaries(json.loads((directory / "binaries.json").read_text()))
    labels = json.loads((directory / "labels.json").read_text())
    events, names = [], {}
    shaders = defaultdict(lambda: {
        "groups": 0, "lifetime": [], "retire": 0.0, "blocked": 0.0, "instructions": 0, "matrix_instructions": 0,
        "blocked_matrix": 0.0, "windows": 0, "by_line": defaultdict(float), "by_function": defaultdict(float),
        "by_kernel_line": defaultdict(float), "blocked_by_line": defaultdict(float), "blocked_by_function": defaultdict(float),
        "threadgroups": set(), "coarse": 0, "wrong_binary": 0, "markers": defaultdict(list),
        "by_cause": defaultdict(lambda: [0, 0.0]), "sites": defaultdict(lambda: [0, 0.0]), "advances": Counter(), "timed": 0})
    trace_events = trace_facts.get("events") or {}
    seen_cores = set()
    groups = sorted(read_groups(directory), key=lambda g: (g["core"], g.get("dispatch", UNKNOWN),
                                                           g.get("threadgroup") or [UNKNOWN] * 3,
                                                           g.get("simdgroup", UNKNOWN), g["group"]))
    several_dispatches = (trace_facts.get("threadgroups") or {}).get("dispatches", 1) > 1
    for exported, group in enumerate(groups):
        name = group_name(group, labels)
        names.setdefault(group["pc"], name)
        lifetime = group["end"] - group["begin"]
        s = shaders[name]
        s["groups"] += 1
        s["lifetime"].append(lifetime)
        s["retire"] += group["retire_ns"]
        s["blocked"] += lifetime - group["retire_ns"]
        s["windows"] += group["windows"]
        s["coarse"] += not group["lane_exact"]
        s["wrong_binary"] += not group.get("entry_matches_binary", True)
        s["blocked_by_line"][(None, "(after the last instruction)", None)] += group["blocked_after_last_ns"]
        s["timed"] += bool(group.get("times_from_raw_events"))
        for cause, last_binary, last_instruction, next_binary, next_instruction, count, ns in group.get("stalls", ()):
            text = cause_text(cause, trace_events)
            before = binaries.label(last_binary, last_instruction) if last_instruction is not None else "(group start)"
            for table, key in ((s["by_cause"], text), (s["sites"], (text, before, binaries.label(next_binary, next_instruction)))):
                table[key][0] += count
                table[key][1] += ns
        s["advances"].update(dict(zip(trace_events.get("reasons", ()), group.get("advances_by_reason", ()))))
        for binary, rows in group["instructions"].items():
            for instruction, hits, retire, blocked in rows:
                where = binaries.where(int(binary), instruction)
                by_line, by_function, kernel_line = binaries.keys(int(binary), instruction)
                s["instructions"] += hits
                s["matrix_instructions"] += hits if where["matrix"] else 0
                s["by_line"][by_line] += retire
                s["by_function"][by_function] += retire
                s["by_kernel_line"][kernel_line] += retire
                if blocked:
                    s["blocked_by_line"][by_line] += blocked
                    s["blocked_by_function"][by_function] += blocked
                    s["blocked_matrix"] += blocked if where["matrix"] else 0

        core, index = group["core"], group["group"]
        pid = core + 1
        if core not in seen_cores:
            seen_cores.add(core)
            events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_name", "args": {"name": f"GPU core {core}"}})
            events.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_sort_index", "args": {"sort_index": core}})
        base = 1000 + 4 * exported
        place = {}
        if "threadgroup" in group:
            s["threadgroups"].add((group["dispatch"], *group["threadgroup"]))
            place = {"dispatch": group["dispatch"], "threadgroup": group["threadgroup"],
                     "threadgroup_size": group["threadgroup_size"], "simdgroup": group["simdgroup"]}
            title = (f"{'dispatch %d · ' % group['dispatch'] if several_dispatches else ''}"
                     f"threadgroup ({', '.join(map(str, group['threadgroup']))}) · simdgroup {group['simdgroup']} · "
                     f"group {index}")
        else:
            title = f"group {index} (threadgroup unknown)"
        # the entry function spans the whole group: not a marker
        marker_spans = [span for span in group["spans"] if span[2] > 0 and labels[span[3]].get("marker")]
        for start, end, _, label in marker_spans:
            s["markers"][labels[label]["name"]].append(end - start)
        for offset, lane in ((0, "code"), (1, "retirement")) + (((2, "markers"),) if marker_spans else ()):
            events.append({"ph": "M", "pid": pid, "tid": base + offset, "name": "thread_name", "args": {"name": f"{title} / {lane}"}})
            events.append({"ph": "M", "pid": pid, "tid": base + offset, "name": "thread_sort_index", "args": {"sort_index": base + offset}})
        events.append({"ph": "X", "pid": pid, "tid": base, "cat": "Group", "name": short(name, 70),
                       "ts": group["begin"] / 1000, "dur": max(lifetime, 1) / 1000,
                       "args": {"gpu_core": core, "simd_group": index, **place, "instructions": group["instructions_retired"],
                                "retire_ns": group["retire_ns"], "nothing_retired_ns": lifetime - group["retire_ns"],
                                "spans_in_xcode_tree": group["spans_total"]}})
        spans = group["spans"]
        if len(spans) > max_spans:  # outer nesting levels first, then the longest of the next
            per_depth = Counter(span[2] for span in spans)
            kept, cut = 0, 0
            while kept + per_depth.get(cut, 0) <= max_spans and cut <= max(per_depth):
                kept += per_depth.get(cut, 0)
                cut += 1
            edge = sorted((span for span in spans if span[2] == cut), key=lambda span: span[0] - span[1])[:max_spans - kept]
            spans = sorted([span for span in spans if span[2] < cut] + edge, key=lambda span: (span[0], span[2], -span[1]))
        for start, end, _, label in spans:
            start, end = max(start, group["begin"]), min(end, group["end"])
            if end >= start:
                text, args = span_label(labels[label])
                events.append({"ph": "X", "pid": pid, "tid": base, "cat": "Code", "name": text, "ts": start / 1000,
                               "dur": max(end - start, 1) / 1000, "args": args})
        for start, end, _, label in marker_spans:  # all marker spans
            text, args = span_label(labels[label])
            events.append({"ph": "X", "pid": pid, "tid": base + 2, "cat": "Marker", "name": text, "ts": start / 1000,
                           "dur": max(end - start, 1) / 1000, "args": args})
        for start, end, kind, label, args in lane_spans(group, binaries, max_spans, trace_events):
            events.append({"ph": "X", "pid": pid, "tid": base + 1,
                           "cat": "Nothing retired" if kind == "blocked" else "Retiring", "name": label,
                           "ts": start / 1000, "dur": max(end - start, 1) / 1000, "args": args})
    if not groups:
        raise RuntimeError(f"No decoded SIMD groups in {directory}.")

    report = {"clock": CLOCK_NOTE, "replay": replay or {}, "decoded": {
        k: trace_facts.get(k) for k in ("timestamp_begin", "timestamp_end", "gpu_time", "profiled_state",
                                        "consistent_state_achieved", "groups_total", "groups_exported", "groups_failed",
                                        "cores_with_groups", "cores_with_decoded_groups", "groups_decoded_against_another_binary",
                                        "threadgroups", "lane_segments", "groups_with_coarsened_lane", "max_spans",
                                        "groups_with_pruned_spans", "events")}}
    for core in range(len(trace_facts.get("cores", []))):
        if core not in seen_cores:
            events.append({"ph": "M", "pid": core + 1, "tid": 0, "name": "process_name", "args": {"name": f"GPU core {core}"}})
            events.append({"ph": "M", "pid": core + 1, "tid": 0, "name": "process_sort_index", "args": {"sort_index": core}})
    application = {int(pc, 16) for pc in (trace_facts.get("groups_per_shader_pc") or {})}
    by_core = defaultdict(list)
    for group in groups:
        by_core[group["core"]].append(group)
    occupancy(directory, names, events, report, application, by_core)
    counter_tracks(directory, events, report)

    report["shaders"] = {}
    lines = [CLOCK_NOTE]
    timed, untimed = trace_events.get("groups_timed_from_raw_events", 0), trace_events.get("groups_timed_by_xcode", len(groups))
    if timed:
        lines.append(EVENTS_NOTE)
    if untimed:
        why = trace_events.get("problem") or "their raw events did not line up with Xcode's instruction trace"
        lines.append(XCODE_TIMES_NOTE.format(count=untimed, total=timed + untimed, why=why))
    report["event_times"] = lines[1:]
    lines.append("")
    if replay and replay.get("execution"):
        lines += [f"Replay: {replay['execution']} execution, GPU state {replay.get('gpu_state', '?')}", ""]
    threadgroup_facts = trace_facts.get("threadgroups") or {}
    if threadgroup_facts.get("from_xcode"):
        lines += [f"Threadgroups: {threadgroup_facts['count']:,} in {threadgroup_facts.get('dispatches', 1)} dispatches "
                  f"(size {', '.join(threadgroup_facts['sizes'])}); position and simdgroup index of every group from "
                  f"Xcode's compute-position records.", ""]
    else:
        lines += [f"Threadgroups: not available ({threadgroup_facts.get('problem') or 'no group table'}).", ""]
    total_cores = len(trace_facts.get("cores", []))
    if "cores_with_groups" in trace_facts:
        missing = [c["core"] for c in trace_facts["cores"] if not c["groups"]]
        undecoded = [c["core"] for c in trace_facts["cores"] if c["groups"] and c.get("sampled") and not c.get("decoded")]
        lines += [f"Coverage: {trace_facts['cores_with_groups']} of {total_cores} GPU cores have traced SIMD groups"
                  + (f" (none on cores {', '.join(map(str, missing))})" if missing else "")
                  + f"; sampled groups decoded on {trace_facts['cores_with_decoded_groups']} cores"
                  + (f" (failed on cores {', '.join(map(str, undecoded))})" if undecoded else "") + "."]
        wrong = trace_facts.get("groups_decoded_against_another_binary", 0)
        lines += [f"Debug tables: {wrong} of {trace_facts['groups_exported']} sampled groups did not start at their shader's entry "
                  f"address{'; their source lines are not reliable and are marked' if wrong else ''}.", ""]
    if isinstance(report.get("occupancy"), dict):
        o = report["occupancy"]
        lines += [f"All traced SIMD groups: {o['groups']:,} on {o['cores']} cores over {o['span_ns'] / 1e6:.3f} ms; "
                  f"cores busy {o['busy_fraction_mean']:.1%} of their span (min {o['busy_fraction_min']:.1%}, "
                  f"max {o['busy_fraction_max']:.1%})."]
        flight = [c["mean_groups_in_flight"] for c in o["per_core"].values()]
        moving = [c["mean_groups_progressing_estimate"] for c in o["per_core"].values() if c.get("mean_groups_progressing_estimate") is not None]
        if moving:
            lines += [f"Per core, on average {sum(flight) / len(flight):.1f} SIMD groups are in flight and an estimated "
                      f"{sum(moving) / len(moving):.1f} of them are retiring instructions (estimate from the sampled groups of "
                      f"{len(moving)} cores)."]
        idle = report.get("replay_idle") or {}
        if idle.get("gaps") is not None:
            lines += [f"Replay artefacts: {idle['idle_ns'] / 1e6:.3f} ms in {idle['gaps']} stretches with no application group in "
                      f"flight (largest {max((g['duration_ns'] for g in idle['largest']), default=0) / 1e6:.3f} ms), and "
                      f"{idle['replay_or_driver_helper_groups']:,} groups of the replay's or driver's own shaders. A replay inserts "
                      f"dispatches and waits between the captured commands: read gaps between kernels from the live run, not from here."]
        lines.append("")

    def rows(table, lifetime, kind):
        out = []
        for key, value in sorted(table.items(), key=lambda item: -item[1])[:25]:
            if value <= 0:
                continue
            if kind == "line":
                function, line, kernel_line = key
                out.append({"function": function, "line": line, "kernel_line": kernel_line, "ns": round(value, 1),
                            "share_of_lifetime": round(value / lifetime, 4)})
            else:
                out.append({kind: key, "ns": round(value, 1), "share_of_lifetime": round(value / lifetime, 4)})
        return out

    def line_text(row):
        where = f"{short(row['function'], 56)}:{row['line']}" if row["function"] else str(row["line"])
        return where + (f"  ← kernel line {row['kernel_line']}" if row.get("kernel_line") is not None else "")

    for name, s in sorted(shaders.items(), key=lambda item: -sum(item[1]["lifetime"])):
        lifetime = sum(s["lifetime"]) or 1
        ordered = sorted(s["lifetime"])
        activity = (report.get("shader_activity") or {}).get(name, {})
        entry = {
            "sampled_groups": s["groups"], "sampled_threadgroups": len(s["threadgroups"]),
            "groups_with_coarsened_lane": s["coarse"], "groups_decoded_against_another_binary": s["wrong_binary"],
            "lifetime_ns_total": lifetime,
            "lifetime_ns_median": ordered[len(ordered) // 2], "lifetime_ns_min": ordered[0], "lifetime_ns_max": ordered[-1],
            "retiring_fraction": round(s["retire"] / lifetime, 4),
            "nothing_retired_fraction": round(s["blocked"] / lifetime, 4),
            "nothing_retired_before_matrix_unit_instruction_fraction": round(s["blocked_matrix"] / lifetime, 4),
            "instructions": s["instructions"], "matrix_unit_instructions": s["matrix_instructions"], "windows": s["windows"],
            "instructions_per_window_mean": round(s["instructions"] / s["windows"], 2) if s["windows"] else None,
            "threadgroups": activity.get("threadgroups"),
            "markers": {marker: {"spans": len(v), "total_ns": sum(v), "median_ns": sorted(v)[len(v) // 2], "min_ns": min(v),
                                 "max_ns": max(v), "share_of_lifetime": round(sum(v) / lifetime, 4)}
                        for marker, v in sorted(s["markers"].items(), key=lambda item: -sum(item[1]))},
            "retirement_time_by_function": rows(s["by_function"], lifetime, "function"),
            "retirement_time_by_line": rows(s["by_line"], lifetime, "line"),
            "retirement_time_by_kernel_line": rows(s["by_kernel_line"], lifetime, "kernel_line"),
            "nothing_retired_before_function": rows(s["blocked_by_function"], lifetime, "function"),
            "nothing_retired_before_line": rows(s["blocked_by_line"], lifetime, "line"),
            "groups_timed_from_raw_events": s["timed"],
            "advances_by_reason": {reason: count for reason, count in s["advances"].items() if count},
            "nothing_retired_by_reason": [
                {"reason": reason, "stretches": count, "ns": round(ns, 1), "share_of_lifetime": round(ns / lifetime, 4)}
                for reason, (count, ns) in sorted(s["by_cause"].items(), key=lambda item: -item[1][1])],
            "nothing_retired_sites": [
                {"reason": reason, "after": before, "before": after, "stretches": count, "ns": round(ns, 1),
                 "share_of_lifetime": round(ns / lifetime, 4)}
                for (reason, before, after), (count, ns) in sorted(s["sites"].items(), key=lambda item: -item[1][1])[:25]],
        }
        report["shaders"][name] = entry
        lines += [f"== {name}",
                  f"   {s['groups']} sampled SIMD groups in {len(s['threadgroups'])} threadgroups; lifetime median "
                  f"{entry['lifetime_ns_median']:,} ns (min {entry['lifetime_ns_min']:,}, max {entry['lifetime_ns_max']:,})"]
        if s["wrong_binary"]:
            lines += [f"   WARNING: {s['wrong_binary']} of these groups did not start at the shader's entry address; lines below may come "
                      f"from another shader's debug table"]
        if entry["threadgroups"]:
            t = entry["threadgroups"]
            per = ", ".join(f"{count} with {size}" for size, count in t["simdgroups_per_threadgroup"].items())
            lines += [f"   all {t['count']:,} threadgroups in {t['dispatches']} dispatches (grid {' × '.join(map(str, t['grid']))}; "
                      f"simdgroups per threadgroup: {per}): "
                      f"lifetime median {t['lifetime_ns_median']:,} ns, simdgroups start within {t['start_skew_ns_median']:,} ns "
                      f"and end within {t['end_skew_ns_median']:,} ns of each other (medians)"]
        lines += [f"   retiring {entry['retiring_fraction']:.1%} of group lifetime, nothing retired {entry['nothing_retired_fraction']:.1%} "
                  f"({entry['nothing_retired_before_matrix_unit_instruction_fraction']:.1%} in front of a matrix-unit instruction); "
                  f"{entry['instructions_per_window_mean']} instructions per window; "
                  f"{s['matrix_instructions']:,} of {s['instructions']:,} instructions are matrix-unit ones",
                  ]
        if entry["markers"]:
            lines += ["   markers (spans, median ns, min..max ns, share of group lifetime):"]
            lines += [f"     {short(marker, 60):60s} {m['spans']:7d} {m['median_ns']:9,} {m['min_ns']:,}..{m['max_ns']:,}  {m['share_of_lifetime']:6.1%}"
                      for marker, m in entry["markers"].items()]
        lines += ["   retirement time by function (innermost inlined function):"]
        lines += [f"     {row['share_of_lifetime']:6.1%}  {short(row['function'], 90)}" for row in entry["retirement_time_by_function"][:10]]
        lines += ["   retirement time by line:"]
        lines += [f"     {row['share_of_lifetime']:6.1%}  {line_text(row)}" for row in entry["retirement_time_by_line"][:12]]
        lines += ["   nothing retired, by the function of the instruction that retired next:"]
        lines += [f"     {row['share_of_lifetime']:6.1%}  {short(row['function'], 90)}" for row in entry["nothing_retired_before_function"][:10]]
        lines += ["   nothing retired, by the line of the instruction that retired next:"]
        lines += [f"     {row['share_of_lifetime']:6.1%}  {line_text(row)}" for row in entry["nothing_retired_before_line"][:12]]
        if entry["nothing_retired_by_reason"]:
            lines += [f"   nothing retired, by the reason of the event before ({s['timed']} of {s['groups']} groups timed from raw events):"]
            lines += [f"     {row['share_of_lifetime']:6.1%}  {row['reason']}  ({row['stretches']:,} stretches)"
                      for row in entry["nothing_retired_by_reason"]]
            lines += ["   nothing retired, by site (reason: last instruction retired → first retired after):"]
            lines += [f"     {row['share_of_lifetime']:6.1%}  {row['reason']}: {short(row['after'], 60)} → {short(row['before'], 60)}  "
                      f"({row['stretches']:,})" for row in entry["nothing_retired_sites"][:12]]
        lines.append("")
    report["groups_exported"] = len(groups)
    report["cores_with_sampled_groups"] = sorted(seen_cores)

    trace = {"traceEvents": events, "displayTimeUnit": "ns",
             "otherData": {"iket": {k: report[k] for k in ("clock", "event_times", "replay", "decoded")}}}
    with (output / "iket-perfetto.json").open("w") as stream:
        json.dump(trace, stream, separators=(",", ":"))
        stream.write("\n")
    (output / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    (output / "summary.txt").write_text("\n".join(lines) + "\n")
    return output / "iket-perfetto.json", report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("decoded", type=Path, help="Directory written by iket_decode")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Existing or new output directory")
    parser.add_argument("--max-spans", type=int, default=400, help="Spans kept per track of a sampled group")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path, summary = export(args.decoded, args.output, max_spans=args.max_spans)
    print(f"Perfetto trace: {path}")
    print((args.output / "summary.txt").read_text())
