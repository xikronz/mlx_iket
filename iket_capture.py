"""Run a workload file: once under Metal capture, or repeatedly for an Instruments recording.

A workload file defines `iket_workload(**arguments)` and returns {"run": callable}, optionally with "name" and
"metadata". `run()` performs one iteration and returns the MLX arrays it produced, or None. Arguments are the
KEY=VALUE strings from the command line.

--trace: two warm-up iterations, then one captured; returned arrays must match the warm-up bit for bit.
--iterations N: N iterations, each with its wall-clock start and end in the metadata.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx


def load_workload(path, arguments):
    spec = importlib.util.spec_from_file_location("iket_workload_file", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load the workload file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    if not callable(getattr(module, "iket_workload", None)):
        raise RuntimeError(f"{path} does not define iket_workload(**arguments)")
    workload = module.iket_workload(**arguments)
    if not isinstance(workload, dict) or not callable(workload.get("run")):
        raise RuntimeError(f"{path}: iket_workload must return a dict with a callable 'run'")
    return workload


def arrays(result):
    if result is None:
        return []
    if isinstance(result, mx.array):
        return [result]
    if isinstance(result, (list, tuple)) and all(isinstance(item, mx.array) for item in result):
        return list(result)
    raise RuntimeError("The workload's run() must return MLX arrays, a list of them, or None")


def iterate(run):
    out = arrays(run())
    if out:
        mx.eval(*out)
    mx.synchronize()
    return out


def same(a, b):
    return len(a) == len(b) and all(x.shape == y.shape and x.dtype == y.dtype and mx.array_equal(x, y).item()
                                    for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workload", type=Path)
    parser.add_argument("arguments", nargs="*", metavar="KEY=VALUE")
    parser.add_argument("--metadata", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--trace", type=Path)
    modes.add_argument("--iterations", type=int)
    args = parser.parse_args()
    if args.trace and (os.environ.get("MTL_CAPTURE_ENABLED") != "1" or args.trace.exists()):
        parser.error("Set MTL_CAPTURE_ENABLED=1 and use a new trace path")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    arguments = {}
    for pair in args.arguments:
        key, separator, value = pair.partition("=")
        if not separator or not key.isidentifier():
            parser.error(f"Workload arguments are KEY=VALUE pairs, not {pair!r}")
        arguments[key] = value

    path = args.workload.expanduser().resolve(strict=True)
    workload = load_workload(path, arguments)
    run = workload["run"]
    result = {
        "workload_file": str(path),
        "workload_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "workload_name": workload.get("name") or path.stem,
        "workload_arguments": arguments,
        "workload_metadata": workload.get("metadata") or {},
        "pid": os.getpid(),
        "device": mx.device_info()["device_name"],
        "mlx": mx.__version__,
    }
    if args.trace:
        warm = iterate(run)
        again = iterate(run)
        result["returns_arrays"] = bool(warm)
        result["deterministic"] = same(warm, again) if warm else None
        mx.metal.start_capture(str(args.trace.resolve()))
        try:
            mx.synchronize()
            captured = iterate(run)
        finally:
            mx.metal.stop_capture()
        result["bitwise_match_to_warmup"] = same(warm, captured) if warm else None
        if not args.trace.is_dir():
            raise RuntimeError("Metal capture did not write the trace")
        if warm and not result["bitwise_match_to_warmup"]:
            args.metadata.write_text(json.dumps(result, indent=2) + "\n")
            raise RuntimeError("The captured iteration differs from the warm-up iteration")
    else:
        iterate(run)  # first call compiles
        marks = []
        for index in range(args.iterations):
            start = time.time()
            iterate(run)
            marks.append({"name": f"iteration {index}", "t0": start, "t1": time.time()})
        result["iterations_completed"] = args.iterations
        result["marks"] = marks
    args.metadata.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
