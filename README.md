# mlx_iket

Per-core GPU timelines tracing for Metal kernels.

`mlx_iket` captures one iteration of a workload, replays it under Xcode's shader profiler, and writes a [Perfetto](https://ui.perfetto.dev) trace that shows:
- every GPU core's SIMD groups
- the functions (+loops they ran)
- the stretches in which a group existed but retired no instructions
- much more... 

## Requirements

- An Apple silicon device with full Xcode, including `gpudebug`
- Python 3.11 or later with [MLX](https://github.com/ml-explore/mlx). `numpy` enables the tracks that cover every SIMD group
- A logged-in desktop session, from ssh, pass `--desktop-user NAME` (needs passwordless `sudo`)

## Quick start

```sh
./mlx_iket trace workloads/matmul.py n=2048 -o out/matmul
```

Open `out/matmul/iket-perfetto.json` with **Open trace file** in Perfetto, and read `out/matmul/summary.txt`.

A workload is a Python file that defines `iket_workload(**arguments)`. It returns a dictionary whose `run` entry performs one iteration and returns the MLX arrays it produced, aguments arrive as strings from `KEY=VALUE` pairs on the command line.

```python
import mlx.core as mx

def iket_workload(n="2048"):
    a = mx.random.normal((int(n), int(n)))
    mx.eval(a)
    return {"run": lambda: a @ a}
```

## Markers

The profiler reports each call as a span:

```metal
__attribute__((noinline)) float iket_gather(const device float *data, uint start, uint count, uint size) {
    float sum = 0;
    for (uint i = 0; i < count; i++) sum += data[(start + i * 4099u) % size];
    return sum;
}
```

`workloads/marked_kernel.py` is a complete kernel with two markers, `iket_gather` and `iket_polish`. Pass the text your marker names share:

```sh
./mlx_iket trace workloads/marked_kernel.py -o out/marked --markers iket_
```

- `out/marked/iket-perfetto.json` has a `markers` track for each sampled SIMD group
- `out/marked/summary.txt` lists each marker's span count, median, range, and share of group lifetime

Inlined functions and loops appear on each group's `code` track without any marking

## Existing captures

```sh
# a Metal capture: replayed, then decoded
./mlx_iket timeline path/to/capture.gputrace -o out/capture --markers iket_

# an Xcode replay stream that is already on disk: decoded only, no GPU
./mlx_iket timeline path/to/session.gpuprofiler_raw -o out/session
```

## Output

| path | content |
|---|---|
| `iket-perfetto.json` | One process per GPU core, and one for the replay's GPU-wide counters |
| `summary.txt`, `summary.json` | Per shader: retiring and stalled shares, time by function and line, markers, threadgroup geometry. Per run: core coverage and replay artefacts |
| `capture.json` | Workload, arguments, device, and whether the captured iteration matched the warm-up bit for bit |
| `decoded/` | The reader's files. `trace.json` documents the binary record layouts |
| `live/`, `live.json`, `live-perfetto.json` | With `--live`: an Instruments recording of the workload, and its timing against the replay |

Each GPU core in Perfetto has:

- `all groups: <shader>` tracks and a `SIMD groups in flight` counter, from every traced group;
- a `SIMD groups progressing` counter, estimated from that core's sampled groups;
- for each sampled group, named by threadgroup position and simdgroup index, the tracks `code`, `retirement`, and `markers`.

On the `retirement` track, a stretch with nothing retired is labelled with the instruction that retired next and flagged if that instruction uses the matrix unit.

## CLI flags

| option | effect |
|---|---|
| `--groups-per-core N` | SIMD groups decoded in detail per core and shader, taken as whole threadgroups (default is 4) |
| `--cores A,B` | Decode in detail on these cores only |
| `--exec overlapping\|serial`, `--gpu-state default\|low\|medium\|high` | Replay conditions (defaults: `overlapping`, `high`) |
| `--max-spans N` | Spans kept per track (default 400) |
| `--raw-windows` | Keep the instruction trace itself in `decoded/windows.bin` |
| `--live` | Also record the workload in Instruments with hardware counters |
| `--gpu-lock FILE` | Hold a `lockf(1)`-style lock on `FILE` for the GPU work only |
| `--gpu-only`, then `mlx_iket analyze DIR` | Do the GPU work now and the decoding later without the GPU |

`mlx_iket record --counters -o DIR -- COMMAND` records any command in Instruments with the GPU hardware counters and the Shader Timeline.

## Reading the times

- The instruction trace has one timestamp per 128 GPU clock cycles: 79 ns at the high performance state on an M5 Ultra. Within a window the order of retired instructions is known and their exact cycles are currently unknown
- A window that retired instructions counts as retiring for its whole length, the rest of a group's lifetime counts as nothing retired
- Source lines are positions in the compiled shader source, including MLX's header
