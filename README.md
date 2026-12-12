# mlx_iket

Per-core GPU timelines tracing for Metal kernels.

`mlx_iket` captures one iteration of a workload, replays it under Xcode's shader profiler, and writes a [Perfetto](https://ui.perfetto.dev) trace that shows:
- every GPU core's SIMD groups
- the functions (+loops they ran)
- the stretches in which a group existed but retired no instructions
- much more... 



### Quick start

install the package requirements:  `pip install -r requirements.txt`

```sh
./mlx_iket trace workloads/matmul.py n=2048 -o out/matmul
```

open `out/matmul/iket-perfetto.json` with **Open trace file** in Perfetto, and read `out/matmul/summary.txt`.

A workload is a Python file that defines `iket_workload(**arguments)`. It returns a dictionary whose `run` entry performs one iteration and returns the MLX arrays it produced, aguments arrive as strings from `KEY=VALUE` pairs on the command line.

```python
import mlx.core as mx

def iket_workload(n="2048"):
    a = mx.random.normal((int(n), int(n)))
    mx.eval(a)
    return {"run": lambda: a @ a}
```

### Markers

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

### Existing captures

```sh
# Metal capture
./mlx_iket timeline path/to/capture.gputrace -o out/capture --markers iket_

# Xcode replay stream that is already on disk: decoded only (no GPU)
./mlx_iket timeline path/to/session.gpuprofiler_raw -o out/session
```

### Output

| path | content |
|---|---|
| `iket-perfetto.json` | One process per GPU core, and one for the replay's GPU-wide counters |
| `summary.txt`, `summary.json` | Per shader: retiring and stalled shares, time by function and line, stalls by reason and by site, markers, threadgroup geometry. Per run: core coverage and replay artefacts |
| `capture.json` | Workload, arguments, device, and whether the captured iteration matched the warm-up bit for bit |
| `decoded/` | The reader's files. `trace.json` documents the binary record layouts |
| `live/`, `live.json`, `live-perfetto.json` | With `--live`: an Instruments recording of the workload, and its timing against the replay |

Each GPU core in Perfetto has:

- `all groups: <shader>` tracks and a `SIMD groups in flight` counter, from every traced group;
- a `SIMD groups progressing` counter, estimated from that core's sampled groups;
- for each sampled group, named by threadgroup position and simdgroup index, the tracks `code`, `retirement`, and `markers`.

On the `retirement` track, a stretch with nothing retired is labelled with its reason and the instruction that retired next, and flagged if that instruction uses the matrix unit.

### Usage

```text
Usage: mlx_iket <COMMAND> [OPTIONS]

IKET-style GPU timelines on Apple silicon

Commands:
  trace          Capture a workload file, replay it, and write every GPU core's timeline
  timeline       Write every GPU core's timeline for an existing capture or replay
  analyze        Finish a trace or timeline that ran with --gpu-only (uses no GPU)
  record         Record Metal System Trace for a command

Options:
  -h, --help     Print help
  -V, --version  Print version
```

Every command prints its own help. `trace` carries all the options:

```text
Usage: mlx_iket trace [OPTIONS] -o <DIR> <WORKLOAD> [KEY=VALUE]...

Arguments:
  <WORKLOAD>             Python file defining iket_workload(**arguments)
  [KEY=VALUE]...         Arguments for the workload

Options:
  --gpu-state <STATE>    Replay performance state: default, low, medium, high [default: high]
  --exec <MODE>          overlapping, as in a live run, or serial [default: overlapping]
  --desktop-user <NAME>  Run gpudebug in this logged-in user's desktop session (needs sudo)
  --groups-per-core <N>  SIMD groups decoded in detail per core and shader [default: 4]
  --cores <A,B,...>      Decode in detail only on these GPU cores
  --markers <TEXT>       Shader functions whose name contains TEXT get their own track
  --gpu-lock <FILE>      Hold an exclusive lock on FILE while the GPU is used
  -- (...)
  -h, --help             Print help
```




### Reading the times
A stretch with nothing retired takes the reason of the event before it:

  | reason | meaning |
  |---|---|
  | `before the first instruction` | The group exists and has not run yet |
  | `descheduled: barrier` | Waiting at a threadgroup barrier for the other SIMD groups |
  | `descheduled: afc` | Apple's name, undocumented. Seen at memory loads and matrix-unit instructions |
  | `descheduled: other_deactivating` | Taken off the core for another reason |
  | `scheduled, retiring nothing` | Still on the core, the next instruction took more than one window |
- The instruction trace has one timestamp per 128 GPU clock cycles: 79 ns at the high performance state on an M5 Ultra.

- Each replay keeps a raw trace per GPU core. It records every advance of a group's program counter with the window it was reported in and a reason. `mlx_iket` times groups from these events, because Xcode's own history draws the instructions that follow a stall at the start of the stall

- The summary states how many groups fell back to Xcode's timing. Those have no reasons, and their stalls are charged a few instructions late
- An event is placed to one window. The hardware can trace at 16 cycles per window, Xcode's replay always asks for 128

