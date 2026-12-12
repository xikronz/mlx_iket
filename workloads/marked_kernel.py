"""A custom Metal kernel with two markers: a template for marking your own.

A marker is a function the compiler may not inline; the profiler reports each call as a span. Run with
`--markers iket_`. Argument: n (elements, default 1048576)."""

import mlx.core as mx

HEADER = """
// Phase 1: a strided gather (memory). Phase 2: arithmetic on the result.
__attribute__((noinline)) float iket_gather(const device float *data, uint start, uint count, uint size) {
    float sum = 0;
    for (uint i = 0; i < count; i++) sum += data[(start + i * 4099u) % size];
    return sum;
}

__attribute__((noinline)) float iket_polish(float value) {
    for (uint i = 0; i < 64; i++) value = value * 1.0001f + 0.5f;
    return value;
}
"""

SOURCE = """
    uint index = thread_position_in_grid.x;
    float gathered = iket_gather(inp, index * 131u, 256, SIZE);
    out[index] = iket_polish(gathered);
"""


def iket_workload(n="1048576"):
    n = int(n)
    kernel = mx.fast.metal_kernel(name="iket_marked_example", input_names=["inp"], output_names=["out"],
                                  source=SOURCE.replace("SIZE", f"{n}u"), header=HEADER)
    data = mx.random.normal((n,), key=mx.random.key(0))
    mx.eval(data)

    def run():
        return kernel(inputs=[data], grid=(n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0]

    return {"name": f"marked example kernel, {n} elements", "run": run, "metadata": {"markers": ["iket_gather", "iket_polish"]}}
