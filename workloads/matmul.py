"""A plain MLX matrix product. Arguments: n (side, default 2048), dtype (float16 | float32, default float16)."""

import mlx.core as mx


def iket_workload(n="2048", dtype="float16"):
    n = int(n)
    kind = {"float16": mx.float16, "float32": mx.float32}[dtype]
    a = mx.random.normal((n, n), key=mx.random.key(0)).astype(kind)
    b = mx.random.normal((n, n), key=mx.random.key(1)).astype(kind)
    mx.eval(a, b)
    return {"name": f"{n} x {n} {dtype} matmul", "run": lambda: a @ b, "metadata": {"n": n, "dtype": dtype}}
