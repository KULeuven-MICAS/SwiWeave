#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# SPDX-License-Identifier: Apache-2.0
"""Emit a synthetic quantized layer and its token-wise reference as C."""

from bisect import bisect_right
import math
import random
import struct


LOADS = [10, 7, 5, 4, 2, 2, 1, 1]
SHARED = 2
D, HIDDEN, SCALE = 16, 8, 32
HALF, SINGLE = struct.Struct("<e"), struct.Struct("<f")


def f16(x):
    return HALF.unpack(HALF.pack(x))[0]


def f32(x):
    return SINGLE.unpack(SINGLE.pack(x))[0]


# The six SiLU polynomials from hw/swiglu/postprocess.sv, in Q format.
# Adapted from SNAX snax-dual-versacore-fp16x4-swiglu-test/data/datagen.py.
BREAKS = (-5.4833984375, -2.0146484375, -0.94970703125, 0.943359375, 1.98291015625)
A0 = (-877179, -2166905, -518345, 13417, -501092, -2146849)
A1 = (-3415, -10937, 14823, 32771, 50290, 76289)
A2 = (-54, -229, 1374, 3718, 1412, -223)


def silu(x):
    i = bisect_right(BREAKS, x)
    stage = f32(f32((A2[i] / 2**14) * x) + A1[i] / 2**16)
    return f32(f32(stage * x) + A0[i] / 2**22)


def dot(x, row):
    return sum(a * b for a, b in zip(x, row))


def inputs_for_profile(rng, router):
    """Choose inputs whose router scores give the desired skew, without ties."""
    ids = [e for e, n in enumerate(LOADS) for _ in range(n)]
    half = len(ids) // 2
    for pair in zip(ids[:half], ids[half:]):
        for _ in range(10000):
            x = [rng.randint(-4, 4) for _ in range(D)]
            scores = [dot(x, row) for row in router]
            i, j, k = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
            if {i, j} == set(pair) and scores[i] > scores[j] > scores[k]:
                yield x
                break
        else:
            raise RuntimeError(f"Could not synthesize expert pair {pair}")


def reference(token, router, gate, up, down):
    """Compute one output directly, with no scheduler, lookup table or queues."""
    x = [v / SCALE for v in token]
    logits = [dot(x, row) for row in router]
    pair = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)[:2]
    normalizer = sum(math.exp(logits[e]) for e in pair)
    output = [0.0] * D
    experts = [(e, 1.0) for e in range(len(logits), len(gate))]
    experts.extend((e, math.exp(logits[e]) / normalizer) for e in pair)
    for e, weight in experts:
        hidden = []
        for g, u in zip(gate[e], up[e]):
            z = silu(f32(dot(x, g)))
            hidden.append(f16(f32(z * f32(dot(x, u)))))
        projected = [f16(f32(dot(hidden, row))) for row in down[e]]
        if not any(projected):
            raise ValueError(f"Zero expert output for expert {e}")
        for j, value in enumerate(projected):
            output[j] += weight * value
    return output


def words(data):
    return [v for (v,) in struct.iter_unpack("<Q", data)]


def pack_int4(matrix):
    # One [N=8,K=8] tile at a time, K contiguous, low nibble first.
    values = [v & 15 for start in range(0, len(matrix[0]), 8)
              for row in matrix for v in row[start:start + 8]]
    return words(bytes(a | b << 4 for a, b in zip(values[::2], values[1::2])))


def emit(ctype, name, data):
    def initializer(a):
        if isinstance(a, list):
            sep = ",\n" if isinstance(a[0], list) else ", "
            return "{" + sep.join(map(initializer, a)) + "}"
        if ctype == "uint64_t":
            return f"0x{a:016x}ULL"
        return f"{a:.9e}f" if isinstance(a, float) else str(a)

    shape = ""
    element = data
    while isinstance(element, list):
        shape += f"[{len(element)}]"
        element = element[0]
    print(f"static const {ctype} {name}{shape} = {initializer(data)};")


def main():
    rng = random.Random(42)
    router = [[rng.randint(-4, 3) for _ in range(D)] for _ in LOADS]
    inputs = list(inputs_for_profile(rng, router))

    def weights(m, n):
        return [[[rng.randint(-8, 7) for _ in range(n)] for _ in range(m)]
                for _ in range(len(LOADS) + SHARED)]

    gate, up, down = weights(HIDDEN, D), weights(HIDDEN, D), weights(D, HIDDEN)
    golden = [reference(x, router, gate, up, down) for x in inputs]
    # The top-2 softmax is a sigmoid of the nonnegative logit difference.
    # |x| <= 4, |router weight difference| <= 7 before rescaling by SCALE.
    sigmoid = [1 / (1 + math.exp(-i / SCALE)) for i in range(D * 4 * 7 + 1)]
    print(f"enum {{ TOKENS = {len(inputs)}, EXPERTS = {len(router)}, TOP_K = 2, "
          f"SHARED_EXPERTS = {SHARED}, D = {D}, HIDDEN = {HIDDEN} }};")
    emit("int8_t", "inputs", inputs)
    emit("int8_t", "router", router)
    emit("uint64_t", "fp16_inputs",
         [words(b"".join(HALF.pack(v / SCALE) for v in x)) for x in inputs])
    for name, matrices in (("gate", gate), ("up", up), ("down", down)):
        emit("uint64_t", name, [pack_int4(matrix) for matrix in matrices])
    emit("float", "sigmoid", sigmoid)
    emit("float", "golden", golden)


if __name__ == "__main__":
    main()
