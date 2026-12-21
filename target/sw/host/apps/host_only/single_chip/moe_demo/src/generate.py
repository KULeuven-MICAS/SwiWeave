#!/usr/bin/env python3
# Copyright 2026 KU Leuven.
# SPDX-License-Identifier: Apache-2.0
"""Emit a synthetic quantized layer and its token-wise FP64 reference as C."""

import math
import random


LOADS = [10, 7, 5, 4, 2, 2, 1, 1]
D, HIDDEN, SCALE = 16, 8, 32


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
    for e in pair:
        weight = math.exp(logits[e]) / normalizer
        hidden = []
        for g, u in zip(gate[e], up[e]):
            z = dot(x, g)
            hidden.append(z / (1 + math.exp(-z)) * dot(x, u))
        for j, row in enumerate(down[e]):
            output[j] += weight * dot(hidden, row)
    return output


def emit(ctype, name, data):
    def initializer(a):
        if isinstance(a, list):
            sep = ",\n" if isinstance(a[0], list) else ", "
            return "{" + sep.join(map(initializer, a)) + "}"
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
        return [[[rng.randint(-8, 7) for _ in range(n)] for _ in range(m)] for _ in LOADS]

    gate, up, down = weights(HIDDEN, D), weights(HIDDEN, D), weights(D, HIDDEN)
    golden = [reference(x, router, gate, up, down) for x in inputs]
    # |gate dot| <= D * 4 * 8, |logit difference| <= D * 4 * 7.
    # Tabulate sigmoid on this discrete domain for freestanding CVA6.
    sigmoid = [1 / (1 + math.exp(-i / SCALE)) for i in range(D * 4 * 8 + 1)]
    print(f"enum {{ TOKENS = {len(inputs)}, EXPERTS = {len(router)}, TOP_K = 2, "
          f"D = {D}, HIDDEN = {HIDDEN}, SCALE = {SCALE} }};")
    emit("int8_t", "inputs", inputs)
    emit("int8_t", "router", router)
    emit("int8_t", "gate", gate)
    emit("int8_t", "up", up)
    emit("int8_t", "down", down)
    emit("float", "sigmoid", sigmoid)
    emit("float", "golden", golden)


if __name__ == "__main__":
    main()
