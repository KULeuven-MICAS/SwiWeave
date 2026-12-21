#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one synthetic top-2 MoE layer with the scheduler and SwiGLU RTL."""

import random
import subprocess
import struct
from bisect import bisect_right
from pathlib import Path


# The CVA6 demo uses these same counts in descending expert-load order.
LOADS = [10, 7, 5, 4, 2, 2, 1, 1]
BUILD = Path("build")
D, HIDDEN = 16, 8
HALF = struct.Struct("<e")
SINGLE = struct.Struct("<f")


def f16(x):
    return HALF.unpack(HALF.pack(x))[0]


def f32(x):
    return SINGLE.unpack(SINGLE.pack(x))[0]


# Adapted from SNAX snax-dual-versacore-fp16x4-swiglu-test/data/datagen.py.
# Evaluate its six polynomials with the standard library instead of NumPy.
BREAKS = (-5.4833984375, -2.0146484375, -0.94970703125, 0.943359375, 1.98291015625)
A0 = (-877179, -2166905, -518345, 13417, -501092, -2146849)
A1 = (-3415, -10937, 14823, 32771, 50290, 76289)
A2 = (-54, -229, 1374, 3718, 1412, -223)


def silu(x):
    i = bisect_right(BREAKS, x)
    stage = f32(f32((A2[i] / 2**14) * x) + A1[i] / 2**16)
    return f32(f32(stage * x) + A0[i] / 2**22)


def schedule():
    # The register interface takes the number of tokens, odd expert loads,
    # number of two-token blocks and histogram of loads needing 1..4 blocks.
    blocks = [(n + 1) // 2 for n in LOADS]
    agg = (sum(LOADS) | (sum(n % 2 for n in LOADS) << 9) | (sum(blocks) << 16)
           | sum(blocks.count(i + 1) << (25 + 7 * i) for i in range(4)))
    desc = [0x8000 | (eid << 9) | n for eid, n in enumerate(LOADS)]
    windows = [sum(word << (16 * i) for i, word in enumerate(desc[j:j+4]))
               for j in (0, 4)]
    with (BUILD / "window.txt").open("w") as stream:
        print(*(f"{v:016x}" for v in [agg, *windows]), file=stream)
    subprocess.run([BUILD / "scheduler/Vtb_scheduler"], check=True)
    words = [int(w, 16) for w in (BUILD / "tasks.txt").read_text().split()]
    return decode(LOADS, words)


def decode(loads, words):
    """Validate TASK_STREAM ranges and per-cluster slots before any compute."""
    tasks = []
    slots = [0, 0]
    parts = [[] for _ in loads]
    for word in words:
        # sched_pkg.sv and sched_task_word_pack.sv. DMA, shape and prefetch
        # bits affect timing and placement, and are outside this model.
        eid, start, count = word & 63, (word >> 6) & 511, (word >> 15) & 511
        cluster, slot = (word >> 31) & 1, (word >> 32) & 63
        if (not 0 <= word < 2**64 or eid >= len(loads) or not count
                or start + count > loads[eid]):
            raise ValueError(f"invalid expert range in task {word:#x}")
        if slot != slots[cluster]:
            raise ValueError(f"expected slot {slots[cluster]} on C{cluster + 2}, got {slot}")
        print(f"  C{cluster + 2} slot {slot}  expert {eid}  rows [{start}, {start+count})")
        slots[cluster] += 1
        parts[eid].append((cluster, start, count))
        tasks.append((eid, start, count))
    for eid, n in enumerate(loads):
        # A split assigns the first floor(n/2) rows to C2 and the rest to
        # C3. Their task words can leave the pending queues in either order.
        split = [(0, 0, n // 2), (1, n // 2, n - n // 2)]
        if sorted(parts[eid]) not in ([(0, 0, n)], [(1, 0, n)], split):
            raise ValueError(f"incorrect coverage for expert {eid}: {parts[eid]}")
    return tasks


def routes(loads):
    # Pair entries half a list apart. No expert has more than half the
    # assignments, so each token gets two distinct experts.
    ids = [e for e, n in enumerate(loads) for _ in range(n)]
    half = len(ids) // 2
    if len(ids) % 2 or max(loads) > half:
        raise ValueError("load counts cannot represent top-2 routing")
    for t in range(half):
        weight = (1 + t % 7) / 8
        yield ((ids[t], weight), (ids[t + half], 1 - weight))


def pack(row):
    """Pack signed INT4 coefficients in low-nibble-first order."""
    return bytes((a & 15) | ((b & 15) << 4) for a, b in zip(row[::2], row[1::2]))


def project(batch, packed):
    # Round each dot product to FP32. This functional check does not model
    # the reduction tree or the physical scratchpad layout.
    rows = [[(((b >> shift) & 15) ^ 8) - 8 for b in row for shift in (0, 4)]
            for row in packed]
    return [[f32(sum(a * b for a, b in zip(x, row))) for row in rows] for x in batch]


def bits(values, fmt=SINGLE):
    # SV packed vectors put lane zero in the least significant bits.
    return b"".join(fmt.pack(x) for x in values)[::-1].hex()


def swiglu(gates, ups):
    """Submit four FP32 lane pairs per beat and consume actual RTL writeback."""
    with (BUILD / "swiglu/vectors.txt").open("w") as stream:
        print(len(gates) * HIDDEN // 4, file=stream)
        for gate, up in zip(gates, ups):
            for i in range(0, HIDDEN, 4):
                x, y = gate[i:i+4], up[i:i+4]
                activated = [silu(a) for a in x]
                product = [f32(a * b) for a, b in zip(activated, y)]
                print(bits(x), bits(y), bits(activated), bits(product),
                      bits(product, HALF), file=stream)
    subprocess.run([BUILD / "swiglu/Vtb_swiglu"], check=True)
    values = []
    for line in (BUILD / "swiglu/hidden.txt").read_text().splitlines():
        values.extend(struct.unpack("<4e", bytes.fromhex(line)[::-1]))
    if len(values) != len(gates) * HIDDEN:
        raise ValueError("incomplete SwiGLU writeback")
    return [values[i:i+HIDDEN] for i in range(0, len(values), HIDDEN)]


def replay(tasks, inputs, routing, weights):
    queues = [[] for _ in weights]
    for token, pair in enumerate(routing):
        for eid, scale in pair:
            queues[eid].append((token, scale))
    # Gather in RTL task order. Each task describes an expert-local row range.
    gates, ups, shards = [], [], []
    for eid, start, count in tasks:
        shard = queues[eid][start:start + count]
        batch = [inputs[t] for t, _ in shard]
        gate, up, down = [[pack(row) for row in matrix] for matrix in weights[eid]]
        shards.append((len(gates), shard, down))
        gates.extend(project(batch, gate))
        ups.extend(project(batch, up))

    hidden = swiglu(gates, ups)
    output = [[0.0] * D for _ in inputs]
    for offset, shard, down in shards:
        rows = project(hidden[offset:offset+len(shard)], down)
        for (t, scale), row in zip(shard, rows):
            for j, value in enumerate(row):
                output[t][j] += scale * f16(value)
    return output


def reference(x, pair, weights):
    """One token, unpacked weights, no task words or scatter/gather."""
    y = [0.0] * D
    for eid, scale in pair:
        gate, up, down = weights[eid]
        h = []
        for j in range(HIDDEN):
            g = f32(sum(x[k] * gate[j][k] for k in range(D)))
            u = f32(sum(x[k] * up[j][k] for k in range(D)))
            h.append(f16(f32(silu(g) * u)))
        for j in range(D):
            y[j] += scale * f16(f32(sum(h[k] * down[j][k] for k in range(HIDDEN))))
    return y


def main():
    tasks = schedule()
    routing = list(routes(LOADS))
    rng = random.Random(42)
    inputs = [[f16(rng.randint(-8, 8) / 64) for _ in range(D)] for _ in routing]

    def matrix(rows, cols):
        return [[rng.randint(-8, 7) for _ in range(cols)] for _ in range(rows)]

    weights = [(matrix(HIDDEN, D), matrix(HIDDEN, D), matrix(D, HIDDEN)) for _ in LOADS]
    actual = replay(tasks, inputs, routing, weights)
    expected = [reference(x, pair, weights) for x, pair in zip(inputs, routing)]
    error = max(abs(a - b) for row, ref in zip(actual, expected) for a, b in zip(row, ref))
    if actual != expected:
        raise ValueError(f"MoE output mismatch, max_abs_error={error:g}")
    print(f"PASS SwiWeave MoE tokens={len(inputs)} experts={len(LOADS)} "
          f"assignments={sum(LOADS)} tasks={len(tasks)} max_abs_error={error:g}")


if __name__ == "__main__":
    main()
