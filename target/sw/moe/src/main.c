// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#include "host.h"
#include "device.h"
#include "../device/swiglu.h"
#include "moe_data.h"

enum { MAX_TASKS = EXPERTS * 2, TILE_ROWS = 4 };
struct assignment {
    unsigned token;
    float weight;
};
static struct assignment queue[EXPERTS][TOKENS];
static struct assignment shared_rows[TOKENS];
static unsigned load[EXPERTS];
static float output[TOKENS][D];

// Inputs are represented as integers scaled by 1/32 for the router and
// equivalently as FP16 for the expert tiles. Ties favor the lower expert ID.
static void route_tokens(void) {
    for (unsigned t = 0; t < TOKENS; ++t) {
        shared_rows[t] = (struct assignment){t, 1.0f};
        int best = -1024, second = -1024;
        unsigned first_id = 0, second_id = 0;
        for (unsigned e = 0; e < EXPERTS; ++e) {
            int score = 0;
            for (unsigned d = 0; d < D; ++d)
                score += inputs[t][d] * router[e][d];
            if (score > best) {
                second = best;
                second_id = first_id;
                best = score;
                first_id = e;
            } else if (score > second) {
                second = score;
                second_id = e;
            }
        }
        // softmax(a,b)[0] = sigmoid(a-b), tabulated for quantized logits.
        float w = sigmoid[best - second];
        queue[first_id][load[first_id]++] = (struct assignment){t, w};
        queue[second_id][load[second_id]++] = (struct assignment){t, 1.0f - w};
    }
}

static void send_words(uintptr_t dest, const uint64_t *src, unsigned n) {
    volatile uint64_t *dst = (volatile uint64_t *)dest;
    for (unsigned i = 0; i < n; ++i) dst[i] = src[i];
}

// Widen FP16 writeback without requiring a Zfh-capable compiler. Reject
// infinities and NaNs at the point where they enter the weighted sum.
static float widen(uint16_t h) {
    unsigned mag = h & 0x7fffu;
    if (mag < 0x400u) return (h & 0x8000u ? -0x1p-24f : 0x1p-24f) * mag;
    if (mag >= 0x7c00u) return __builtin_nanf("");
    union { uint32_t bits; float value; } u;
    u.bits = ((uint32_t)(h & 0x8000u) << 16) | ((mag << 13) + (112u << 23));
    return u.value;
}

static int run_expert(unsigned cluster, unsigned e,
                      const struct assignment *batch, unsigned n) {
    uintptr_t l1 = device_l1(cluster);
    // Reuse the same signed INT4 weights for every four-row tile of this task.
    send_words(l1 + SWIGLU_GATE, gate[e], 8);
    send_words(l1 + SWIGLU_UP, up[e], 8);
    send_words(l1 + SWIGLU_DOWN0, down[e], 4);
    send_words(l1 + SWIGLU_DOWN1, down[e] + 4, 4);
    for (unsigned offset = 0; offset < n; offset += TILE_ROWS) {
        const struct assignment *rows = batch + offset;
        unsigned valid = n - offset < TILE_ROWS ? n - offset : TILE_ROWS;
        // A has layout [K tile][row][8 FP16 values]. Zero-pad the last tile.
        volatile uint64_t *a = (volatile uint64_t *)(l1 + SWIGLU_A);
        for (unsigned k = 0; k < 2; ++k) {
            for (unsigned r = 0; r < TILE_ROWS; ++r) {
                const uint64_t *x = r < valid ? fp16_inputs[rows[r].token] : NULL;
                *a++ = x ? x[2 * k] : 0;
                *a++ = x ? x[2 * k + 1] : 0;
            }
        }
        device_start(cluster);
        if (device_wait(cluster)) return 8;

        // Each D tile contains eight columns. Scatter only non-padding rows.
        for (unsigned j = 0; j < 2; ++j) {
            uintptr_t addr = l1 + (j ? SWIGLU_D1 : SWIGLU_D0);
            volatile const uint64_t *d = (volatile const uint64_t *)addr;
            for (unsigned r = 0; r < valid; ++r) {
                float *y = &output[rows[r].token][8 * j];
                for (unsigned w = 0; w < 2; ++w) {
                    uint64_t packed = *d++;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        y[4 * w + lane] += rows[r].weight * widen((uint16_t)packed);
                        packed >>= 16;
                    }
                }
            }
        }
    }
    return 0;
}

// Byte offsets in hw/scheduler/moe_scheduler_reg_wrapper.sv.
enum {
    CONFIG = 0x00, WINDOW0 = 0x08,
    EVENT_WAIT = 0x28, TASK_STREAM = 0x30, AGGREGATE = 0x38
};
static uintptr_t base;

static void write_reg(unsigned offset, uint64_t value) {
    *(volatile uint64_t *)(base + offset) = value;
    asm volatile("fence iorw, iorw" ::: "memory");
}

static uint64_t read_reg(unsigned offset) {
    asm volatile("fence iorw, iorw" ::: "memory");
    uint64_t value = *(volatile uint64_t *)(base + offset);
    asm volatile("fence iorw, iorw" ::: "memory");
    return value;
}

static int run_demo(void) {
    device_boot();
    route_tokens();
    for (unsigned c = 0; c < N_CLUSTERS_PER_CHIPLET; ++c)
        if (device_wait(c)) return 7;

    uint64_t window = 0;
    uint64_t aggregate = 0;
    unsigned assignments = 0;
    for (unsigned e = 0; e < EXPERTS; ++e) {
        unsigned n = load[e];
        if (!n || n > TOKENS || (e && n > load[e - 1])) return 1;
        assignments += n;
        // A 16-bit descriptor holds the valid bit, expert ID and token count.
        uint64_t descriptor = 0x8000u | (e << 9) | n;
        window |= descriptor << (16 * e);

        // Sum the tokens, odd counts and two-token blocks. The last four
        // fields count experts that need one, two, three or four blocks.
        unsigned blocks = (n + 1) / 2;
        aggregate += n + ((n & 1u) << 9) + (blocks << 16);
        if (blocks <= 4) aggregate += 1ULL << (25 + 7 * (blocks - 1));
    }
    if (assignments != TOKENS * TOP_K) return 1;

    write_reg(CONFIG, (EXPERTS << 16) | 0x8080u);  // Both caches are empty.
    write_reg(AGGREGATE, aggregate);
    write_reg(WINDOW0, window);  // Four descriptors in one write start the job.

    // C0 and C1 each run a distinct shared expert over all tokens. The
    // scheduler controls only the top-2 routed work on C2 and C3.
    for (unsigned c = 0; c < SHARED_EXPERTS; ++c) {
        int result = run_expert(c, EXPERTS + c, shared_rows, TOKENS);
        if (result) return result;
    }

    uint32_t covered[EXPERTS] = {0};
    unsigned slots[2] = {0, 0};
    unsigned tasks = 0;
    for (;;) {
        uint64_t event = read_reg(EVENT_WAIT);
        unsigned batch = (event >> 8) & 15;
        // All four descriptors fit in the initial window. No refill is legal.
        if ((event & 2) || batch > 8 || (!batch && !(event & 1)) ||
            tasks + batch > MAX_TASKS) return 2;
        for (unsigned i = 0; i < batch; ++i) {
            uint64_t word = read_reg(TASK_STREAM);
            unsigned e = word & 63;
            unsigned first = (word >> 6) & 511;
            unsigned n = (word >> 15) & 511;
            unsigned cluster = (word >> 31) & 1;
            unsigned slot = (word >> 32) & 63;
            if (e >= EXPERTS || !n || first + n > load[e]) return 3;
            if (slot != slots[cluster]++) return 4;
            // Each bit denotes one expert-local token row. The range check
            // above bounds both shifts to the four rows of this example.
            uint32_t mask = ((1u << n) - 1u) << first;
            if (covered[e] & mask) return 5;
            covered[e] |= mask;
            int result = run_expert(cluster + 2, e, queue[e] + first, n);
            if (result) return result;
            ++tasks;
        }
        if (event & 1) break;
    }
    if (!slots[0] || !slots[1]) return 6;  // Both routed clusters must participate.
    for (unsigned e = 0; e < EXPERTS; ++e) {
        if (covered[e] != (1u << load[e]) - 1u) return 6;
    }
    for (unsigned t = 0; t < TOKENS; ++t) {
        for (unsigned d = 0; d < D; ++d) {
            // The token-wise reference computes the router softmax in double.
            float delta = output[t][d] - golden[t][d];
            if (!(delta >= -1e-4f && delta <= 1e-4f)) {
                printf("Mismatch token=%u column=%u\r\n", t, d);
                return 9;
            }
        }
    }
    printf("SwiWeave MoE PASS (%u tasks, %u assignments, %u outputs)\r\n",
           tasks, assignments, TOKENS * D);
    return 0;
}

int main(void) {
    uintptr_t chip = (uintptr_t)get_current_chip_baseaddress();
    init_uart(chip, 32, 1);
    base = chip + MOE_SCHEDULER_BASE_ADDR;
    int result = run_demo();
    if (result) printf("SwiWeave MoE FAIL code=%d\r\n", result);
    // The testbench stops on the return status. Drain the UART first.
    while (!is_transmit_done(chip)) {}
    return result;
}
