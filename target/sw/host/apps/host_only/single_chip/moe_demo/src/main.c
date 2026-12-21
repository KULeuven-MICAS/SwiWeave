// Copyright 2026 KU Leuven.
// SPDX-License-Identifier: Apache-2.0
#include "host.h"

// The same synthetic 16-token, top-2 routing example as demo/moe.py.
// Counts are in descending order, with ties broken by expert ID.
enum { TOKENS = 16, TOP_K = 2, EXPERTS = 8, MAX_TASKS = EXPERTS * 2 };
static const uint8_t load[EXPERTS] = {10, 7, 5, 4, 2, 2, 1, 1};

// Byte offsets in hw/scheduler/moe_scheduler_reg_wrapper.sv.
enum {
    CONFIG = 0x00, WINDOW0 = 0x08, WINDOW1 = 0x10,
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
    uint64_t window[2] = {0, 0};
    uint64_t aggregate = 0;
    unsigned assignments = 0;
    for (unsigned e = 0; e < EXPERTS; ++e) {
        unsigned n = load[e];
        if (!n || n > TOKENS || (e && n > load[e - 1])) return 1;
        assignments += n;
        // A 16-bit descriptor holds the valid bit, expert ID and token count.
        uint64_t descriptor = 0x8000u | (e << 9) | n;
        window[e / 4] |= descriptor << (16 * (e % 4));

        // Sum the tokens, odd counts and two-token blocks. The last four
        // fields count experts that need one, two, three or four blocks.
        unsigned blocks = (n + 1) / 2;
        aggregate += n + ((n & 1u) << 9) + (blocks << 16);
        if (blocks <= 4) aggregate += 1ULL << (25 + 7 * (blocks - 1));
    }
    if (assignments != TOKENS * TOP_K) return 1;

    write_reg(CONFIG, (EXPERTS << 16) | 0x8080u);  // Both caches are empty.
    write_reg(AGGREGATE, aggregate);
    write_reg(WINDOW0, window[0]);
    write_reg(WINDOW1, window[1]);  // The last descriptor starts the job.

    uint32_t covered[EXPERTS] = {0};
    unsigned slots[2] = {0, 0};
    unsigned tasks = 0;
    for (;;) {
        uint64_t event = read_reg(EVENT_WAIT);
        unsigned batch = (event >> 8) & 15;
        // All eight descriptors fit in the initial window. No refill is legal.
        if ((event & 2) || batch > 8 || (!batch && !(event & 1)) ||
            tasks + batch > MAX_TASKS) return 2;
        for (unsigned i = 0; i < batch; ++i) {
            uint64_t word = read_reg(TASK_STREAM);
            unsigned e = word & 63;
            unsigned first = (word >> 6) & 511;
            unsigned n = (word >> 15) & 511;
            unsigned cluster = (word >> 31) & 1;
            unsigned slot = (word >> 32) & 63;
            printf("task %u 0x%016lx\r\n", tasks, (unsigned long)word);
            if (e >= EXPERTS || !n || first + n > load[e]) return 3;
            if (slot != slots[cluster]++) return 4;
            // Each bit denotes one expert-local token row. The range check
            // above bounds both shifts to the 16 rows of this demo.
            uint32_t mask = ((1u << n) - 1u) << first;
            if (covered[e] & mask) return 5;
            covered[e] |= mask;
            ++tasks;
        }
        if (event & 1) break;
    }
    for (unsigned e = 0; e < EXPERTS; ++e) {
        if (covered[e] != (1u << load[e]) - 1u) return 6;
    }
    printf("SwiWeave MoE scheduler PASS (%u tasks, %u assignments)\r\n",
           tasks, assignments);
    return 0;
}

int main(void) {
    uintptr_t chip = (uintptr_t)get_current_chip_baseaddress();
    init_uart(chip, 32, 1);
    base = chip + MOE_SCHEDULER_BASE_ADDR;
    int result = run_demo();
    if (result) printf("SwiWeave MoE scheduler FAIL code=%d\r\n", result);
    // The testbench stops on the return status. Drain the UART first.
    while (!is_transmit_done(chip)) {}
    return result;
}
