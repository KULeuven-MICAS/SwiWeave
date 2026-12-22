// Copyright 2021 ETH Zurich and University of Bologna.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
#include "uart.h"

static uintptr_t base_address;

#if __riscv_xlen == 64
#define UART_STRING_PTR(addr) \
    ((const char *)(uintptr_t)chiplet_addr_transform((uint64_t)(uintptr_t)(addr)))
#else
#define UART_STRING_PTR(addr) (addr)
#endif

static inline int out_ch(char c) {
    print_char(base_address, c);
    return 0;
}

// Helper for 64-bit division on 32-bit architectures without libgcc
static uint32_t umod64(uint64_t *n, uint32_t base) {
    uint32_t rem;
    if (base == 16) {
        rem = (uint32_t)(*n & 0xF);
        *n >>= 4;
    } else if (base == 10) {
        // Simple long division by 10
        // To avoid linking __udivdi3, we implement division manually
        uint64_t q = 0;
        uint32_t r = 0;
        for (int i = 63; i >= 0; i--) {
            r = (r << 1) | (uint32_t)((*n >> i) & 1);
            if (r >= 10) {
                r -= 10;
                q |= (1ULL << i);
            }
        }
        *n = q;
        rem = r;
    } else {
        rem = 0;
        *n = 0;
    }
    return rem;
}

static int print_unsigned(uint64_t value, uint32_t base, int uppercase,
                          int width, int zero_pad) {
    char buf[64];  // enough for 64-bit entries
    int idx = 0;

    // 1. Convert to string in reverse order
    do {
        uint32_t digit = umod64(&value, base);
        buf[idx++] = (digit < 10) ? ('0' + digit)
                                  : ((uppercase ? 'A' : 'a') + (digit - 10));
    } while (value && idx < (int)sizeof(buf));

    // 2. Padding (if width > length)
    int pad_len = (width > idx) ? (width - idx) : 0;
    for (int i = 0; i < pad_len; ++i) out_ch(zero_pad ? '0' : ' ');

    // 3. Output in correct order
    int count = pad_len;
    while (idx--) count += out_ch(buf[idx]);

    return count;
}

// ---------------------------------------------------------------------------
// print_signed() – handles sign then delegates to print_unsigned().
// ---------------------------------------------------------------------------
static int print_signed(int64_t value, int width, int zero_pad) {
    int count = 0;
    uint64_t abs_val;
    if (value < 0) {
        count += out_ch('-');
        abs_val = (uint64_t)(-(value + 1)) + 1; // Handle INT64_MIN safely
        if (width) width--;  // sign consumed one slot
    } else {
        abs_val = (uint64_t)value;
    }
    count += print_unsigned(abs_val, 10, 0, width, zero_pad);
    return count;
}

// ---------------------------------------------------------------------------
// printf() – minimal subset (supports %d %u %x %lx %ld %lu %s %c %%)
// ---------------------------------------------------------------------------
int vprintf(const char *fmt, va_list ap) {
    base_address = (uintptr_t)get_current_chip_baseaddress();
    int total = 0;

    while (*fmt) {
        if (*fmt != '%') {
            total += out_ch(*fmt++);
            continue;
        }

        // We are at a '%'
        ++fmt;
        int zero_pad = 0;
        int width = 0;

        // ---- Parse flags ----
        if (*fmt == '0') {
            zero_pad = 1;
            ++fmt;
        }

        // ---- Parse width ----
        while (*fmt >= '0' && *fmt <= '9') {
            width = width * 10 + (*fmt++ - '0');
        }

        // ---- Conversion specifier ----
        char spec = *fmt ? *fmt++ : '\0';
        switch (spec) {
            case 'c': {
                char c = (char)va_arg(ap, int);
                total += out_ch(c);
            } break;

            case 's': {
                const char *s = va_arg(ap, const char *);
                if (!s) s = "(null)";
                s = UART_STRING_PTR(s);
                int len = 0;
                while (s[len]) len++;
                // Width & padding
                if (width > len) {
                    for (int i = 0; i < width - len; ++i) total += out_ch(' ');
                }
                for (int i = 0; s[i]; ++i) total += out_ch(s[i]);
            } break;

            case 'd':
                total += print_signed(va_arg(ap, int), width, zero_pad);
                break;

            case 'u':
                total += print_unsigned(va_arg(ap, unsigned int), 10, 0, width,
                                        zero_pad);
                break;
            case 'p':
                total += print_unsigned(va_arg(ap, unsigned int), 16, 0, width,
                                        zero_pad);
                break;
            case 'x':
                total += print_unsigned(va_arg(ap, unsigned int), 16, 0, width,
                                        zero_pad);
                break;

            case 'X':
                total += print_unsigned(va_arg(ap, unsigned int), 16, 1, width,
                                        zero_pad);
                break;

            case 'l': {  // Handle %lx, %lX, %ld, %lu
                char next = *fmt ? *fmt++ : '\0';
                if (next == 'x' || next == 'X') {
                    uint64_t val = va_arg(ap, uint64_t);
                    // Use updated print_unsigned which handles 64-bit
                    // Note: original code forced 0-padding for split hi/lo.
                    // New code uses whatever width/zero_pad is set by user, or default behavior.
                    // If user wants %016lx, they should specify it in format string.
                    total += print_unsigned(val, 16, (next == 'X'), width, zero_pad);
                } else if (next == 'd') {
                    int64_t val = va_arg(ap, int64_t);
                    total += print_signed(val, width, zero_pad);
                } else if (next == 'u') {
                    uint64_t val = va_arg(ap, uint64_t);
                    total += print_unsigned(val, 10, 0, width, zero_pad);
                } else {
                    total += out_ch('%');
                    total += out_ch('l');
                    if (next) total += out_ch(next);
                }
            } break;

            case '%':
                total += out_ch('%');
                break;

            default:  // Unknown spec => output verbatim
                total += out_ch('%');
                total += out_ch(spec);
                break;
        }
    }

    return total;
}

int printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = vprintf(fmt, ap);
    va_end(ap);
    return ret;
}
