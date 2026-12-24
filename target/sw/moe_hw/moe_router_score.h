#pragma once

#include <stdint.h>

typedef uint16_t moe_router_raw_score_t;
typedef float moe_router_score_t;
#define MOE_ROUTER_MIN_SCORE (-__builtin_inff())

// Convert IEEE binary16 bits to binary32 without requiring half-precision instructions.
static inline float moe_router_score(uint16_t half)
{
    uint32_t sign = ((uint32_t)half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t fraction = half & 0x3ffu;
    uint32_t bits;
    if (exponent == 0u) {
        if (fraction == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((fraction & 0x400u) == 0u) {
                fraction <<= 1;
                e--;
            }
            bits = sign | ((uint32_t)(e + 127) << 23) | ((fraction & 0x3ffu) << 13);
        }
    } else {
        uint32_t e = exponent == 31u ? 255u : exponent + 112u;
        bits = sign | (e << 23) | (fraction << 13);
    }
    union { uint32_t bits; float value; } converted = { .bits = bits };
    return converted.value;
}
