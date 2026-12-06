#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

// Host model of one NVIDIA tensor-core multiply-accumulate with an FP32
// accumulator (mma.sync m16n8k16 for BF16 operands, m16n8k32 for E4M3).
//
// The DeepSeek V4.1 reference kernels compute their GEMMs with these
// instructions, and their results differ from a round-to-nearest FMA chain in
// the last bits. That is enough to move a softmax probability or an FP8
// activation code across a rounding boundary, so matching the reference
// element for element needs the same arithmetic.
//
// Fitted on GB10 against the reference kernels' own FP32 outputs (7680 BF16
// attention scores and 26880 E4M3 projection outputs, no mismatches):
//   1. the alignment exponent is the largest of the accumulator's exponent and
//      the operand exponent sums ea + eb of the non-zero products;
//   2. the accumulator and every exact product are truncated toward zero at
//      2^(exponent - 25);
//   3. the truncated terms are added exactly and the sum is truncated toward
//      zero to 24 significant bits.
// One call consumes the products of one instruction: 16 for BF16, 32 for E4M3.
namespace mollm_tensor_core {

inline int exponent_of(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const int field = static_cast<int>((bits >> 23) & 0xff);
    return field ? field - 127 : std::ilogb(value);
}

inline float accumulate(float accumulator, const float* left, const float* right, int count) {
    int exponent = accumulator != 0.0f ? exponent_of(accumulator) : INT_MIN;
    for (int i = 0; i < count; ++i) {
        if (left[i] != 0.0f && right[i] != 0.0f) {
            const int sum = exponent_of(left[i]) + exponent_of(right[i]);
            if (sum > exponent) exponent = sum;
        }
    }
    if (exponent == INT_MIN) return 0.0f;
    const double to_units = std::ldexp(1.0, 25 - exponent);
    double units = std::trunc(static_cast<double>(accumulator) * to_units);
    for (int i = 0; i < count; ++i)
        units += std::trunc(static_cast<double>(left[i]) * static_cast<double>(right[i]) * to_units);
    if (units == 0.0) return 0.0f;
    const int width = std::ilogb(units);
    if (width > 23) units = std::ldexp(std::trunc(std::ldexp(units, 23 - width)), width - 23);
    return static_cast<float>(std::ldexp(units, exponent - 25));
}

// A dot product as the chain of instructions a GEMM issues along K.
inline float dot(const float* left, const float* right, int count, int step) {
    float accumulator = 0.0f;
    for (int begin = 0; begin < count; begin += step)
        accumulator = accumulate(accumulator, left + begin, right + begin,
                                 count - begin < step ? count - begin : step);
    return accumulator;
}

}  // namespace mollm_tensor_core
