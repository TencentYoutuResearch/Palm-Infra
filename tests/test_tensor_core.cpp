// The host model of a tensor-core multiply-accumulate. The cases are chosen so
// that round-to-nearest arithmetic gives a different answer in each one.
#include "kernels/cpu/tensor_core.h"

#include <cmath>
#include <cstdio>

static int failures = 0;

static void expect(const char* name, float actual, float expected) {
    if (actual == expected) {
        std::printf("  PASS: %s\n", name);
    } else {
        std::printf("  FAIL: %s: got %.9g, expected %.9g\n", name, actual, expected);
        ++failures;
    }
}

int main() {
    using mollm_tensor_core::accumulate;
    using mollm_tensor_core::dot;
    const float two24 = 16777216.0f, two26 = 67108864.0f;

    {
        const float left[] = {1.0f, 2.0f, -3.0f}, right[] = {4.0f, 0.5f, 1.0f};
        expect("small sums are exact", accumulate(0.0f, left, right, 3), 2.0f);
    }
    {
        // 2^24 + 3 needs 25 bits. Nearest-even rounding gives 2^24 + 4.
        const float left[] = {1.0f, 1.0f, 1.0f}, right[] = {1.0f, 1.0f, 1.0f};
        expect("the sum is truncated to 24 bits", accumulate(two24, left, right, 3), two24 + 2.0f);
        const float negative[] = {-1.0f, -1.0f, -1.0f};
        expect("negative sums keep their magnitude bits", accumulate(-two24, negative, right, 3), -two24 - 2.0f);
    }
    {
        // Each product is 1.5, below the 2^(26 - 25) quantum, and is dropped
        // before the addition. The exact sum 2^26 + 24 is representable.
        float left[16], right[16];
        for (int i = 0; i < 16; ++i) { left[i] = 1.5f; right[i] = 1.0f; }
        expect("products below the alignment quantum are dropped", accumulate(two26, left, right, 16), two26);
    }
    {
        // The alignment exponent comes from the operands (0 + 0), not from the
        // product 1.5 * 1.5 = 2.25. With the accumulator at 2^25 the quantum is
        // 1, so 2.25 contributes 2. Nearest rounding of 2^25 + 2.25 gives +4.
        const float left[] = {1.5f}, right[] = {1.5f};
        expect("the accumulator's exponent sets the quantum", accumulate(33554432.0f, left, right, 1), 33554432.0f);
        const float larger_left[] = {6.0f}, larger_right[] = {1.0f};
        expect("a product at the quantum survives", accumulate(33554432.0f, larger_left, larger_right, 1), 33554432.0f + 4.0f);
    }
    {
        const float zero_left[] = {0.0f, 0.0f}, right[] = {3.0f, -2.0f};
        expect("zero products leave the accumulator alone", accumulate(5.0f, zero_left, right, 2), 5.0f);
        expect("an empty step returns zero", accumulate(0.0f, zero_left, right, 2), 0.0f);
    }
    {
        // A chain of steps is the same as stepping by hand.
        float left[40], right[40];
        for (int i = 0; i < 40; ++i) { left[i] = 0.37f * float(i - 17); right[i] = 1.0f + 0.011f * float(i); }
        float manual = accumulate(0.0f, left, right, 16);
        manual = accumulate(manual, left + 16, right + 16, 16);
        manual = accumulate(manual, left + 32, right + 32, 8);
        expect("dot chains steps along K", dot(left, right, 40, 16), manual);
    }
    std::printf(failures ? "tensor core model: %d FAILED\n" : "All tensor core model tests passed!\n", failures);
    return failures ? 1 : 0;
}
