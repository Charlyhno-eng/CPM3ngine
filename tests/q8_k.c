#include "ggml-quants.h"
#include "ggml-cpu/quants.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    float input[4 * QK_K];
    block_q8_K expected[4], actual[4];
    srand(2026);
    for (int i = 0; i < 10000; ++i) {
        for (int j = 0; j < 4 * QK_K; ++j) {
            input[j] = ldexpf((float)rand() / RAND_MAX - 0.5f, i % 201 - 100);
        }
        // Opposite signs at equal magnitude, including ties across SIMD groups.
        if (i % 3 == 0) {
            input[i % QK_K] = 1;
            input[(i + 100) % QK_K] = -1;
        }
        if (i % 5 == 0) {
            memset(input + QK_K, 0, QK_K * sizeof(float));
        }
        // Unit scale makes half-integer rounding directly observable.
        if (i % 7 == 0) {
            input[2 * QK_K] = 127;
            for (int j = 1; j < QK_K; ++j) {
                input[2 * QK_K + j] = j - 127.5f;
            }
        }
        // The reference leaves block sums untouched for a zero block.
        memset(expected, 0, sizeof(expected));
        memset(actual, 0, sizeof(actual));
        quantize_row_q8_K_ref(input, expected, 4 * QK_K);
        quantize_row_q8_K(input, actual, 4 * QK_K);
        if (memcmp(expected, actual, sizeof(actual)) != 0) {
            fprintf(stderr, "Q8_K mismatch at iteration %d\n", i);
            return 1;
        }
    }
    return 0;
}
