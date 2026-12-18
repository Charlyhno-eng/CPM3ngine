// Included from x86/quants.c. Unpack each Q6_K block once for the
// positions sharing a projection. Keep the scalar kernel's reduction order.
void mini_project_many(int, int, const char *, size_t, int64_t, const void **, float **);
static inline __attribute__((always_inline)) void mini_dot_many(int N, int nb, const block_q6_K *x,
                                                                const void **ys, float **out) {
    __m256 acc[4] = {0};
    const __m512i lo_mask = _mm512_set1_epi8(15);
    const __m512i hi_mask = _mm512_set1_epi8(48);
    // Each scale covers 16 weights (eight adjacent pair sums).
    const __m512i indices =
        _mm512_set_epi64(0x0003000300030003, 0x0003000300030003, 0x0002000200020002, 0x0002000200020002,
                         0x0001000100010001, 0x0001000100010001, 0, 0);
    for (int i = 0; i < nb; ++i) {
        // Fetch two lines per 210-byte Q6_K block, including across adjacent rows.
        _mm_prefetch((const char *)((uintptr_t)(x + i) + 1024), _MM_HINT_T1);
        _mm_prefetch((const char *)((uintptr_t)(x + i) + 1152), _MM_HINT_T1);

        const __m128i scales = _mm_loadu_si128((const __m128i *)x[i].scales);
        __m512i total[4] = {0};
        for (int j = 0; j < 2; ++j) {
            // The two halves of high supply bit pairs 0/2 for a and 4/6 for b.
            const __m512i low = _mm512_loadu_si512(x[i].ql + 64 * j);
            const __m512i high =
                _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(x[i].qh + 32 * j)));
            const __m512i shifts = _mm512_set_epi64(2, 2, 2, 2, 4, 4, 4, 4);
            const __m512i a = _mm512_or_si512(_mm512_and_si512(low, lo_mask),
                                              _mm512_and_si512(_mm512_sllv_epi64(high, shifts), hi_mask));
            const __m512i b =
                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(low, 4), lo_mask),
                                _mm512_and_si512(_mm512_mask_srli_epi16(high, 0xffff0000, high, 2), hi_mask));
            for (int k = 0; k < 2; ++k) {
                const int offset = 8 * j + 4 * k;
                const __m512i index = _mm512_add_epi16(indices, _mm512_set1_epi16(offset));
                const __m512i factor =
                    _mm512_permutexvar_epi16(index, _mm512_castsi256_si512(_mm256_cvtepi8_epi16(scales)));
                for (int z = 0; z < N; ++z) {
                    const block_q8_K *y = ys[z];
                    const __m512i q8 = _mm512_loadu_si512(y[i].qs + 16 * offset);
                    total[z] = _mm512_dpwssd_epi32(total[z], _mm512_maddubs_epi16(k ? b : a, q8), factor);
                }
            }
        }
        for (int z = 0; z < N; ++z) {
            const block_q8_K *y = ys[z];
            const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
            const __m256i sums = _mm256_loadu_si256((const __m256i *)y[i].bsums);
            const __m256i bias = _mm256_slli_epi32(_mm256_madd_epi16(sums, _mm256_cvtepi8_epi16(scales)), 5);
            // Fold integer lanes before conversion to retain the AVX2 FMA order.
            const __m256i sum =
                _mm256_add_epi32(_mm512_castsi512_si256(total[z]), _mm512_extracti64x4_epi64(total[z], 1));
            acc[z] =
                _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(sum, bias)), acc[z]);
        }
    }
    for (int z = 0; z < N; ++z)
        *out[z] = hsum_float_8(acc[z]);
}
void mini_project_many(int count, int n, const char *weights, size_t stride, int64_t rows, const void **ys,
                       float **out) {
    for (int64_t r = 0; r < rows; ++r) {
        const block_q6_K *x = (const block_q6_K *)(weights + r * stride);
        switch (count) {
        case 2:
            mini_dot_many(2, n / 256, x, ys, out);
            break;
        case 3:
            mini_dot_many(3, n / 256, x, ys, out);
            break;
        case 4:
            mini_dot_many(4, n / 256, x, ys, out);
            break;
        default:
            abort();
        }
        for (int z = 0; z < count; ++z)
            out[z]++;
    }
}
