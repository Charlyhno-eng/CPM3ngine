// Included by ggml-cpu/ops.cpp for single-token MiniCPM5 attention.
#if defined(__AVX512DQ__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX2__) && defined(__FMA__) && !defined(__AVXVNNIINT8__)
static bool mini_grouped_attention(const ggml_compute_params * params, ggml_tensor * dst) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float opts[3];
    memcpy(opts, dst->op_params, sizeof(opts));
    if (params->use_ref || params->nth > 8 || opts[1] != 0 || opts[2] != 0 ||
            dst->src[4] || dst->src[6] || dst->src[7] ||
            !mask || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 ||
            q->ne[0] != 128 || q->ne[1] != 1 || q->ne[2] != 32 || q->ne[3] != 1 ||
            k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
            k->ne[2] != 2 || v->ne[2] != 2 || v->ne[0] != 128 || dst->nb[1] != 128*sizeof(float)) {
        return false;
    }

    // Each KV head serves 16 query heads. Process four at a time so eight
    // independent groups can run without splitting the softmax reduction.
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto * rows = dst->src[5];
    const auto * indices = rows ? (const int32_t *) rows->data : nullptr;
    const int64_t columns = rows ? rows->ne[0] : k->ne[1];
    const auto * bias = (const ggml_fp16_t *) mask->data;
    for (int group = params->ith; group < 8; group += params->nth) {
        const char * keys = (const char *) k->data + (group/4)*k->nb[2];
        const char * values = (const char *) v->data + (group/4)*v->nb[2];
        alignas(64) float sums[4][128] = {};
        float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float norm[4] = {};
        block_q8_0 queries[4][4];
        for (int h = 0; h < 4; ++h) {
            quantize((const float *) ((const char *) q->data + (4*group+h)*q->nb[2]), queries[h], 128);
        }
        // A 512-bit dot product handles two independent 256-bit queries.
        __m512i pairs[4][2];
        __m512 scales[4][2];
        for (int j = 0; j < 4; ++j) {
            for (int p = 0; p < 2; ++p) {
                const auto & a = queries[2*p][j];
                const auto & b = queries[2*p+1][j];
                pairs[j][p] = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) a.qs)),
                    _mm256_loadu_si256((const __m256i *) b.qs), 1);
                scales[j][p] = _mm512_mask_blend_ps(0xff00,
                    _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(a.d)), _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b.d)));
            }
        }
        for (int64_t col = 0; col < columns; ++col) {
            const float m = GGML_CPU_FP16_TO_FP32(bias[col]);
            const int64_t row = indices ? indices[col] : col;
            if (m == -INFINITY || row < 0) {
                continue;
            }
            const auto * key = (const block_q8_0 *) (keys + row*k->nb[1]);
            const auto * val = (const block_q8_0 *) (values + row*v->nb[1]);
            __m512 dots[2] = {};
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i x = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) key[j].qs));
                const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(key[j].d));
                for (int p = 0; p < 2; ++p) {
                    const __m512i y = pairs[j][p];
                    const __m512i signed_y = _mm512_mask_sub_epi8(y, _mm512_movepi8_mask(x), _mm512_setzero_si512(), y);
                    const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(x), signed_y);
                    dots[p] = _mm512_fmadd_ps(_mm512_mul_ps(d, scales[j][p]), _mm512_cvtepi32_ps(dot), dots[p]);
                }
            }
            const __m256 acc[4] = {
                _mm512_castps512_ps256(dots[0]), _mm512_extractf32x8_ps(dots[0], 1),
                _mm512_castps512_ps256(dots[1]), _mm512_extractf32x8_ps(dots[1], 1)
            };
            float weight[4];
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) {
                __m128 sum = _mm_add_ps(_mm256_extractf128_ps(acc[h], 1), _mm256_castps256_ps128(acc[h]));
                sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
                // Round scaling before adding the mask, as in the one-head loop.
                const volatile float scaled = _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)))*opts[0];
                const float score = scaled + m;
                float scale = 1.0f;
                weight[h] = 1.0f;
                if (score > peak[h]) {
                    scale = expf(peak[h] - score);
                    peak[h] = score;
                    ggml_vec_scale_f32(128, sums[h], scale);
                } else {
                    weight[h] = expf(score - peak[h]);
                }
                norm[h] = norm[h]*scale + weight[h];
            }
            for (int j = 0; j < 4; ++j) {
                const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(val[j].d));
                for (int i = 0; i < QK8_0; i += 16) {
                    const __m128i bytes = _mm_loadu_si128((const __m128i *) (val[j].qs + i));
                    const __m512 x = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)));
                    for (int h = 0; h < 4; ++h) {
                        float * out = sums[h] + j*QK8_0 + i;
                        _mm512_store_ps(out, _mm512_fmadd_ps(x, _mm512_set1_ps(weight[h]), _mm512_load_ps(out)));
                    }
                }
            }
        }
        for (int h = 0; h < 4; ++h) {
            ggml_vec_scale_f32(128, sums[h], norm[h] == 0 ? 0 : 1.0f/norm[h]);
            memcpy((char *) dst->data + (4*group+h)*dst->nb[1], sums[h], sizeof(sums[h]));
        }
    }
    return true;
}
#else
static bool mini_grouped_attention(const ggml_compute_params *, ggml_tensor *) { return false; }
#endif
