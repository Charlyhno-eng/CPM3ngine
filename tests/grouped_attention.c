#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill(float * row, int n)
{
    for (int i = 0; i < n; ++i) {
        row[i] = 4.0f * rand() / RAND_MAX - 2.0f;
    }
}

static int check(int cols, int threads, bool indexed, bool masked)
{
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){.mem_size = 8*1024*1024});
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 32);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, cols, 2);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 128, cols, 2);
    fill(q->data, 128*32);
    for (int i = 0; i < 2*cols; ++i) {
        float row[128];
        fill(row, 128);
        quantize_row_q8_0_ref(row, (block_q8_0 *)k->data + i*4, 128);
        fill(row, 128);
        quantize_row_q8_0_ref(row, (block_q8_0 *)v->data + i*4, 128);
    }

    // Duplicating the same mask per head forces the ordinary attention path.
    struct ggml_tensor * shared = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, cols);
    struct ggml_tensor * separate = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, cols, 1, 32);
    for (int i = 0; i < cols; ++i) {
        const float m = masked || i % 7 == 6 ? -INFINITY : -(i % 3)*0.125f;
        ((ggml_fp16_t *)shared->data)[i] = ggml_fp32_to_fp16(m);
    }
    for (int h = 0; h < 32; ++h) {
        memcpy((char *)separate->data + h*separate->nb[2], shared->data, ggml_nbytes(shared));
    }
    struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cols);
    for (int i = 0; i < cols; ++i) {
        ((int32_t *)rows->data)[i] = i % 11 == 9 ? -1 : cols - 1 - i;
    }
    if (!indexed) {
        rows = NULL;
    }
    struct ggml_tensor * a = ggml_flash_attn_ext_rows(ctx, q, k, v, shared, rows, 0.08838835f, 0, 0);
    struct ggml_tensor * b = ggml_flash_attn_ext_rows(ctx, q, k, v, separate, rows, 0.08838835f, 0, 0);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, a);
    ggml_build_forward_expand(graph, b);
    int failed = ggml_graph_compute_with_ctx(ctx, graph, threads) != GGML_STATUS_SUCCESS ||
                 memcmp(a->data, b->data, ggml_nbytes(a)) != 0;
    if (failed) {
        fprintf(stderr, "Attention mismatch for %d columns and %d threads (masked=%d)\n", cols, threads, masked);
    }
    ggml_free(ctx);
    return failed;
}

int main(void)
{
    ggml_cpu_init();
    srand(2026);
    return check(1, 1, true, false) || check(257, 3, true, false) ||
           check(1024, 4, true, false) || check(64, 4, true, true) ||
           check(512, 4, false, false);
}
