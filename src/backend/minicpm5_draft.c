#include "minicpm5_draft.h"
#include <stdlib.h>
#include <string.h>

enum { WIDTH = 2048, TAPS = 5, FEATURES = WIDTH * TAPS };
static const int32_t layers[TAPS] = {2, 8, 14, 20, 26};

struct MiniDraft {
    struct llama_context *target;
    struct llama_model *model;
    struct llama_context *context;
    struct llama_batch_ext *batch;
    float *features;
    int vocab;
};

void mini_draft_close(MiniDraft *d)
{
    if (!d) return;
    if (d->batch) llama_batch_ext_free(d->batch);
    if (d->context) llama_free(d->context);
    if (d->model) llama_model_free(d->model);
    free(d->features);
    free(d);
}

MiniDraft *mini_draft_open(const char *path, struct llama_model_params model_params,
                           struct llama_context_params params, struct llama_context *target,
                           struct ggml_threadpool *pool)
{
    const struct llama_model *base = llama_get_model(target);
    if (llama_model_n_embd(base) != WIDTH || llama_model_n_layer(base) != 28) return NULL;
    MiniDraft *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->target = target;
    d->vocab = llama_vocab_n_tokens(llama_model_get_vocab(base));
    d->model = llama_model_load_from_file(path, model_params);
    char anchor[16];
    if (!d->model || llama_model_dflash_variant(d->model) != LLAMA_DFLASH_VARIANT_DSPARK ||
        llama_model_n_embd(d->model) != WIDTH || llama_model_target_layer_ids_n(d->model) != TAPS ||
        memcmp(llama_model_target_layer_ids(d->model), layers, sizeof(layers)) ||
        llama_vocab_n_tokens(llama_model_get_vocab(d->model)) != d->vocab ||
        llama_vocab_mask(llama_model_get_vocab(d->model)) != 5 ||
        llama_model_meta_val_str(d->model, "dflash.sample_from_anchor", anchor, sizeof(anchor)) < 0 ||
        strcmp(anchor, "true")) goto fail;

    params.ctx_other = target;
    params.n_seq_max = 1;
    // Keep the optional draft cache bounded. Longer sessions continue on the target.
    if (params.n_ctx > 4096) params.n_ctx = 4096;
    d->context = llama_init_from_model(d->model, params);
    if (!d->context) goto fail;
    d->batch = llama_batch_ext_init(d->context);
    d->features = malloc((size_t)llama_n_ubatch(target) * FEATURES * sizeof(float));
    if (!d->batch || !d->features) goto fail;
    llama_attach_threadpool(d->context, pool, NULL);
    for (int k = 0; k < TAPS; ++k) llama_set_embeddings_layer_inp(target, layers[k], true);
    llama_set_embeddings_nextn(d->context, true, true);
    llama_set_causal_attn(d->context, false);
    return d;
fail:
    mini_draft_close(d);
    return NULL;
}

void mini_draft_reset(MiniDraft *d)
{
    if (d) llama_memory_clear(llama_get_memory(d->context), false);
}

bool mini_draft_commit(MiniDraft *d, int position, int count)
{
    if (position + count > (int)llama_n_ctx(d->context) ||
        count > (int)llama_n_ubatch(d->target) || count > (int)llama_n_ubatch(d->context)) return false;
    if (!llama_memory_seq_rm(llama_get_memory(d->context), 0, position, -1)) return false;
    // Copy only the accepted prefix of the last target batch.
    for (int k = 0; k < TAPS; ++k) {
        const float *layer = llama_get_embeddings_layer_inp(d->target, layers[k]);
        if (!layer) return false;
        for (int i = 0; i < count; ++i) {
            memcpy(d->features + i * FEATURES + k * WIDTH, layer + i * WIDTH, WIDTH * sizeof(float));
        }
    }
    llama_batch_ext_clear(d->batch);
    for (int i = 0; i < count; ++i) {
        const struct llama_embd row = {d->features + i * FEATURES, 1, FEATURES};
        const int id = llama_batch_ext_add_embd(d->batch, 0, row);
        const llama_pos pos = position + i;
        if (id < 0 || !llama_batch_ext_set_pos(d->batch, id, &pos) ||
                !llama_batch_ext_set_output_logits(d->batch, id, false)) return false;
    }
    if (llama_process(d->context, LLAMA_PROCESS_TYPE_DECODE, d->batch)) return false;
    llama_synchronize(d->context);
    return true;
}

int mini_draft_predict(MiniDraft *d, int position, llama_token *tokens, int count)
{
    if (position + count > (int)llama_n_ctx(d->context)) return 0;
    llama_batch_ext_clear(d->batch);
    for (int i = 0; i < count; ++i) {
        const llama_pos pos = position + i;
        const int id = llama_batch_ext_add_token(d->batch, 0, i ? 5 : tokens[0]);
        if (id < 0 || !llama_batch_ext_set_pos(d->batch, id, &pos) ||
                !llama_batch_ext_set_output_logits(d->batch, id, true)) return 0;
    }
    if (llama_process(d->context, LLAMA_PROCESS_TYPE_DECODE, d->batch)) return 0;
    const float *confidence = llama_get_embeddings_nextn(d->context);
    if (!confidence) return 0;
    int accepted = 0;
    for (int i = 0; i < count && confidence[i * WIDTH] >= 0.25f; ++i) {
        const float *scores = llama_get_logits_ith(d->context, i);
        if (!scores) break;
        int best = 0;
        for (int j = 1; j < d->vocab; ++j) {
            if (scores[j] > scores[best]) best = j;
        }
        tokens[++accepted] = best;
    }
    return accepted;
}
