#ifndef MINI_DRAFT_H
#define MINI_DRAFT_H

#include <llama.h>

enum { MINI_PROPOSALS = 3 };
typedef struct MiniDraft MiniDraft;

MiniDraft *mini_draft_open(const char *path, struct llama_model_params model_params,
                           struct llama_context_params context_params, struct llama_context *target,
                           struct ggml_threadpool *pool);
void mini_draft_close(MiniDraft *draft);
void mini_draft_reset(MiniDraft *draft);
bool mini_draft_commit(MiniDraft *draft, int position, int count);
int mini_draft_predict(MiniDraft *draft, int position, llama_token *tokens, int count);

#ifdef MINI_VERIFY_ROUTER
void mini_set_verifying(struct ggml_threadpool *pool, bool enabled);
#else
static inline void mini_set_verifying(struct ggml_threadpool *pool, bool enabled)
{
    (void)pool;
    (void)enabled;
}
#endif
#endif
