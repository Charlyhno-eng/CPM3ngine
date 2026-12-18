#define _POSIX_C_SOURCE 200809L
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Offline conversion of the optional companion only. Never replace a model.
int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s DSpark.gguf DSpark-Q8_0.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    struct llama_model_params load = llama_model_default_params();
    load.n_gpu_layers = 0;
    load.lazy_mode = LLAMA_LAZY_MODE_ON;
    load.load_mode = LLAMA_LOAD_MODE_MMAP;
    load.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], load);
    if (!model || llama_model_dflash_variant(model) != LLAMA_DFLASH_VARIANT_DSPARK ||
            llama_model_n_embd(model) != 2048 || llama_model_target_layer_ids_n(model) != 5) {
        fputs("Expected the MiniCPM5-15B-A2.5B DSpark companion.\n", stderr);
        if (model) llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_model_free(model);
    const size_t size = strlen(argv[2]) + sizeof(".XXXXXX");
    char *tmp = malloc(size);
    if (!tmp) {
        llama_backend_free();
        return 1;
    }
    snprintf(tmp, size, "%s.XXXXXX", argv[2]);
    int fd = mkstemp(tmp);
    int status = 1;
    if (fd < 0) {
        perror("Creating draft file");
    } else {
        close(fd);
        struct llama_model_quantize_params params = llama_model_quantize_default_params();
        params.ftype = LLAMA_FTYPE_MOSTLY_Q8_0;
        params.pure = true;
        params.nthread = 4;
        if (llama_model_quantize(argv[1], tmp, &params) == 0) {
            if (link(tmp, argv[2]) == 0) status = 0;
            else perror("Saving draft file");
        }
        unlink(tmp);
    }
    free(tmp);
    llama_backend_free();
    return status;
}
