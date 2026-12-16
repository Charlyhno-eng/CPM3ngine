#include <ggml-backend.h>
#include <stdio.h>

void mini_kv_clear(ggml_backend_buffer_t buffer, uint8_t value);

int main(void)
{
    // Odd sizes exercise partial pages on both sides of the discard range.
    const size_t sizes[] = {511, 1048575, 1048576, 4194331};
    const uint8_t values[] = {0xa5, 0, 0xff, 0};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i) {
        ggml_backend_buffer_t buffer =
            ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), sizes[i]);
        if (!buffer) {
            return 1;
        }
        const uint8_t *bytes = ggml_backend_buffer_get_base(buffer);
        for (size_t j = 0; j < sizeof(values); ++j) {
            mini_kv_clear(buffer, values[j]);
            for (size_t k = 0; k < sizes[i]; ++k) {
                if (bytes[k] != values[j]) {
                    fprintf(stderr, "Incorrect byte at %zu of %zu after fill %u\n",
                            k, sizes[i], (unsigned)values[j]);
                    ggml_backend_buffer_free(buffer);
                    return 1;
                }
            }
        }
        ggml_backend_buffer_free(buffer);
    }
    return 0;
}
