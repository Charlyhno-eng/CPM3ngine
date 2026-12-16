#define _GNU_SOURCE
#include <ggml-backend.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

void mini_kv_clear(ggml_backend_buffer_t buffer, uint8_t value);

// The pinned CPU backend allocates KV storage with ggml_aligned_malloc.
// Discard only complete private pages owned by this allocation. Linux
// supplies zeroes on demand, including for unread attention padding.
void mini_kv_clear(ggml_backend_buffer_t buffer, uint8_t value)
{
    const size_t size = ggml_backend_buffer_get_size(buffer);
    if (!value && size >= 1024 * 1024 &&
            ggml_backend_buffer_get_type(buffer) == ggml_backend_cpu_buffer_type()) {
        const long page = sysconf(_SC_PAGESIZE);
        unsigned char *base = ggml_backend_buffer_get_base(buffer);
        if (page > 0 && (size_t)page <= size / 2 && base) {
            const size_t prefix = (page - (uintptr_t)base % page) % page;
            const size_t tail = (size - prefix) % page;
            if (madvise(base + prefix, size - prefix - tail, MADV_DONTNEED) == 0) {
                memset(base, 0, prefix);
                memset(base + size - tail, 0, tail);
                return;
            }
        }
    }
    ggml_backend_buffer_clear(buffer, value);
}
