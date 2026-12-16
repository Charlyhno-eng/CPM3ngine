# MiniCPM5 performance

## Linux memory pressure, 2026-12-16

Keep demand-zero KV storage and on-demand input embedding reads. These changes
preserve the Q6_K weights, Q8_0 KV cache, context capacity, attention kernels,
sampler and conversation history. The welcome executable remains independent
of the engine.

### Measurement

Intel Core i7-1195G7, 4 physical cores, 8 logical CPUs, 15.4 GiB RAM, Linux,
NVMe, Release with native CPU instructions. The MiniCPM5-15B-A2.5B Q6_K
mapping competes with the desktop for RAM. The Linux file cache was left
intact. Results depend on memory pressure and do not predict cold storage
performance or gains on a machine that fits all weights comfortably.

Run the [benchmark](../linux.md#benchmark) in baseline, candidate, candidate,
baseline order. Each process runs one three-turn conversation.

```sh
./build/CPM3ngine-bench --model "$model" --threads 4 --context 32000 \
  --seed 2026 --max-tokens 64 \
  --prompt 'Explain how the Linux page cache works.' \
  --prompt 'Écris une courte histoire sur une île en hiver.' \
  --prompt 'Write a C function that reverses a linked list and explain it.'
```

Compare stdout byte for byte. Compute median decode rates across six turns
per build. Measure wall time from process launch until the first stdout byte,
including model opening. Read RssAnon from /proc/PID/status at that point.
It excludes file-backed weights. The benchmark's own first-token timer
starts after model opening.

### Results

All four runs emitted identical stdout. Every turn reached 64 tokens.

| Median | Baseline | Both changes |
| --- | ---: | ---: |
| Decode, tokens/s | 12.44 | 13.62 |
| Launch to first visible byte, seconds | 6.30 | 1.91 |
| Anonymous resident memory at first byte, MiB | 567.2 | 103.9 |

The median decode rate increased by 9.5%. Individual turn rates in run order
were 12.22, 11.59, 12.05 and 12.65, 12.80, 12.72 for the baseline, and
13.69, 13.87, 13.54 and 14.02, 12.59, 12.64 for the candidate.
Launch times were 7.21 and 5.39 seconds versus 2.05 and 1.76 seconds.
Major page faults per process fell from 10509 and 5806 to 1464 and 0.

A separate comparison with only demand-zero KV storage raised the median
from 12.09 to 13.17 tokens/s. The main reason to keep lazy embedding reads
is faster opening. Their independent effect on decode is uncertain.

### Implementation and checks

- The pinned CPU backend uses private aligned allocations for KV buffers.
  On Linux, discard whole pages with MADV_DONTNEED at initialization and
  reset. Clear both partial pages explicitly and fall back to ggml on
  failure. Untouched pages read as zero, including attention padding.
  The memory savings decrease as a conversation fills the cache.
- The patch in third_party marks the MiniCPM5 input embedding for lazy
  reads when the output projection has separate weights. This avoids
  MAP_POPULATE across the entire GGUF. llama.cpp still requests read-ahead
  for other tensors. Recheck both allocation and mapping assumptions when
  upgrading the pinned dependency.
- To test zero fills, nonzero fills, and partial pages without a model,
  build and run the Linux test below.

```sh
cmake --build build --target CPM3ngine-test-kv --parallel 4
./build/CPM3ngine-test-kv
```

### Exploratory runs

With 4096 context positions and only the first prompt, 4 threads delivered
13.53 tokens/s versus 11.73 with 3 and 11.41 with 8. Keep the existing
four-thread cap. Trials of an AVX-512 VNNI Q6_K dot product (13.48),
software prefetch (13.38), core affinity and alternative matrix chunk
sizes showed no convincing improvement over the native build. Discard
those changes. These short runs were screening tests under variable load.

### Forced context resets

The same prompts at 160 positions and 40 tokens per reply triggered resets
on turns two and three in both builds. Outputs matched in both run orders.
This small-context check showed a slowdown in median decode from 13.21 to
12.78 tokens/s, with candidate rates spanning 10.17 to 14.12. The default
chat result should not be extrapolated to frequent resets or tiny caches.
