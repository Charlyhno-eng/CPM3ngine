# MiniCPM5 performance

## MiniCPM5 engine comparisons and attention, 2026-12-17

Use the three-turn command below with MiniCPM5-15B-A2.5B Q6_K on the
i7-1195G7, native Release, four threads, 32000 context positions, seed
2026 and 64 tokens per reply. The baseline includes Q6_K prefetch.
All rates in this section measure single-conversation decode.

### Q8_0 attention

Keep the AVX-512BW path for 128-element Q8_0 value rows. Expand the signed
bytes to FP32 in registers, multiply by the block scale, then accumulate
with the attention weight using the original FMA order. This avoids
materializing a temporary FP32 row. Other widths, reference mode and
CPUs without the required instructions retain the original implementation.

| Three-turn run | Explanation | Story | Code |
| --- | ---: | ---: | ---: |
| Baseline | 13.12 | 13.10 | 12.86 |
| Fused | 13.54 | 13.71 | 13.42 |
| Fused | 13.88 | 13.54 | 13.88 |
| Baseline | 13.64 | 13.19 | 13.19 |

Median decode rose from 13.155 to 13.625 tokens/s (+3.6%). All four
stdout streams matched byte for byte. A local test comparing 10000
random Q8_0 rows against dequantization followed by the original vector
multiply-add matched bit for bit. A separate diagnostic profile measured
about 69 ms per token in matrix operations out of 75.5 ms total on the
first question. Even removing all other work would leave more than the
55.6 ms per token budget for 18 tokens/s with this matrix implementation.

The rebuilt binary repeated the short conversation at 13.49, 13.52 and
13.14 tokens/s versus 13.62, 13.33 and 13.19 for a final baseline.
Outputs matched. Including this pair, median decode across nine turns
per variant rose from 13.19 to 13.54 tokens/s (+2.7%).

For the longer prompt check, keep the same settings and replace the three
prompts and generation limit with these arguments.

```sh
--max-tokens 96 --prompt "Explain how this C code controls memory use and suggest two improvements. $(sed -n '209,318p' src/engine.c)"
```

Decode rates in run order were 11.19, 12.32, 12.16 and 11.23 tokens/s
(baseline, prototype, rebuilt candidate, baseline). Median decode rose
from 11.21 to 12.24 tokens/s (+9.2%). Median time to first token fell
from 20.38 to 16.10 seconds. All four replies were byte-identical.

The [speed test shared by OpenBMB](https://x.com/OpenBMB/status/2129045831974264865)
used an RTX 3080 and Q4 weights according to the
[original post](https://x.com/PaulGug/status/2128947448051569036).
Those results are excluded from the CPU comparisons.

### Draft verification

[SlenderEngine](https://github.com/rafid-dev/SlenderEngine) uses DSpark
for this architecture. With explicit permission, test the official
[862 MB BF16 drafter](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)
in a temporary benchmark build. Extract target layer inputs 2, 8, 14, 20
and 26. Propose up to seven tokens with a confidence cutoff of 0.45.
Sample each verified position with the original Q6_K sampler, discard
the suffix after a mismatch and roll back the cache. Include feature
injection, drafting and verification in elapsed time.

| Prompt | Q6_K alone (first baseline run) | With DSpark | Draft rounds |
| --- | ---: | ---: | ---: |
| Page cache | 13.12 | 8.06 | 49 |
| Winter story | 13.10 | 7.65 | 53 |
| Linked list | 12.86 | 11.17 | 20 |

On the explanation, fixed proposals of one, two and four tokens reached
8.96, 7.50 and 5.57 tokens/s. The seven-token trial took 3.18 seconds
just to draft the explanation. Batched verification produced different
text at the same seed. Reject this approach for this CPU. The temporary
probe did not establish quality equivalence. No draft weights are needed
by the application.

### Scheduling and prefetch

- Following [minicpm5-ikllama](https://github.com/yl01inve/minicpm5-ikllama),
  run consecutive single-row additions on one worker with a single
  barrier. Median 13.115 versus 13.025 tokens/s across six turns each.
  Drop the change given the small difference and run-to-run variation.
- Following the [QNM CPU kernels](https://github.com/WiTi4Bit/runtime-openbmb-MiniCPM5-15B-A2.5B/blob/HEAD/qnm_runtime.c),
  test L1 prefetch 420, 1024 and 1680 bytes ahead. Median rates over
  three turns were 12.44, 12.78 and 13.30 versus 13.39 for the two
  surrounding baseline runs combined. Retain the T1 hint.

## Q6_K weight prefetch and the 18 token/s target, 2026-12-16

Keep a T1 prefetch 1024 bytes ahead of each 210-byte Q6_K block in the
AVX-512BW path. This schedules reads across adjacent rows without changing
the arithmetic. A separate dense matrix scheduling shortcut showed no clear
benefit and was discarded.

Repeat the three-turn measurement below on the same i7-1195G7 with the
AVX-512 and expert changes in both builds. Use MiniCPM5-15B-A2.5B Q6_K,
four threads, 32000 context positions, seed 2026 and 64 tokens per turn.
In baseline, prefetch, prefetch, baseline order the median rose from
12.845 to 13.365 tokens/s (+4.0%). All stdout streams were byte-identical.
The baseline varied between runs, so this estimate has substantial uncertainty.

| Build | First conversation (tokens/s) | Second conversation (tokens/s) |
| --- | --- | --- |
| Without prefetch | 12.78, 12.44, 12.55 | 13.31, 12.91, 12.93 |
| With prefetch | 13.64, 13.45, 13.20 | 13.67, 13.28, 12.97 |

For a longer check, use the same settings with a single 256-token reply to
“Explique à un débutant comment un système Linux gère la mémoire virtuelle,
avec des exemples concrets.” The rebuilt candidate ran first at 12.98 tokens/s
and the baseline at 13.01. Outputs matched exactly. This single pair shows
no measurable sustained advantage on the longer reply.

Repeating the short conversation with the rebuilt executable gave 13.87,
12.94 and 13.18 tokens/s with prefetch versus 13.35, 13.15 and 12.97
without. Both matched the original text. Across all nine short turns per
variant the median was 13.28 versus 12.93 tokens/s (+2.7%). The gain in
the final pair alone was small.

### Remaining constraints

- Four physical cores gave the highest median sequential read rate among
  2, 3, 4, 5, 6 and 8 threads. The fastest individual prefetch trial
  reached 31.97 GB/s. A Vulkan read probe on the integrated Iris Xe
  reached 21.78 GB/s. Simultaneous reads slowed both processors.
  These are synthetic bandwidth measurements, not inference rates.
- To estimate speculative verification cost, a temporary benchmark build
  decoded the first prompt normally, then replayed its 64 reply tokens
  from the prompt KV state with logits at every position. Groups of
  2, 4, 8 and 16 verified 19.27, 23.92, 25.73 and 35.29 tokens/s.
  These rates exclude drafting, sampling and rejected tokens. For pairs,
  even a free draft would need an acceptance rate of at least 86.8%
  to deliver 18 tokens/s (2 × 18 / 19.27 − 1). The pinned model has
  no separate draft head. Keep ordinary single-token generation.

## Q6_K decode on AVX-512, 2026-12-16

Keep the AVX-512BW Q6_K dot product and direct scheduling of selected
expert rows during single-token decode. The kernel combines integer lanes
before the original eight-lane floating-point accumulation. Both changes
require AVX-512BW, AVX2 and FMA at compile time. Other builds retain the
upstream paths. The sampler, active experts, cache and weights are unchanged.

On the i7-1195G7 below, repeat the three-prompt command in the measurement
section with MiniCPM5-15B-A2.5B Q6_K, native Release, four threads, 32000
context positions, seed 2026 and 64 tokens per turn. With a warm file cache
and baseline, candidate, candidate, baseline order, median decode improved
from 12.62 to 12.94 tokens/s (+2.5%). Exclude earlier overlapping trials.

| Build | First conversation (tokens/s) | Second conversation (tokens/s) |
| --- | --- | --- |
| Baseline | 12.97, 12.60, 12.40 | 12.98, 12.64, 12.44 |
| Both changes | 13.35, 12.81, 12.74 | 13.13, 12.94, 12.93 |

All four stdout streams matched byte for byte. A local randomized check of
10000 dot products with 1 to 32 blocks matched AVX2 bit for bit. The gain
is small and these short measurements depend on machine load.

The GGUF tensor sizes imply about 2.08 GB of weights per token counting
16 of 160 experts per MoE layer and excluding the input embedding table.
Streaming those weights from RAM at 18 tokens/s would require about
37.5 GB/s. A separate four-thread sequential read probe over 512 MiB
peaked at 31.02 GB/s in seven trials. This suggests memory bandwidth
pressure. The probe does not establish a hardware limit.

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
