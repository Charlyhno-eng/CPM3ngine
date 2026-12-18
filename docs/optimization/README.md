# MiniCPM5 performance

## Optional DSpark and shared Q6_K projections, 2026-12-18

Use the same i7-1195G7 on AC, native Release, four threads, Q6_K target,
hybrid experts and visible desktop as in the [chat tests](#visible-chat-and-the-18-tokens-target).
The optional [DSpark companion](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)
proposes tokens. Only the original target samples the text. A rejected
suffix is removed from the target KV cache before generation continues.
The Q8_0 companion file is 460,627,872 bytes. No weights are loaded
at the welcome screen.

### Verification and generation

Unpack a Q6_K weight block once for two to four activation vectors.
Use separate AVX-512 VNNI accumulators and the original reduction order.
Keep the single-position F32 router path during multi-position verification.
In the [recorded-prefix diagnostic](#replay-diagnostic) all 192 logit
vectors matched for each of the three group sizes. Median verification
rates for pairs and groups of four rose from 20.09 and 24.36 to 20.57
and 30.39 positions/s. Groups of three reached 26.50 positions/s.

Use the [three-turn prompts](#measurement) at context 32000, seed 2026,
64 tokens per reply. The following end-to-end decode rates include
drafting and rejected work. Each row represents one conversation.

| Configuration | Explanation | Story | Code |
| --- | ---: | ---: | ---: |
| BF16 companion, confidence 0.40, three proposals | 9.12 | 8.84 | 15.54 |
| Q4_0 companion, confidence 0.25, three proposals | 10.16 | 10.81 | 18.13 |
| Q8_0 companion, confidence 0.25, three proposals | 9.93 | 10.56 | 18.57 |
| Q8_0 companion, four proposals | 9.71 | 10.11 | 18.09 |
| Q8_0 companion, five proposals | 9.06 | 9.14 | 16.57 |
| Q8_0 companion, seven proposals, different text | 8.64 | 8.52 | 12.26 |
| Integrated reference, proposals off | 13.48 | 13.78 | 13.73 |
| Integrated Q8_0 companion, adaptive fallback | 12.43 | 13.75 | 18.47 |

Keep three proposals with a confidence threshold of 0.25. Disable proposals
for the rest of the reply if eight rounds yield fewer than 16 tokens.
With the Q8_0 companion before fallback, the three replies needed 50, 51
and 20 proposal rounds respectively. Low acceptance explains the cost
on prose. Leave DSpark opt-in. The [Linux guide](../linux.md#optional-dspark-proposals)
covers preparation. Run the fixed-seed comparison with

```sh
python3 tests/compare_draft.py --model "$model" --draft build/MiniCPM5-DSpark-Q8_0.gguf
```

All seven replies matched byte for byte at limits of 64, 7 and 128.
A separate five-prompt test with three interruptions and one context reset
also produced identical output with proposals enabled and disabled.
The separate 128-token code prompt slowed from 14.23 to 13.18 tokens/s.
These samples do not establish equivalence for all inputs.

In a separate diagnostic without adaptive fallback, the English prompt
`Explain how the Linux page cache works.` elicited a French reply.
At seed 2026, context 32000 and four threads, only 12 of 45 first
proposals matched the sampled text piece. The 64-token run reached
8.50 tokens/s with 1.382 s drafting and 5.972 s verifying. Increasing
proposal depth cannot recover rounds that fail on the first token.

### Visible application

Use the interactive Kitty protocol below. Exclude overlapping benchmark
processes. A prototype with Q8_0 proposals reached 18.49 tokens/s on
371 tokens of C code. The integrated version reached 16.79 on 337 code
tokens, 13.37 on 266 story tokens and 13.51 on 271 explanation tokens.
The earlier visible reference without proposals reached 13.53, 13.46
and 12.74 respectively. These independent generations used the default
chat sampler. The 18 tokens/s target remains open for sustained use.

## Weight traffic and batched verification, 2026-12-18

Use the [three-turn benchmark](#measurement) on AC, i7-1195G7, native
Release, MiniCPM5-15B-A2.5B Q6_K, four threads, context 32000, seed 2026
and 64 tokens per turn. Keep the display on and Codex visible. The
reference includes 75/25 hybrid scheduling and both T1 prefetches.

A temporary CPU graph timer on worker zero measured 189 single-token
steps, excluding the three prefills. Mean graph time was 71.76 ms
against a 55.56 ms budget at 18 tokens/s. Expert matrix operations took
36.82 ms, the vocabulary projection 7.06 ms, F32 matrices 1.30 ms,
other ordinary matrices 23.64 ms and remaining nodes 2.93 ms. These
times include synchronization. The uninstrumented binary was restored.

Test AVX-512 VPDPWSSD with two T1 lines 128 bytes apart. Median decode
rates in order were 13.66 (reference), 13.72 (1024-byte lead), 14.33
(1536), 14.45 (reference), 14.08 (768), 14.22 (2048) and 14.18
(reference). All conversations matched stdout byte for byte. No variant
beat both neighboring references. Keep the existing arithmetic.

### Reusing weights across positions

Read the GGUF shapes and trace the 16 selected expert IDs per MoE layer
during ordinary generation. Exclude the final-layer prompt selection.
Across adjacent pairs in the three replies, the mean union per layer was
23.35 experts. For four positions it was 34.26. The selected experts
account for 1,114,767,360 bytes out of 2,083,054,464 active weight bytes
per step, excluding the embedding lookup. Loading each distinct weight
once per pair would read about 2.60 GB instead of 4.17 GB.

### Replay diagnostic

Record all 192 sampled tokens and full logit vectors. In a separate
temporary benchmark, increase both context output limits to eight.
Feed the recorded tokens in groups, request logits at every position
and compare them with the sequential reference. Continue on the recorded
prefix regardless of the sampled result. Time only decode and synchronize
for the 63 post-prefill positions per reply. These rates exclude drafting,
sampling, rollback and rejected work and cannot be reported as chat speed.

| Group size | Median positions/s | Bit-identical logit vectors out of 192 |
| --- | ---: | ---: |
| 1 | 13.58 | 192 |
| 2 | 20.23 | 1 |
| 3 | 23.92 | 1 |
| 4 | 26.06 | 1 |
| 8 | 27.82 | 1 |
| 2 with sequential router | 20.09 | 192 |
| 4 with sequential router | 24.36 | 192 |

Hashing intermediate tensors located the first divergence at
`ffn_moe_logits-1`. In the temporary ggml-cpu.c build, bypass the first
`llamafile_sgemm` fast path in `ggml_compute_forward_mul_mat` for F32
router weights with ne00=2048, ne01=160 and ne11<=8. This retains
the single-position reduction order. Standard attention sufficed.
All sampled tokens matched with that change. Scope the router change to speculative verification only.
Changing ordinary short prefills could change the starting distribution.

At 20.09 verified positions/s a pair costs about 99.6 ms. A perfect
proposal has under 11.6 ms for all other work at the 18 token/s target.
Even at zero proposal cost, about 79% of one-token proposals must match.

## Visible chat and the 18 token/s target, 2026-12-18

Test the hybrid 75/25 build on the i7-1195G7 on AC with the display on
and the Codex terminal open throughout. Use MiniCPM5-15B-A2.5B Q6_K,
native Release and four threads. For live checks launch a fresh interactive
chat inside Kitty with the default sampler. Queue a question, capture the
ncurses output with script(1) and interrupt 22 seconds after submission.
Read the last displayed cumulative decode rate. Run the reference in table order and the candidate in reverse order.
The live samples use independent generations.

| Prompt topic | Reference tokens | Reference tok/s | Candidate tokens | Candidate tok/s |
| --- | ---: | ---: | ---: | ---: |
| Linux virtual memory for beginners | 253 | 12.74 | 282 | 13.91 |
| French winter island story | 271 | 13.46 | 280 | 13.89 |
| C linked list reversal with tests | 275 | 13.52 | 275 | 13.53 |

For controlled comparisons use the [three-turn benchmark](#measurement)
with redirected output, context 32000, seed 2026 and 64 tokens per turn.
Change only the prefetch hint in the AVX-512 Q6_K dot product. Median
rates for successive conversations were 13.12 (reference), 10.54 (NTA
at 1024 bytes), 13.96 (T2 at 1024), 14.33 (T1 at both 1024 and 1152)
and 14.05 (reference). Repeat the two-line candidate between references
to control for drift.

In the ABBA repeat, median decode across six turns per side rose from
14.020 to 14.295 tokens/s (+2.0%). All nine controlled conversations
matched the original stdout byte for byte. Keep the two T1 hints.
The live median rose from 13.46 to 13.89 tokens/s, but desktop activity
and response length varied. No run sustained 18 tokens/s.

A separate four-thread AVX-512 sequential read probe over 512 MiB
peaked at 34.91 GB/s in eight passes. Streaming 2.08 GB of weights per
token at 18 tokens/s would need 37.44 GB/s. Cache reuse and other memory
traffic affect this estimate. The probe does not establish a hard limit.

## Hybrid expert scheduling and display load, 2026-12-18

Enable hybrid scheduling for the single-token AVX-512 Q6_K expert path.
Divide the selected projection rows into roughly 16 tiles per worker,
with at least eight rows per tile. Assign three quarters of the rows
in contiguous spans rounded down to whole tiles. Claim remaining tiles
through the thread pool's atomic counter. Each row keeps its original dot
product and output slot. Other formats and prefill keep their old paths.

Run the [three-turn benchmark](#measurement) on AC, i7-1195G7, native
Release, MiniCPM5-15B-A2.5B Q6_K, context 32000, seed 2026, 64 tokens per
turn. With the Codex terminal visible, the earlier 50/50 adaptive split
gave median rates of 12.92, 13.94, 13.56, 13.08 and 10.89 tokens/s with
3, 4, 5, 6 and 8 threads respectively. At four threads, 25%, 50% and 75%
static shares with finer tiles gave 13.99, 14.05 and 14.31 tokens/s in
one conversation each. The 75% run ranged from 13.66 to 14.35.

Keep the screen on and minimize the separate Kitty window running Codex.
Its DRM render activity dropped from 7–9% to zero in five one-second
samples. Run static, hybrid, hybrid, static with four threads and no
affinity override. Decode rates in tokens/s:

| Scheduler | Explanation | Story | Code |
| --- | ---: | ---: | ---: |
| Static | 16.81 | 16.68 | 16.58 |
| Hybrid | 16.91 | 16.58 | 16.73 |
| Hybrid | 16.92 | 16.59 | 16.70 |
| Static | 16.81 | 16.71 | 16.59 |

Median throughput was 16.715 hybrid and 16.695 static. For a single
256-token reply to “Explique à un débutant comment un système Linux gère
la mémoire virtuelle, avec des exemples concrets.” hybrid ran first at
16.16 and static at 16.69. Outputs matched byte for byte in both tests.

Keep the requested 75/25 hybrid policy. It cleared 15 tokens/s under
lower display load. The comparison shows no clear scheduler speedup,
and the long reply was slower. These are redirected benchmark results.
The visible desktop workload can still bring throughput below 15.
## MiniCPM5 expert read-ahead, 2026-12-18

[Zunzuncito](https://github.com/mseri/zunzuncito/blob/fada88a62fbcb9f0c57dd885b45569d5ab6be9ae/lfm25.c#L926-L935)
overlaps the next expert chunk's I/O with computation. Test the same timing
idea for memory-mapped Q6_K weights using T1 cache hints for the first
1 KiB of each selected projection, in addition to the existing row prefetch.
Keep routing, quantization and arithmetic unchanged.

Run the [three-turn benchmark](#measurement) on AC, i7-1195G7, native
Release, MiniCPM5-15B-A2.5B Q6_K, four threads, context 32000, seed 2026,
64 tokens per turn. After warm-up run A B B A C C A. All seven stdout
streams matched byte for byte. Median decode tokens/s over six turns
per side, using the adjacent A runs as reference:

| Read-ahead timing | Reference | Candidate |
| --- | ---: | ---: |
| B. All selected experts before the activation barrier | 13.780 | 13.705 |
| C. Each worker's next expert before computing the current one | 14.040 | 14.025 |

Discard both variants. Neither improved warm decode. These measurements
do not assess disk streaming under a constrained RAM budget.
## Tarkh hybrid expert scheduling, 2026-12-18

Adapt [Tarkh's desktop scheduler](https://github.com/RubenTorney/tarkh/blob/da22d06d52ca565d2516dbdec007c58e049e956a/quanta_core/pool.hpp#L682-L691)
to single-token Q6_K expert projections. Assign half the rows in contiguous
spans, then distribute the rest through a shared atomic counter. Test 128-row
blocks and [MiniCPM5's adaptive size](https://github.com/RubenTorney/tarkh/blob/da22d06d52ca565d2516dbdec007c58e049e956a/quanta_core/minicpm5.hpp#L438)
applied to the flattened selected rows, max(8, rows / (4 × threads)).

Use the [three-turn protocol](#measurement) on AC, i7-1195G7, native Release,
MiniCPM5-15B-A2.5B Q6_K, four threads, context 32000, seed 2026, 64 tokens
per turn. Exclude one warm-up and share boundary baselines between ABBA
series. All ten measured conversations produced byte-identical stdout.
Median decode tokens/s across six turns per side follow.

| Block size | Baseline | Hybrid |
| --- | ---: | ---: |
| 128 rows | 13.250 | 13.065 |
| Adaptive, baseline drift from 13 to 17 tok/s | 15.410 | 14.745 |
| Adaptive, stable repeat | 17.050 | 17.055 |

Keep contiguous spans. The stable repeat showed a difference below the
benchmark's per-turn reporting resolution of 0.01 tok/s.

## LFM3ngine and Qwen4 CPU experiments, 2026-12-17

Use the [three-turn benchmark](#measurement) on the i7-1195G7 on AC power,
native Release, MiniCPM5-15B-A2.5B Q6_K, four threads, context 32000,
seed 2026, 64 tokens per reply. The baseline includes the vectorized
Q8_K conversion. Run each candidate twice between two baseline runs,
sharing the last baseline with the next comparison. All 13 conversations
produced byte-identical stdout. Rates are median decode tokens/s across
six turns on each side.

| Change | Baseline | Candidate |
| --- | ---: | ---: |
| LFM3ngine GFNI bit extraction in the Q6_K kernel | 13.520 | 13.250 |
| Qwen4 dynamic allocation of 128-row expert tiles | 13.580 | 13.505 |
| Direct expert row loops with a two-block down projection | 13.605 | 13.625 |
| NTA prefetch at the next 4 KiB page in addition to T1 | 13.680 | 13.350 |

Discard these four variants. The direct loop saved one indirect call per
row, but its 0.15% difference was smaller than run-to-run variation.
The other changes lowered median throughput. Keep the existing Q6_K
arithmetic, contiguous expert spans and 1 KiB prefetch distance.

### Grouped Q8_0 attention

Adapt the four-head traversal in Qwen4 and paired queries in LFM3ngine
to MiniCPM5. Each of the two KV heads serves 16 query heads. Read the
indexed cache in order, unpack each value once for four queries and
compute two independent query dots per AVX-512 VNNI instruction.
Keep the original FP32 reduction order and round the scaled score before
adding the mask. A prototype that fused the latter operations differed
on finite nonzero mask values. Early prototypes without row indices
fell back to ordinary attention on this GGUF and are excluded.

The kernel requires native AVX-512 BW, DQ, VL and VNNI, AVX2 and FMA.
Other layouts, reference mode, signed AVX-VNNI-INT8 targets and prompts
with multiple tokens use the existing paths. No persistent allocation
or model conversion is needed.

To compare the shared mask with equivalent masks duplicated across all
heads, run the following test. It checks the complete FP32 output,
including padding, negative row indices and fully masked inputs.

```sh
cmake --build build --target CPM3ngine-test-attention --parallel 4
./build/CPM3ngine-test-attention
```

Run grouped, baseline, baseline, grouped using the same settings above.
A separate debugger run hit the paired VNNI instruction during decode.
Each variant produced the same stdout for each prompt.

| Workload | Baseline tokens/s | Grouped tokens/s | Median change |
| --- | --- | --- | ---: |
| Three turns, 64 each | 13.85, 13.74, 13.62 / 13.84, 13.74, 13.44 | 13.79, 13.72, 13.65 / 13.85, 13.86, 13.72 | 13.740 → 13.755 (+0.1%) |
| Longer C prompt below, 96 tokens | 12.41, 12.47 | 12.47, 12.97 | 12.44 → 12.72 (+2.3%) |

For a longer history, run a single baseline then grouped pair with the
same settings and the following replacement arguments.

```sh
--max-tokens 96 --prompt "Explain how this chat application handles memory, model loading and conversation history. $(cat docs/architecture.md docs/linux.md)"
```

Decode rose from 11.06 to 11.99 tokens/s (+8.4%). First-token times were
43.53 and 43.63 seconds. Both replies matched byte for byte. Keep grouped
attention for longer contexts. The short-chat difference is negligible,
and the single guide pair gives limited evidence about the size of the
gain. The Q6_K weights, active experts, cache format and sampler are unchanged.

## Q8_K activation conversion, 2026-12-17

Use the [three-turn benchmark](#measurement) on the i7-1195G7, native
Release, four threads, MiniCPM5-15B-A2.5B Q6_K, context 32000, seed 2026,
64 tokens per turn. Both builds include the Q8_0 key and value paths.
Compare baseline, candidate, candidate, baseline in that order.

| Build | First conversation (tokens/s) | Second conversation (tokens/s) |
| --- | --- | --- |
| Baseline | 13.29, 13.50, 13.63 | 13.61, 13.76, 13.63 |
| Vectorized activation conversion | 14.00, 13.38, 13.33 | 13.83, 13.81, 13.72 |

Median decode rose from 13.62 to 13.765 tokens/s (+1.1%). The rebuilt
candidate reached 14.24, 13.40 and 13.31. On the 256-token French virtual
memory prompt below, candidate, baseline, baseline, candidate gave 13.13,
13.72, 13.29 and 13.76 tokens/s. The ordering reversed between pairs.
All corresponding replies matched byte for byte. The short-run gain is
small relative to variation and sustained improvement remains uncertain.

Keep the AVX-512BW conversion on compatible GNU-style x86 builds.
It preserves the first signed maximum in each 256-element block and
rounds the scaled floats to the nearest even integer. Other rounding
modes, zero, tiny and nonfinite peaks use the reference routine.
The weight format and KV cache are unchanged.

A temporary linker wrapper ran both functions in alternating order on
667440 calls with 1 to 8192 elements during the three-turn conversation.
All output bytes agreed. Summed timestamp counter ticks across workers
were 1125809464 for reference and 372194526 for the vectorized routine.
This measures conversion alone and includes timing overhead.

Run the standalone comparison on 40000 blocks, including signed ties,
half-integers and zeros, with these commands.

```sh
cmake --build build --target CPM3ngine-test-q8-k --parallel 4
./build/CPM3ngine-test-q8-k
```

Separately, splitting each selected expert across all workers gave
13.45/13.29/13.08 and 14.07/13.36/13.35 versus 13.26/13.32/13.09
and 13.62/13.72/13.63 in the same baseline-first sequence. Median
decode fell from 13.47 to 13.35 tokens/s. Discard that scheduling change.

## Q6_K decode and attention follow-up, 2026-12-17

Use the three-turn command in [Measurement](#measurement) on the same
i7-1195G7 with the current Q8_0 value path, native Release, MiniCPM5-15B-A2.5B
Q6_K, four threads, 32000 positions, seed 2026 and 64 tokens per turn.
Run each candidate twice, then repeat the baseline. Exclude an initial
warm-up that overlapped compilation. Rates are decode tokens/s.

| Change | First conversation | Second conversation | Median |
| --- | --- | --- | ---: |
| VNNI VPDPWSSD and three T1 lines 2100 bytes ahead | 13.54, 13.15, 12.99 | 13.36, 13.46, 13.32 | 13.34 |
| VNNI alone | 13.44, 13.33, 13.41 | 13.86, 13.49, 13.62 | 13.465 |
| One T1 line 4096 bytes ahead | 12.47, 13.37, 12.84 | 13.09, 12.99, 12.90 | 12.945 |

Baseline conversations in order were 13.59/13.47/13.96, 13.58/13.48/13.38
and 13.70/13.72/13.60 (overall median 13.59). All stdout streams matched
byte for byte. The VNNI accumulator also matched all eight lanes on 10000
random inputs spanning 1 to 32 blocks. Keep the existing Q6_K kernel and
1024-byte T1 prefetch. None of the three variants improved median decode.

### Q8_0 keys

Inline the 128-element Q8_0 key/query dot product in the attention loop
on AVX-512 VNNI + VL with AVX2 and FMA. Keep the same four integer dot
products, FP32 scale products, FMA order and horizontal reduction. Leave
the original call in place for reference mode, other types and widths,
other CPUs and builds with signed AVX-VNNI-INT8 dot products.

Use the longer code prompt below with the same settings and 96 generated
tokens. In baseline, candidate, candidate, baseline order, decode reached
12.37, 12.68, 12.59 and 12.46 tokens/s. Mean throughput rose from 12.415
to 12.635 tokens/s (+1.8%). All four replies matched byte for byte.
Keep this small improvement for longer inputs. Two runs per build give
limited evidence about its magnitude.

After rebuilding the application, repeat the short conversation in
candidate, baseline, candidate order. Rates were 12.99/13.33/13.05,
13.21/13.28/13.39 and 13.83/13.79/13.66 tokens/s respectively. All
outputs matched the original baseline. The short trials show no
consistent speedup.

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
