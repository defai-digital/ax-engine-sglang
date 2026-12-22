# Jetson Thor NVFP4 serving, December 17–22, 2026 (UTC)

The two hosts ran different models and runtimes. Every comparison below
uses the same host on both sides. The reference plugin is
`ccc5db30d3b8165be96168af24d628e47212c4fb`.

| Host | NVFP4 target | Drafter | SGLang | Route |
|---|---|---|---|---|
| df-thor-01 | RadixArk Qwen4-35B-A3B | RadixArk DFlash2, BF16 | `0.5.24.dev1+gcd1dc28` | Native DFLASH block verification |
| df-thor-02 | RadixArk Qwen3.8-27B | AutomatosX Tendem DFlash2 NVFP4 | `1.0.0` | AX FC1_DFLASH_TREE or native DFLASH with GDN replay |

Both hosts used a single SM110 GPU, driver 595.78, a 120 W power limit,
ARM64 Python 3.12.16, PyTorch 2.14.1+cu130, Triton 3.8.0, FlashInfer
0.7.4 and Transformers 5.19.0. Tendem uses NVFP4 MLP weights and BF16
attention and selector weights. Its pairing file requests 16 draft
positions including the anchor. The tree reports 32 verification
nodes. The mixed-traffic chain uses width eight. The Qwen4 target uses 30 GDN and ten QSA layers.
[Image and checkpoint fingerprints](../../docs/reports/data/2026-12-17-thor-nvfp4/inputs.json)
· [Design review and decisions](../../docs/decisions/2026-12-17-thor-nvfp4.md)

## Main results

For eight streaming clients requesting 128 tokens each, most of
the improvement came from the launch configuration. The table uses
paired cold starts on each host. The last column compares complete
sequences to the first control pass at the same concurrency.

| Change | HTTP tok/s | Gain | p95 time to first token | Identical replies |
|---|---:|---:|---:|---:|
| [Qwen4, FlashInfer draft and default admission to Triton, draft subset and immediate admission](#eight-slot-streaming-holdout-across-restarts) | 192.67 → 204.74 | 6.27% | 1,685–1,686 → 373–375 ms | 18/48 |
| [Tendem, minimal tree launch to Triton with batched trees and replay](#eight-slot-launcher-across-restarts) | 156.86 → 273.57 | 74.40% | 500–509 → 394–407 ms | 6/144 |

With identical launch settings, replacing the installed wheel alone
changed these servers' eight-client streaming rates by
[+0.37% on Qwen4](#matched-qwen4-launch-arguments) and
[−0.09% on Tendem](#matched-tendem-launch-arguments). The Tendem
comparisons above used the original 4,096 KV positions per slot.
The [current throughput launcher](#tendem-throughput-with-the-enlarged-kv-pool)
allocates 4,160 positions per slot and measured 274.18 tok/s at
eight clients. The extra [KV headroom](#occupancy-at-the-context-limit)
matters for full-length requests. The context remains 4,096 tokens.

For token-sensitive workloads, start with the deterministic settings.
At width eight, Qwen4 completed [88 numerical questions](#deterministic-draft-width-with-normal-eos)
in 45.16 s with eight clients versus 93.06 s in the earlier target-only runs
(**2.06×**). Every output ID matched on both passes. At eight clients
[Tendem with 17 prefill sizes](#tendem-with-17-prefill-sizes-and-normal-eos)
took 74.57 s versus 337.70 s for the target alone (**4.53×**).
Both scored 84/88 strict, but only [12/88 sequences matched](#target-only-answers).
Test the chosen configuration with your own prompt lengths and stopping rules.

## Choosing a launch

Export `TARGET` and `DRAFT` as paths to the local checkpoints.
Both launchers pass `--trust-remote-code`. Use trusted model
revisions and the matching runtime above. In a fresh shell with
the plugin installed, run the command from the repository root.
Replace the slot argument `8` with `4` for a four-slot server.

The commands below set a **1,792-token context for Qwen4** and
**4,096 for Tendem**, including the prompt and reply. Both turn
off radix caching. See the [8,192-token setup](#launching-at-8192-tokens)
for the larger KV pools and different prefill settings.

| Goal at eight slots | Script and arguments | What changes |
|---|---|---|
| Qwen4, throughput | `bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8` | Triton drafter, smaller draft vocabulary where eligible, non-atomic HC, short-context QSA, width four. The four-slot shortcut uses width six. Try [`--width 8`](#throughput-draft-width-with-normal-eos) for numerical answers with normal EOS. |
| Qwen4, repeatable greedy traffic | `QWEN4_TUNE_WIDTH=8 bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8` | Native HC and QSA, full head, deterministic operators. Change the assignment to `QWEN4_TUNE_WIDTH=4` for the short streaming test. The final argument sets the slot count. |
| Tendem, throughput | `bash benchmarks/sglang/run_tendem_thor.sh serve 8` | 512-token prefill chunks. The node count drops from 32 to 16 at five active requests. |
| Tendem, repeatable [greedy-only traffic](#tendem-with-sampled-peers) | `bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic` | Fixed 32 nodes, 64-token pages, 1,024-token chunks, [17 prefill sizes](#prefill-graphs-for-short-final-chunks) and 4,608 KV positions per slot. Compare with `deterministic-unchunked` if repeatability changes. |
| Tendem, [mixed traffic](#tendem-with-a-fixed-chain) | `bash benchmarks/sglang/run_tendem_thor.sh serve 8 mixed` | Width-eight DFlash2 chain with replay and a consistent greedy tie rule. Establish a new C1 reference. |

On the pinned Thor-01 build, try
[`AX_THOR_BF16_TILES=1`](#qwen4-with-smaller-bf16-tiles)
with the **deterministic** Qwen4 command. In four pairs per
setting at `11b0ccb`, width four went from 199.57 to 206.05
tok/s with eight streams. At width eight, continuous refill
took 45.19 → 44.53 s for the numerical questions. With the
[final wheel at `fea2200`](#qwen4-after-removing-the-tendem-option),
one pair per setting gave 200.12 → 206.21 tok/s and 45.18 →
44.50 s respectively. Within each pair only the flag changed.
All output tokens matched. The [first-token latency check](#first-token-latency-at-eight-clients)
found no consistent change in p95 TTFT across two additional pairs.

For greedy requests alongside sampled requests on Qwen4, also test
`AX_DFLASH_MIXED_GREEDY=1` at width four or eight on the deterministic
command. [Why mixed batches differ](#greedy-replies-in-a-mixed-batch).
These measurements concern fixed software and model revisions.
Repeating the same token IDs on one server does not establish equality
with target-only generation. Check both latency and answer quality on
your workload before adopting a throughput setting.

| Question | Where to look |
|---|---|
| What helped Qwen4? | [Choosing an eight-slot profile](#choosing-an-eight-slot-qwen4-profile) · [Half load](#qwen4-at-half-occupancy) · [Draft attention](#draft-attention-on-new-prompts) · [Width by slot count](#choosing-a-width-for-the-throughput-shortcut) · [First-token latency and throughput](#eight-slot-streaming-holdout-across-restarts) · [Long prompts](#qwen4-occupancy-at-the-context-limit) |
| What helped Tendem? | [Launcher changes](#what-the-launcher-changes) · [Eight slots](#eight-slot-launcher-across-restarts) · [Fixed tree sizes](#fixed-verification-trees-at-eight-slots) · [Larger pool](#tendem-throughput-with-the-enlarged-kv-pool) · [Long prompts](#full-occupancy-on-a-second-tendem-prompt-set) |
| Can I serve longer inputs? | [Stream overlap](#when-the-reply-streams-overlap) · [8,192-token comparisons](#testing-8192-token-requests) · [Commands](#launching-at-8192-tokens) |
| Where does GPU time go? | [Deterministic BF16](#deterministic-bf16-matrix-multiplications) · [Qwen4 GDN](#dense-gdn-verification-on-sm110) · [Tendem kernels](#tendem-kernel-times-with-eight-slots) |
| What repeated under load? | [Mixed traffic](#greedy-replies-in-a-mixed-batch) · [Constrained JSON](#completion-of-constrained-json) · [Sustained serving](#sustained-serving) · [Qwen4 tile options](#sustained-qwen4-runs-with-smaller-bf16-tiles) · [First-token tails](#first-token-latency-at-eight-clients) · [Million-token Tendem runs](#over-one-million-tokens-per-tendem-command) · [Cancellation and state reuse](#cancellation-and-state-reuse) · [Complete answers after stress](#repeating-complete-answers-after-cancellations-and-mixed-traffic) · [Tendem with sampled peers](#tendem-with-sampled-peers) |
| How long did complete answers take? | [Normal EOS on 88 questions](#time-to-finish-88-questions) · [Throughput widths](#throughput-draft-width-with-normal-eos) · [192 multilingual prompts](#qwen4-with-192-multilingual-questions-and-normal-eos) · [Smaller tiles with normal EOS](#smaller-tiles-on-192-multilingual-questions) |
| How did answers change? | [Qwen4 vs target](#qwen4-against-target-only-generation) · [Tendem vs target](#matching-the-target-only-server) · [Numerical checks](#numerical-checks) · [Target-only answers](#target-only-answers) |
| How can I repeat the tests? | [Commands](#reproducing-the-tests) · [Package](#package-verification) · [Device checks](#device-checks) |

## How to read the results

C1 through C8 denote the number of concurrent clients. Each server ran in a
separate process with a loopback client, seed 42, disabled radix cache
and FlashInfer autotuning off unless noted. The short streaming comparisons
use greedy decoding with 128 output tokens and EOS ignored. The complete
answer experiments use normal EOS and a stated output cap. Throughput is the total output token
count divided by total HTTP wall time for the listed passes. It includes
prefill, queueing and decoding. Model load, graph capture, warmups and
profiling are excluded. TTFT uses the first nonempty streaming chunk.
Some chunks contain several tokens. Per-pass p95 is the nearest-rank
percentile across requests.

Qwen4 uses `/v1/completions` with streamed token IDs. Each pass has eight
warmups and 24 timed requests. Screen and holdout use disjoint prompts.
Tendem uses `/generate` with interleaved code, math and chat prompts.
The screen takes the first eight prompts per family, and the larger
comparison takes indices 32 through 55 per family. Each concurrency
gets a separate 64-token warmup outside the timed set. Streaming clients
refill independently. Fixed groups wait for every response in one group
before issuing the next. Compare rows within the same protocol.

An exact match means every output token ID matched for the same prompt
and output length. The tables identify which client counts are compared. An exact match can reproduce a wrong
answer. Numerical scoring and cancellation tests are reported separately.

We excluded setup failures from timed comparisons. For example,
the first eight-slot Qwen4 capacity control used an older client
helper that lacked the target-only option. Both target-only timing
rows use completed runs. An initial profiler request lacked the
required authorization. Profiling used a separate server with an
administrative key. Two early ARM test snapshots omitted support
files used by the CPU suite. We reran with the benchmark, contract
and test fixtures present. Failures to load the model or execute the
selected backend are reported in the relevant sections.

## Qwen4 DFlash2

### Startup and repeatability

The reference with automatic MoE selection failed in TRT-LLM warmup with
`AttributeError: 'FusedMoE' object has no attribute 'g1_scale_c'`.
The AX native DFlash plan now selects FlashInfer CUTLASS for a single
CUDA SM110 Qwen4 NVFP4 MoE target when the runner is automatic. Target
detection works even when the draft config is unavailable. An explicit
runner still wins. Both working controls below set CUTLASS explicitly.
The candidate omitted the MoE and draft KV overrides and resolved the
same effective backends.

| Screen, width 4 | C1 tok/s | C2 tok/s | C4 tok/s | Repeated IDs at C1 / C2 / C4, out of 24 |
|---|---:|---:|---:|---|
| Original native HC | 60.28 | 94.50 | 133.73 | 1 / 1 / 0 |
| Original non-atomic HC | 59.26 | 96.29 | 145.16 | 24 / 24 / 24 |
| Non-atomic HC and short-context QSA | 59.53 | 95.55 | 145.16 | 24 / 24 / 24 |

The existing `AX_QWEN4_STABLE_HC=1` option selected all 81 target
mixers. The third row uses the first Thor port of short-context QSA,
before the paged index kernel. All 144 responses matched the non-atomic
control. Throughput was essentially unchanged. This comparison shows
why the stable HC control is useful. It gives no guarantee across
client counts, widths, scheduler orders or restarts.

### Built-in server warmup

Across the first 107 completed starts with
`--skip-server-warmup` recorded in their launch arguments, 78 logged
HTTP 200 for `/freeze_gc`. The other 29 logged a post-warmup warning
and a refused connection. The server still served the subsequent
requests. Timing a client warmup after readiness cannot repair the
missed background request.

Four pilot starts retained SGLang's built-in warmup. All four
logged HTTP 200 for `/freeze_gc` and finished their passes.
The two eight-slot deterministic starts, at widths four and eight,
matched the earlier 144 holdout responses at C1, C4 and C8. C8 rates
went from 199.26 to 199.09 and 190.92 to 191.02 tok/s respectively.
With stable HC and FlashInfer draft attention at width four, all
96 screen responses matched. At width six with the subset and
Triton draft attention, 48/48 C1 and 28/48 C4 replies matched the
first earlier pass. This comparison spans multiple development builds.

The Thor `ax-tune`, `thor-throughput` and `thor-deterministic` routes
keep the built-in warmup. In 407 subsequent installed-wheel launches
using the updated script, all 407 logged HTTP 200 and none logged
the warning. This count covers completed runs, including profiling
and diagnostics. Four additional starts failed the
[alignment check](#testing-8192-token-requests) before readiness.
Two reached HTTP 200 for `/freeze_gc` but their clients stopped.
One could not parse a sampled JSON reply and the other imported
an older benchmark module without the prompt selector. Both client
tests ran again after the harness fixes. We exclude startup time
from the throughput measurements.
[Startup log counts](../../docs/reports/data/2026-12-17-thor-nvfp4/warmup.json)

### Qwen4 prefill capture

We kept the drafter's own width of eight, four slots, FlashInfer draft
attention, stable HC, short-context QSA and the full draft head. Each
row is a separate server. The first and last used SGLang's automatic
set of 56 prefill sizes from 4 to 7,168. The other launches supplied
powers of two from 32 to the indicated maximum using
`--cuda-graph-bs-prefill`. We took the graph time and memory change
from SGLang's capture log. These figures cover the prefill graph
phase alone.

| Maximum | Capture s | Capture GB | C1 / C4 holdout tok/s | C1 / C4 p95 TTFT ms | C4 same IDs as first run |
|---:|---:|---:|---:|---:|---:|
| 7,168 | 43.17 | 5.24 | 67.66 / 140.75 | 362 / 1,133 | Reference |
| 256 | 3.47 | 1.14 | 70.87 / 133.24 | 367 / 1,102 | 33/40 |
| 512 | 3.90 | 1.66 | 70.17 / 132.93 | 363 / 1,105 | 33/40 |
| 1,024 | 5.46 | 1.85 | 69.07 / 136.96 | 367 / 1,115 | 31/40 |
| 7,168 | 41.31 | 5.57 | 67.65 / 140.96 | 362 / 1,137 | 35/40 |

The throughput columns use 128-token holdout replies. The last two
columns use a separate 16-token streaming test. We repeated or
truncated 20 holdout prompts to lengths from 32 to 1,767, grouped
them by length in fours, and ran the five groups twice in opposite
orders. TTFT includes all 40 requests per concurrency. Every C1
output matched its corresponding output on the first server.
The 256-token limit saved about 39 s and 4.3 GB of capture resources
relative to the mean of the two automatic starts. It also cost about
5.4% of C4 throughput on this configuration. The bounded setting
remains a benchmark option.
[TTFT by length](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)
· [Holdout timings](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Prefill with eight Qwen4 slots

We held the draft width at four, set immediate admission, ran the
target with FlashInfer and the draft with Triton, and enabled server
warmup. The throughput configuration used stable HC, short-context
QSA and the draft subset. The deterministic configuration used
native QSA and the full head. Every run used breakable prefill
graphs. The automatic eight-slot list contained 58 sizes up to
8,192. The smaller lists started at 32 and doubled at each step.

The two latency columns use different workloads. The first is a
pass of 24 holdout completions with 128 output tokens each. The
second uses `/generate` for 40 prompts of lengths 32–1,767, each
with a 16-token reply. Groups of eight drained before each new length
range. A second sweep reversed the order of the five groups. We
pool all 80 TTFT samples for the second p95 on each server.

| Mode | Maximum | Capture s / GB | C1 / C4 / C8 holdout tok/s | C8 holdout p95 ms | C8 length sweep p95 ms |
|---|---:|---:|---:|---:|---:|
| Throughput | 256 | 3.53 / 1.11 | 71.10 / 147.76 / 204.95 | 371 | 2,169 |
| Throughput | 1,024 | 4.35 / 1.88 | 70.47 / 150.79 / 215.28 | 374 | 2,175 |
| Throughput | 2,048 | 6.16 / 1.92 | 70.28 / 150.33 / 218.42 | 425 | 2,181 |
| Throughput | 4,096 | 7.74 / 3.21 | 70.39 / 150.40 / 216.12 | 442 | 2,270 |
| Throughput | 8,192 | 48.82 / 5.73 | 70.38 / 157.08 / 210.51 | 389 | 2,245 |
| Throughput | 256 | 3.49 / 1.44 | 71.03 / 147.28 / 204.47 | 367 | 2,186 |
| Deterministic | 256 | 4.19 / 1.43 | 56.45 / 138.37 / 200.08 | 453 | 2,648 |
| Deterministic | 4,096 | 7.99 / 2.84 | 56.23 / 137.58 / 198.05 | 521 | 2,768 |
| Deterministic | 1,024 | 4.84 / 1.51 | 56.30 / 137.75 / 198.78 | 450 | 2,638 |
| Deterministic | 256 | 4.17 / 1.34 | 56.32 / 138.14 / 200.20 | 455 | 2,652 |

On the throughput configuration, the 1,024 and 2,048 runs reproduced
20 and eight of the first 24 C8 holdout replies respectively. Both
256 starts agreed on all 24 at C8, but only 69/80 matched on the
separate length sweep. A larger graph can change both batching
and the arithmetic used for a given prompt.

The deterministic servers matched all 288 holdout replies to the
original deterministic reference at C1. In the length sweep all
480 comparisons with the first deterministic server matched at
the same concurrency. The two 256 starts averaged 200.14 tok/s at C8
and led the larger lists at each concurrency. The deterministic
shortcut retains `bounded`.
[Capture and TTFT samples](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)
· [Holdout results](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)
· [Deterministic reference](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)

### Eight-slot prefill choices in the launcher

We repeated the throughput test with the installed wheel and the
`ax-tune` launcher. All six starts used the same width-four Triton
draft, short-context QSA, stable HC, draft subset and one-slot
admission threshold. The graph limits ran in 256, 1,024, 2,048,
2,048, 1,024, 256 order. We reversed the client order on every other
start. Each rate pools two independent starts. The p95 range is across
the two 24-request holdout passes at C8.

| Maximum | C1 tok/s | C4 tok/s | C8 tok/s | C8 p95 TTFT ms | C8 matches to first 256 run | Strict answers |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 71.18 | 147.88 | 205.27 | 366–370 | 48/48 | 87/88 |
| 1,024 | 70.22 | 150.15 | 214.82 | 368–371 | 40/48 | 85/88 |
| 2,048 | 70.22 | 150.71 | 219.15 | 420–462 | 16/48 | 85/88 |

At each limit, all 72 replies from the second start matched the first
at the same concurrency. The 48/48 entry includes the reference pass.
The two larger limits each reproduced 69/80 outputs in the separate
C8 length sweep on each launch. The second 256 run reproduced 80/80.

The reverse half also ran 88 numerical questions in groups of eight
with up to 1,536 output tokens. Neither larger graph list reproduced
more than 13 of the 88 outputs at 256. Both larger lists gave the same
88 output sequences and lost the same two answers, `math-0012` and
`math-0209`. No answer hit the cap. The 256 run matched all 88
sequences from the earlier eight-slot check. Both larger settings
also passed 240-request cancellation tests with 68 observed aborts
each and the mixed-request checks.

The 2,048 limit gained 6.76% in saturated throughput but raised the
first-token delay and changed two numerical outcomes. We recommend
`bounded` (256) for the throughput recipe. The two larger graph
lists remain explicit `ax-tune` options.
[Launcher passes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)
· [Length sweep](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)
· [Numerical checks](../../docs/reports/data/2026-12-17-thor-nvfp4/answers-extended.json)

### Draft width

The screen varied width on the same four-slot server configuration,
restarting for each value. Width four ran before and after the 2–7
sweep. Width eight used the first short-context port and two passes.

| Width | C1 tok/s | C4 tok/s | C1 / C4 matches to the width-four control on the first pass |
|---:|---:|---:|---|
| 2 | 43.58 | 116.14 | 5 / 1 |
| 3 | 53.92 | 134.54 | 5 / 21 |
| 4 | 61.06, 59.73 | 145.60, 144.40 | 24 / 24 |
| 5 | 63.65 | 146.65 | 24 / 1 |
| 6 | 64.60 | 149.85 | 24 / 1 |
| 7 | 65.66 | 143.32 | 24 / 1 |
| 8 | 65.83 | 144.60 | 24 / 1 |
| 10 | 66.86 | 132.49 | 1 / 0 |
| 12 | 64.74 | 117.09 | 1 / 1 |
| 16 | 61.78 | 102.71 | 1 / 1 |

Width eight also measured 106.57 tok/s at C2. Same-width repeats
matched 24/24 at C1 and C2, and 15/24 at C4. Under the native width
selection, the user-override field `speculative_dflash_block_size`
can be null even though `speculative_num_draft_tokens` resolves to 8.
AX leaves this choice to the operator and drafter on Thor.
Widths 10, 12 and 16 were diagnostic overrides beyond the checkpoint's
block size. The one-client gain of 1.03 tok/s from 8 to 10 cost
12.11 tok/s at four clients. The tuning launcher stops at eight.
[Qwen4 pass receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

A second check used the installed wheel without the draft vocabulary
option. Each start ran C1, C2, C4, C4, C2 and C1. At C1 and C2 all 24
responses repeated exactly at each width. At C4, width six showed
drift even with non-atomic HC. Width eight had shown drift in the
earlier check and repeated cleanly on this one.

| Installed wheel, screen | C1 tok/s | C2 tok/s | C4 tok/s | C4 same-start repeats |
|---|---:|---:|---:|---:|
| Width 4 | 59.99 | 96.11 | 145.08 | 24/24 |
| Width 6 | 64.53 | 100.45 | 147.28 | 13/24 |
| Width 8 | 66.00 | 106.57 | 142.65 | 24/24 |

### Width on new prompts

Eight cold starts used a second set of 24 timed prompts and eight
warmup prompts. The order was reference, 4, 6, 8, 8, 6, 4, reference.
Each pair used C1/C2/C4 once in each order. The reference uses the
original stable HC implementation and explicit CUTLASS at width four.
Each candidate uses an installed wheel, automatic CUTLASS and draft
KV selection, short-context QSA and the full head.

| Width | C1 tok/s | C2 tok/s | C4 tok/s | C1 / C4 p95 TTFT (ms) | Same-width restart matches at C1 / C2 / C4 |
|---|---:|---:|---:|---|---|
| Reference 4 | 62.37 | 99.72 | 135.66 | 186–188 / 303–305 | 24 / 24 / 24 |
| 4 | 62.56 | 100.31 | 136.54 | 187–193 / 299–304 | 24 / 24 / 24 |
| 6 | 69.25 | 90.87 | 135.66 | 214–218 / 356–358 | 24 / 24 / 24 |
| 8 | 70.59 | 90.67 | 130.19 | 215–222 / 340–340 | 24 / 24 / 16 |

Width four matched the reference on all 144 responses. All 96 C1
responses from widths six and eight also matched the reference. At
C2 and C4, none of the 192 wider-block responses did. At C1, width
eight gained 12.8% over candidate width four, with about 30 ms more
time to first token. Width four did better at C2 and C4 on this set.
The screen's C2 gain at width eight did not generalize.

### Deterministic inference

On the Qwen4 build, the generic deterministic backend tried FA3
on SM110. Explicit FlashInfer attention got past that check, then
the HC projection failed in DeepGEMM at M=256, N=256, K=8,192.
With `--enable-deterministic-inference`, AX now defaults to FlashInfer
and sets `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` when
unset. This selects the batch-invariant Triton matmul. The generic
MoE fix applies here too. The launch leaves explicit overrides alone.

We restarted six times, running widths 4, 8, 6, 6, 8, 4. Each width
ran the 24 holdout requests at C1, C2 and C4 in both orders. Each
request produced 128 tokens. The launches relied on AX for attention,
MoE and the DeepGEMM switch. The short-context shortcut, stable HC
option and draft subset were off.

| Width | C1 tok/s | C2 tok/s | C4 tok/s | Matches to first width-4 C1 result |
|---|---:|---:|---:|---:|
| 4 | 52.20 | 83.58 | 131.74 | 144/144 |
| 6 | 57.20 | 89.97 | 137.39 | 144/144 |
| 8 | 58.58 | 90.44 | 134.46 | 144/144 |

All 408 subsequent responses matched the first 24 token for token
across restarts, request counts and widths. The first width-four
launch differed from the non-atomic HC control on all 72 responses
at matching client counts. Reproducibility here describes this model,
runtime and workload. It does not establish autoregressive parity.
[Deterministic runs](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)

### Deterministic target with Triton draft attention

We then changed only the draft attention backend. Target attention
stayed on FlashInfer with batch-invariant operators. The table shows
one separate Triton server per width, full vocabulary, four slots and
the same holdout. Each server ran C1, C2 and C4, in reverse order at
width eight.

| Width | C1 tok/s | C2 tok/s | C4 tok/s | C4 p95 TTFT | Matches to first deterministic result |
|---|---:|---:|---:|---:|---:|
| 4 | 56.45 | 88.95 | 138.92 | 307 ms | 72/72 |
| 6 | 61.48 | 95.31 | 143.15 | 355 ms | 72/72 |
| 8 | 62.65 | 95.80 | 140.90 | 334 ms | 72/72 |

All 216 responses matched the original width-four C1 result by
prompt. The deterministic shortcut now uses Triton draft attention by
default. Use `thor-deterministic auto` to reproduce automatic selection
on the tested day-0 build. The explicit `flashinfer` choice also
remains available.

Four additional starts used the installed wheel through
`thor-deterministic` without a slot argument. The inherited shell
requested eight slots, stable HC, short QSA, stable top-k and the
opposite draft backend. All four servers had four slots. The
automatic width-eight draft used FlashInfer at 58.63 / 90.70 / 134.63
tok/s, while the explicit Triton draft reached 62.63 / 95.54 / 140.22
at C1 / C2 / C4. Widths six and four with Triton reached 143.19 and
138.72 at C4. All 288 outputs matched the initial deterministic C1
reference. The Triton width-eight start passed the 320-request turnover
test with 89 confirmed cancellations.
[Installed deterministic runs](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)

### Eight-slot deterministic inference

Six additional launches used immediate admission, eight slots,
16,384 KV tokens and the same 1,792-token context. Every server ran
C1, C4 and C8 in one of the two directions. All 432 responses matched
the original four-slot deterministic reference at C1.

| Width | C1 FlashInfer → Triton | C4 FlashInfer → Triton | C8 FlashInfer → Triton | C8 p95 TTFT ms |
|---:|---:|---:|---:|---:|
| 4 | 52.38 → 56.60 | 132.11 → 138.73 | 195.05 → 199.26 | 473 → 451 |
| 6 | 57.20 → 61.71 | 136.73 → 143.40 | 192.17 → 196.87 | 465 → 454 |
| 8 | 58.26 → 62.85 | 133.87 → 140.74 | 183.74 → 190.92 | 471 → 450 |

Rates are output tok/s. Each row changes only draft attention.
Width eight led at C1, width six at C4 and width four at C8.
Use `thor-deterministic triton 8` for the eight-slot launch.
The last argument is the slot count. `QWEN4_TUNE_WIDTH` selects
the draft width separately.

### Running the deterministic eight-slot command

We repeated four cases with the installed wheel and the benchmark
launcher. The shell started with four slots, small prefill buckets,
FlashInfer draft attention and stable Top-K exported. We requested
eight slots and the desired draft backend on the command line.
All four processes exposed eight decode sizes and bounded prefill
sizes 32, 64, 128 and 256. The built-in warmup completed on each.
These timed passes use the streaming completions client.

| Draft backend | Width | C1 tok/s | C4 tok/s | C8 tok/s | Exact vs four-slot C1 |
|---|---:|---:|---:|---:|---:|
| Triton | 4 | 56.52 | 138.07 | 199.55 | 72/72 |
| Triton | 6 | 61.48 | 143.19 | 197.28 | 72/72 |
| Triton | 8 | 62.56 | 140.37 | 189.89 | 72/72 |
| FlashInfer | 4 | 52.46 | 132.83 | 194.89 | 72/72 |

The width-four Triton run then processed 360 stress requests without
client errors. The server observed all 98 requested aborts after the
first response chunk. Its small mixed test repeated 8/8 greedy replies.
The [larger mixed test](#greedy-replies-in-a-mixed-batch) finds cases
that this control misses.
[Per-pass digests](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)
· [Stress and mixed checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Qwen4 against target-only generation

The deterministic target with all plugins disabled used FlashInfer
attention, FlashInfer CUTLASS MoE, BF16 KV, page size 64, context
1,792 and prefill graph sizes 32 through 256. DFlash2 used the
same target settings with width four and Triton draft attention.
Each four-slot launch had 8,192 KV tokens. The client ran C1, C4,
C4 and C1 in that order with 24 timed requests per pass. Output
comparisons use the first target-only C1 pass on the same workload.
Each rate pools two passes. This compares complete decoding routes.

| Four-slot workload | Clients | Target only tok/s | DFlash2 tok/s | Change | DFlash2 matches |
|---|---:|---:|---:|---:|---:|
| Screen | 1 | 30.32 | 56.16 | +85.24% | 48/48 |
| Screen | 4 | 93.02 | 135.51 | +45.67% | 48/48 |
| Holdout | 1 | 30.39 | 56.39 | +85.57% | 48/48 |
| Holdout | 4 | 93.48 | 138.35 | +48.00% | 48/48 |

All target-only repeats matched too. These are 48 unique prompts,
each with 128 generated tokens and EOS ignored. The results apply to
the deterministic configurations and this runtime. The [throughput
profile](#choosing-a-width-for-the-throughput-shortcut) can change
responses.

For the eight-slot holdout we doubled the KV limit to 16,384 and
set the admission threshold to one free slot on both sides. We
compared the [four installed runs](#running-the-deterministic-eight-slot-command)
and another launch with automatic draft attention to a fresh
target-only process. Each row uses one pass per client count. The
target-only C1 hash matched the four-slot holdout.

| Eight-slot holdout | C1 tok/s | C4 tok/s | C8 tok/s | C8 change | IDs vs target C1 |
|---|---:|---:|---:|---:|---:|
| Target only | 30.22 | 94.69 | 154.28 | — | 72/72 |
| Automatic draft, width 4 | 52.11 | 131.11 | 194.04 | +25.77% | 72/72 |
| FlashInfer draft, width 4 | 52.46 | 132.83 | 194.89 | +26.32% | 72/72 |
| Triton draft, width 4 | 56.52 | 138.07 | 199.55 | +29.34% | 72/72 |
| Triton draft, width 6 | 61.48 | 143.19 | 197.28 | +27.87% | 72/72 |
| Triton draft, width 8 | 62.56 | 140.37 | 189.89 | +23.08% | 72/72 |

These 360 DFlash2 comparisons reuse 24 prompts. For a separate
evaluation with ordinary stopping and a longer output cap, see
[target-only answers](#target-only-answers).

In a separate eight-slot target-only control we ran the 24 holdout
prompts with five companion patterns in both orders. All 240 greedy
outputs matched the target's own serial replies, whose digest also
matched the four-slot deterministic DFlash2 reference. The
[mixed-batch experiment](#greedy-replies-in-a-mixed-batch) tests
how this result changes with DFlash2 verification.
[Target-only and speculative passes](../../docs/reports/data/2026-12-17-thor-nvfp4/ar-parity.json)
· [Mixed control](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-greedy.json)

### Deterministic QSA fallback control

In eight more eight-slot starts, we set `AX_QSA_SHORT_CONTEXT`
directly on the AX server. The deterministic launcher clears this flag,
so these comparisons used the equivalent explicit launch settings.
The day-0 indexer uses a different top-k implementation when
batch-invariant operators are enabled. The existing AX guard reported
a native fallback on all four starts with the flag set. The other
four did not request the shortcut. The target used FlashInfer and the
draft used Triton throughout.

| Width | Requested | Actual | C1 / C4 / C8 tok/s | Holdout vs C1 | 16-token length sweep |
|---:|---|---|---:|---:|---:|
| 4 | Off | Native | 56.50 / 138.66 / 200.03 | 144/144 | 320/320 |
| 4 | On | Native | 56.39 / 138.37 / 199.80 | 144/144 | 320/320 |
| 8 | Off | Native | 62.60 / 140.28 / 190.54 | 144/144 | 320/320 |
| 8 | On | Native | 62.61 / 140.63 / 191.08 | 144/144 | 320/320 |

Each width used off, on, on, off in cold-start order, reversing the
concurrency order on alternate starts. Every holdout pass used the
same 24 prompts and 128 output IDs. The length sweep compared against
the earlier deterministic prefill reference with the same input length,
iteration and concurrency. The largest absolute throughput difference
was under 0.3%. These are controls for run-to-run variation.
[Holdout passes](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)
· [Prefill checks and fallback reasons](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)

### Checking the deterministic index order

For the next experiment we used a diagnostic build of the plugin.
The pinned deterministic QSA implementation calls FlashInfer 0.7.4's
ragged top-k with smaller-index tie breaking. We first exercised that
native operator with zero and nonzero row starts, random, descending,
equal, masked and NaN scores, lengths 0–512, and row counts including
32, 33, 256 and 257. All 120 cases (16,100 intervals) produced
ascending relative indices followed by −1 padding in eager execution
and graph replay. Changing the lengths and replaying again also
matched. At length 513, a strictly increasing row correctly excluded
the first ID. The shortcut would have failed on this longer interval.

A second check ran the native and candidate indexers on the same
forward. It returned the native indices to the model. Counters on
the device accumulated differences between those indices and the
candidate values, with a reading before the workload to exclude
warmups and graph capture. The physical request table was 1,863
tokens wide. All ten QSA layers participated, with up to 8,051
prefill rows and 64 target verification rows per forward.

| Draft width | Expanded prefill entries | Deferred verification entries | Unequal entries | Indexer calls |
|---:|---:|---:|---:|---:|
| 4 | 2,173,731,840 | 44,646,400 | 0 | 12,890 |
| 8 | 2,173,731,840 | 70,369,280 | 0 | 10,620 |

The 4,462,479,360 entries include padding. Of these, 984,579,650
were valid indices. The diagnostic maintains native index keys, so
this check alone cannot establish the effect of skipping their
updates for the lifetime of a request. It also cannot estimate
serving speed. Those measurements use separate launches.
[Ragged fixtures and per-mode counters](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)

### Skipping deterministic index scoring on the server

We removed the batch-invariant guard **only in the diagnostic wheel**.
For each width, the eight-slot server ran four times in native, skip,
skip, native order, without the index comparison hook. We reversed
the concurrency order halfway through. Each cell pools two starts.

| Width | Clients | Native tok/s | Skip tok/s | Change |
|---:|---:|---:|---:|---:|
| 4 | 1 | 56.50 | 56.56 | +0.10% |
| 4 | 4 | 138.45 | 138.96 | +0.37% |
| 4 | 8 | 199.76 | 200.88 | +0.56% |
| 8 | 1 | 62.71 | 62.87 | +0.26% |
| 8 | 4 | 140.84 | 140.97 | +0.09% |
| 8 | 8 | 191.19 | 191.51 | +0.17% |

All 576 holdout replies matched the initial deterministic reference.
All 1,280 length-sweep replies matched the corresponding outputs from
the deterministic prefill test. The pooled p95 TTFT on those 16-token
replies at C8 fell from 2,643 to 2,615 ms at width four and from 2,607
to 2,587 ms at width eight. A throughput change under 1% does not
justify allowing an additional mode to skip index-key updates. The
shipping deterministic path retains the native indexer.
[Server passes](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)
· [Per-length timing](../../docs/reports/data/2026-12-17-thor-nvfp4/prefill.json)

### Deterministic inference with a reduced draft vocabulary

The production planner excludes stable-HC draft vocabulary reduction
from deterministic inference. A separate diagnostic build lifted
that check for explicit deterministic inference on this host. It
still excluded on-policy targets. We kept eight slots, immediate
admission, FlashInfer target attention, Triton draft attention,
bounded prefill, the non-atomic HC flag and native QSA fixed. The
measured SGLang build already avoids the atomic mixer in deterministic
mode. We changed only the draft head. The release shortcut keeps
the full vocabulary.

| Width | Clients | Full tok/s | Subset tok/s | Change |
|---:|---:|---:|---:|---:|
| 4 | 1 | 56.26 | 58.00 | +3.09% |
| 4 | 4 | 137.94 | 140.68 | +1.99% |
| 4 | 8 | 199.70 | 201.60 | +0.95% |
| 8 | 1 | 62.74 | 64.45 | +2.72% |
| 8 | 4 | 140.99 | 142.04 | +0.75% |
| 8 | 8 | 190.66 | 191.84 | +0.62% |

Each width had four cold starts, full, subset, subset and full.
The last two ran the client counts in reverse order. All 576
responses matched the earlier deterministic C1 result by holdout
prompt. At C1, moving from width four to width eight gained more than
changing the head. At C8, neither head change reached 1%.

We also instrumented the diagnostic build at widths four, six and
eight. It alternated graph types at batch sizes 1–8 and included
mixed, sampled, constrained and excluded-token requests. Across
2,718 replays, all 2,838,626,560 retained BF16 scores and 305,360
selected scores agreed with the full projection on the same input.
All three runs switched to the subset after the excluded token fell
out of the history window. A retained-column check cannot prove
that the full head's best candidate always lies in the subset.
[Pass and comparison receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/determinism.json)



### Transfer to longer and multilingual questions

The diagnostic build also served 192 new prompts, disjoint from
the screen and holdout. The generator combined 24 topics with
eight tasks on count sequences. The tasks included code, arithmetic,
databases, summaries and explanations in English, Traditional Chinese,
Spanish and Japanese. We rendered the target chat template with
thinking disabled. The two groups of 96 covered 95–692 and 95–691
input tokens. In each group, 72 prompts had an eligible initial
64-token history. This measures the starting condition, before any
generated tokens enter the window.

For each width we repeated the four-start comparison. Each pass
used 128 output tokens per prompt, with one eight-request warmup
before the two groups. All 4,608 replies, including the 192 reference
sequences, matched the first width-four full-head C1 output by
prompt. This is a comparison within DFlash2. We did not grade the
generated answers to these questions.

| Width | Clients | Full tok/s | Subset tok/s | Change |
|---:|---:|---:|---:|---:|
| 4 | 1 | 57.48 | 58.58 | +1.92% |
| 4 | 4 | 135.68 | 136.51 | +0.61% |
| 4 | 8 | 191.13 | 190.79 | −0.18% |
| 8 | 1 | 63.88 | 65.05 | +1.83% |
| 8 | 4 | 136.39 | 137.51 | +0.82% |
| 8 | 8 | 184.69 | 184.32 | −0.20% |

The gains narrowed as concurrency increased. At eight clients the
subset had no measurable advantage at either width. These results
support keeping the deterministic launcher on the full draft head.
[Input and output digests and timings](../../docs/reports/data/2026-12-17-thor-nvfp4/unseen.json)


### Greedy replies in a mixed batch
The holdout also served as a separate mixed-request check. Four calls
to `/generate` each sent six of the 24 prompts with two companions
in the same request. Then we reversed the rows within each group.
The 24 greedy prompts used 128 new tokens with EOS ignored. We checked
request IDs, prompt lengths, uncached prefill, completion lengths
and speculative verification. Each greedy output was compared with
the earlier serialized deterministic reference.

With width four, stable HC, deterministic inference and Triton draft
attention, every greedy reply matched beside a grammar request or a
prompt containing an ID outside the draft subset. With sampled
companions at temperature 0.8, top-k 20 and top-p 0.9, only **13/24**
matched in each order. The full and experimental reduced draft heads
produced the same 11 failing prompt indices and first differences.
Three of those replies differed at the second generated token. None
differed at the first token. Resetting the draft vocabulary alone
would leave the failure in place.

At width eight the full head matched 23/24 in each order with sampled
companions. The reduced head matched 23/24 and 21/24. With either
width, the reduced-head selector only permits a subset on an
all-greedy batch. A sampled companion changes which verification
code runs while active. The sampled requests can also leave before
the greedy requests finish.

[Companion results](../../docs/reports/data/2026-12-17-thor-nvfp4/unseen.json)


### Tie order during verification

We repeated the test with native HC, native QSA, the full draft
vocabulary and the deterministic target. Each server first generated
a fresh C1 reference on the same 24 prompts. All five references
matched the previous deterministic reference. Each table cell counts
identical **greedy** sequences out of 48 across both row orders.
The two companions in each eight-row group used the stated settings.

| Selector run | Greedy | k=20, p=0.9 | Untruncated | Leave early | k=2, p=1 |
|---|---:|---:|---:|---:|---:|
| Native width 4, Triton | 48 | 26 | 26 | 40 | 26 |
| Native plus counters | 48 | 26 | 26 | 40 | 26 |
| Diagnostic fix, width 4, Triton | 48 | 48 | 48 | 48 | 48 |
| Diagnostic fix, width 8, Triton | 48 | 48 | 48 | 48 | 48 |
| Diagnostic fix, width 4, FlashInfer | 48 | 48 | 48 | 48 | 48 |

All sampled companions ran at temperature 0.8. Untruncated means
`top_k=-1, top_p=1`. The early departures used k=20 and p=0.9
for four tokens. All others requested 128.

In this build an all-greedy batch uses `torch.argmax`. A batch with
a sampled request can instead pass every row through the sampling
selector. A greedy row then competes for one place in a top-k
calculation. Two tokens with the same highest score can trade places.
In the instrumented native run, the two methods disagreed on 100
greedy decisions out of 7,101. All 100 involved tied maxima.
The accepting length differed 50 times and the bonus token differed
93 times. These counts overlap. They describe decisions, including
decisions after an earlier divergence, so they cannot be summed to
get a count of changed responses.

The experimental selector calls the original function once, leaving
its random draws and proposal-buffer cleanup in place. It then uses
the processed target logits and the original cutoff lengths to
recompute greedy acceptance. It selects all three outputs by row on
the device. Across the two Triton diagnostic runs with the fix active,
4,988 sampled rows retained their original length, bonus ID and trim
at that call. All 13,165 greedy rows used the greedy result. Counters
were saved every 25 mixed calls and exclude an incomplete final group.
This check cannot establish equivalence of later sampled sequences.
A changed greedy length can affect later batch membership.
[Diagnostic runs](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-greedy.json)

### First differing position and selector cost

Two uncorrected servers identified the first token difference for
every changed request in three companion cases, each in both orders
with Triton draft attention. The cases used k=20 with p=0.9,
untruncated sampling, or k=2. The latter two cases test whether
any specific kind of truncation is necessary for the failure.
The trace recorded all 168 requests per start, including the 24
C1 references. It compared SHA-256 of the full processed target
logit row, indexed by request and committed output position.

| Width | Changed / compared | Equal logit hashes | Two / three tokens tied for first | Difference at bonus / accepted draft |
|---:|---:|---:|---:|---:|
| 4 | 70 / 144 | 70 | 65 / 5 | 65 / 5 |
| 8 | 36 / 144 | 36 | 34 / 2 | 26 / 10 |

At all 106 positions the single-request token was the first argmax
and both token scores equaled the maximum. The earliest difference
was the second generated token and the latest was token 122.
A change to the bonus alone would miss cases in which the selector
accepted a different proposal. HTTP timing with target logit copies
to the CPU is excluded from the speed comparison.
[Position-level checks](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-greedy.json)

To measure the extra work, we captured the selector alone on
248,320-column synthetic logits. The block verification code uses a
16-way proposal per position. Three rows per four were greedy.
The table gives the median of 12 samples, 25 CUDA graph replays per
sample, alternating method order. The other rows used top-k 20,
top-p 0.9 and temperature 0.8.

| Batch | Width | Original µs | With SGLang argmax µs | With torch.argmax µs |
|---:|---:|---:|---:|---:|
| 4 | 4 | 603 | 621 | 641 |
| 4 | 8 | 1,236 | 1,298 | 1,348 |
| 8 | 4 | 1,185 | 1,254 | 1,309 |
| 8 | 8 | 3,405 | 3,643 | 3,737 |

The diagnostic compared two implementations with native sampling
for 1,000 seeds per shape with and without a cutoff, plus 100 seeds
each for top-k two and homogeneous controls. Both retained the
sampled-row decisions and CUDA RNG state. The native selector also
passed the first set of synthetic greedy cases, so the real tie
trace is important. The JIT variant took less time but has different
NaN semantics. The opt-in implementation uses the same
`torch.argmax` as homogeneous greedy inference. These times omit
draft generation, target inference and scheduling.
[CUDA samples and controls](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-selector.json)

### Installed selector on the GPU

On the installed wheel we repeated the device test with separate
inputs and dense proposal buffers for each method. The sampler pool
test rewrote request slots while preserving the same gather key,
reversed the active slot order, and checked mixed and homogeneous
host flags against the device mask. We exercised batches 4 and 8
at widths 4 and 8, both with and without verification cutoffs. The
main k=20 cases used 2,000 generator seeds per shape and order, with
per-request seed metadata as in deterministic serving. Shorter controls
used 100 seeds per case, including an unseeded top-p path.

The first 32 cases covered 18,400 paired calls. Only the unrestricted
companion exposed native differences, so we added two adjacent
maxima at vocabulary IDs 1023 and 1024, with the lower ID as the first
proposal. Radix top-k returned the higher ID first at 16 and 32
logit rows. The test now requires a negative control in each of the
three sampling regimes at 100 or more seeds.

The revised 36 cases used **18,800 paired calls**, including 79,200
greedy and 26,400 sampled rows in mixed batches. The native path
differed from the greedy reference on 600 rows for k=2, 12,300 for
k=20, and 976 with unrestricted sampling. These counts include
repeated seeds on intentionally difficult inputs. They cannot
estimate the frequency of ties in production. The patched selector
matched every greedy reference and retained every native sampling
decision. Checks covered accepted prefix length, bonus token,
cap trim, the subsequent Philox state and random draws, unchanged
processed logits and cleared proposal buffers.

| Batch | Width | Original µs | Installed selector µs | Increase |
|---:|---:|---:|---:|---:|
| 4 | 4 | 758.1 | 823.3 | 8.59% |
| 4 | 8 | 1,719.3 | 1,812.3 | 5.41% |
| 8 | 4 | 1,668.5 | 1,769.8 | 6.07% |
| 8 | 8 | 4,287.4 | 4,612.9 | 7.59% |

These medians use the same 12 × 25 replay protocol as the previous
table. The per-request seed field selects a different top-p adjustment
in the pinned verifier. Compare times within each row. The measured
increase applies to isolated mixed acceptance only.
[GPU test](../../ax-engine-sglang/tests/gpu_dflash_mixed.py)
· [Selector samples](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-selector.json)

### Mixed verification on the installed server

We toggled `AX_DFLASH_MIXED_GREEDY` on a deterministic server
using the full head, native HC and QSA, and Triton draft attention.
Each launch first obtained its own serial greedy reference.
At four slots, each group contained three measured greedy requests
and one companion. At eight slots we doubled both counts. Each
companion pattern ran in both row orders. The four sampled patterns
used temperature 0.8 and either k=20 with top-p 0.9, unrestricted
sampling, k=20 with top-p 0.9 and a four-token cap, or k=2 with
top-p 1. All other requests ran to 128 tokens.

Four slots used off, on, on, off. Eight slots added a further off,
on pair. All 480 comparisons with greedy companions matched on each
side. The two earlier wheel checks at four slots also passed 240/240
each at widths four and eight. The table excludes greedy companions.
Rates pool all response tokens, including the sampled requests. Only
the measured greedy rows contribute to the match counts.

| Slots | Width | Native matches | Patched matches | Native → patched tok/s | Change |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 242/384 | 384/384 | 124.90 → 122.00 | −2.32% |
| 4 | 8 | 240/384 | 384/384 | 118.91 → 117.91 | −0.84% |
| 8 | 4 | 342/576 | 576/576 | 165.94 → 168.53 | +1.56% |
| 8 | 8 | 471/576 | 576/576 | 153.93 → 142.17 | −7.64% |

The selector reproduced **1,920/1,920** greedy replies with sampled
companions, up from 1,295. Timings include differences in generated
tokens and scheduling. On independent all-greedy streaming passes
at full concurrency the changes were −0.004%, −0.04%, −0.02% and
−0.13% in table order. A separate FlashInfer draft pair per slot
count gave 176 → 240 matches out of 240 at four slots and width
eight, and 164 → 240 at eight slots and width four. These two pairs
include the 48 greedy-companion checks.

The final eight-slot pair per width also ran two shards of 96
longer and multilingual prompts at C1, C4 and C8. All 576 greedy
replies per launch matched the earlier serial reference. When
sampled companions were added separately to 24 prompts in two
orders, width four went from 26/48 to 48/48 and width eight
from 44/48 to 48/48. Both settings already matched all comparisons
with grammar or out-of-subset companions.

After adding Tendem support to the selector we installed the same
wheel again on Thor-01. The Qwen4 branch logged its expected width
at the first mixed call on each server. None of the four logs showed
a sampling fallback or request retraction.

| Slots | Width | C1 / half / full streaming tok/s | Fixed greedy matches | Live waves passed | Replacements with a first token before the long reply ended |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 56.42 / 89.08 / 138.60 | 240/240 | 12/12 | 36/36 |
| 4 | 8 | 62.73 / 95.73 / 140.38 | 240/240 | 12/12 | 36/36 |
| 8 | 4 | 56.46 / 138.46 / 199.85 | 240/240 | 12/12 | 84/84 |
| 8 | 8 | 62.76 / 140.62 / 190.91 | 240/240 | 12/12 | 84/84 |

The fixed column includes 48 greedy-companion checks per launch.
All 288 separate greedy streams matched the original C1 reference.
In each live wave the long reply and all replacements reproduced
their serial token IDs. The idle counts returned to baseline.
[Installed server receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-selector.json)

### Adjusting the greedy requests themselves

We applied one control at a time to the measured greedy prompts,
took a new C1 reference with the same control, then used groups of
six measured requests and two companions. The 48 greedy-companion
checks in each case passed. The table counts the 96 checks per case
with k=20 or unrestricted sampled companions, in both row orders.

| Control | Native width 4 | Native width 8 | Patched, each width |
|---|---:|---:|---:|
| Frequency penalty 0.75 | 53 | 64 | 96 |
| Logit bias −80 on ID 198, +5 on ID 25 | 39 | 57 | 96 |
| Regex `[0-9]{512}`, cap 128 | 94 | 96 | 96 |
| Presence penalty 0.8 | 50 | 67 | 96 |

The adjusted references differed from the plain serial replies on
22, 24, 24 and 22 prompts respectively. The grammar test checks a
constrained prefix. It stops before the complete expression could
match. These experiments motivate the opt-in correction for greedy
traffic with sampled neighbors. They do not promise identical sampled
text across independent HTTP requests.
[Selector passes, companions and controls](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-selector.json)

### Draft vocabulary
The full Qwen4 head has 248,320 rows. The optional path keeps the first
148,352 and the final 384 scores and maps the retained IDs back into
the original vocabulary. The BF16 head has 2,048 columns. Reading views
avoids a 581 MiB packed copy. The target still verifies the draft using
the full head. The proposal distribution can change.

| Screen, one pass each | Width | C1 tok/s | C4 tok/s | C1 / C4 matches to the first same-width pass |
|---|---:|---:|---:|---|
| 148,736 packed rows | 4 | 62.24 | 148.08 | 24 / 24 |
| 148,736 packed rows | 8 | 67.76 | 143.63 | 24 / 24 |
| 148,736 rows from views | 8 | 67.82 | 144.59 | 24 / 24 |
| 98,688 packed rows | 8 | 68.74 | 145.66 | 24 / 18 |
| 65,920 packed rows | 8 | 68.64 | 145.11 | 24 / 18 |
| 33,152 packed rows | 8 | 65.78 | 141.76 | 24 / 24 |

In the packed width-eight trials, the subset served 1,495, 1,494, 972 and 93
of the first 1,500 logged draft replays respectively. More aggressive
pruning excludes more prompts. The 98,688- and 65,920-row trials each
changed six four-client replies. The smaller vocabularies were diagnostic builds.

A separate instrumented server alternated requests containing an
excluded ID with eligible requests at batch sizes one through four.
It checked device counters against the chosen CUDA graph on each replay.
The first and last full-head response hashes agreed at every size.
Sampling, schema constraints and mixed sampled/greedy batches used the
full head. After sampled requests finished, the remaining greedy requests
could switch back. The history test switched once the excluded ID fell
out of the last 64 scheduler-visible tokens.
[Graph switches and projection checks](../../docs/reports/data/2026-12-17-thor-nvfp4/draft-graphs.json)

The original 384-row tail projection reproduced all 82,720 selected
values on those width-four and width-eight runs. It still differed
from the corresponding full projection in 1,706 of 768,965,120 retained
BF16 words. A seed-42 sweep used eight random activations at each of
21 row counts derived from widths 4, 6 and 8 at B1–8. The leading
projection agreed throughout. Projecting the last 384 rows changed
586 of 1,440,768 tail values. Using a view of the last 1,024 rows and
discarding the first 640 columns of the result gave zero differences.
This is the implementation used for the subsequent checks.

### Projection and fallback checks

A wider seed-42 check used 12 draws at each distinct row count
`batch × (width − 1)` for batches 1–8 and widths 2–8. That is 29
shapes. A 384-row GEMM produced 1,148 differences in 2,838,528 tail
words. The 1,024-row GEMM produced zero. The leading projection
matched for all 29 shapes.

A separate instrumented build recorded 2,079 draft graph replays at
widths 4, 6 and 8. Of these, 1,227 ran the subset and 852 ran the full
head. Inside the subset graph, we also projected the same activations
against the full BF16 weight. All 2,163,365,120 retained values matched
bit for bit. All 232,720 selected scores matched the full projection
at their global IDs, with zero invalid IDs or top-k disagreements on
the **retained** columns. A token outside these columns can still win
the unrestricted top-k.

The four starts included 89 graph-switching cases. These exercised
batches of one to eight requests, sampled requests next to greedy
peers, grammar constraints, an excluded token aging out of the
64-token history, and repeated full → subset → full transitions.
The full-head requests bracketing each transition had identical
output hashes. These diagnostic comparisons read device counters
after each replay and are excluded from throughput measurements.
[Projection and switching records](../../docs/reports/data/2026-12-17-thor-nvfp4/draft-graphs.json)

### Draft attention on the screen

We kept the target on FlashInfer, both KV caches on BF16, stable HC
and short-context QSA enabled, and the draft vocabulary full. The
Triton runs changed the draft attention backend. This first comparison
uses different development wheels and the two common client counts
of their respective sweeps. Each cell pools two passes on 24 prompts.

| Width | C1 FlashInfer → Triton, tok/s | C4 FlashInfer → Triton, tok/s | C4 p95 TTFT, ms | C4 matches to first FlashInfer pass | Triton C4 repeats |
|---|---:|---:|---:|---:|---:|
| 4 | 59.99 → 65.08 | 145.08 → 150.98 | 281–288 → 255 | 42/48 | 24/24 |
| 6 | 64.53 → 69.85 | 147.28 → 155.59 | 309–321 → 271–282 | 32/48 | 24/24 |
| 8 | 66.00 → 70.87 | 142.65 → 144.79 | 318 → 289 | 41/48 | 17/24 |

All 144 Triton C1 outputs matched the corresponding first FlashInfer
pass. At C4 the FlashInfer width-six repeat itself matched only 13/24.
A faster draft can also change which requests share a target batch.
The refill results alone cannot isolate a source of numerical changes.
The runtime reported 0.26–0.30 GB for draft graph capture with Triton
and 0.44–0.48 GB with FlashInfer. These are capture deltas, excluding
the weights, caches and target graphs.
[Screen runs](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Draft attention on new prompts

![The Triton drafter led at all three widths. Width eight led at one client and six at four.](../../docs/figures/jetson-thor-nvfp4-dflash2.svg)

For each width we ran FlashInfer, Triton, Triton, FlashInfer in
four cold server processes. All 12 starts used the same installed
wheel, stable HC, short-context QSA, full draft vocabulary, four slots
and the 24 holdout prompts. Target attention stayed on FlashInfer.
Both backends were explicit. Each start ran independent
`/v1/completions` streams and grouped `/generate` calls. Within a
submission method the first two starts ran C1 then C4, and the
last two ran C4 then C1.

| Mode | Width | C1 FlashInfer → Triton tok/s | Change | C4 FlashInfer → Triton tok/s | Change | C4 Triton IDs vs first FlashInfer pass |
|---|---:|---:|---:|---:|---:|---:|
| Stream | 4 | 62.82 → 68.67 | +9.32% | 137.51 → 143.95 | +4.69% | 36/48 |
| Stream | 6 | 69.69 → 75.30 | +8.05% | 136.28 → 147.07 | +7.92% | 32/48 |
| Stream | 8 | 70.28 → 76.25 | +8.49% | 131.67 → 137.17 | +4.18% | 28/48 |
| Fixed | 4 | 62.92 → 68.60 | +9.03% | 139.52 → 147.46 | +5.69% | 46/48 |
| Fixed | 6 | 69.58 → 75.23 | +8.13% | 135.87 → 141.72 | +4.30% | 40/48 |
| Fixed | 8 | 70.43 → 76.24 | +8.26% | 128.31 → 133.45 | +4.00% | 40/48 |

At C1 all 288 Triton responses matched the first same-width,
same-method FlashInfer pass. At C4, both backends repeated all
fixed-group outputs across their two starts. Differences between
backends persisted even with fixed request groups. At width eight,
the two streams at C4 reproduced only 14/24 FlashInfer and 10/24
Triton replies. At widths four and six, each backend repeated all
24 streaming replies at C4. For independent clients, width six
delivered the best C4 rate in this comparison. Width eight had a
small lead at C1.
[Per-start timings and hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Triton and the draft subset

The first local prototype assumed a drafter with no sliding windows
and stopped during graph capture. All five draft layers have a window
of 2,048 tokens including the current token. The installed Triton
backend reads the previous 2,047 from the full KV pool. We verified
that both graphs share the window offsets, index arrays and prefix
pointers. A separate write pool, aligned window arrays or a custom
mask would require a different layout.

On the corrected prototype at widths four and eight and the packaged
implementation at width six, two C1 and two C4 screen passes per
width produced the following rates. This comparison holds Triton
draft attention fixed. Each reference has the full head.

| Width | Clients | Full tok/s | Subset tok/s | Change | Matches to first full pass |
|---|---:|---:|---:|---:|---:|
| 4 | 1 | 65.08 | 67.87 | +4.29% | 48/48 |
| 4 | 4 | 150.98 | 154.84 | +2.55% | 48/48 |
| 6 | 1 | 69.85 | 72.52 | +3.82% | 48/48 |
| 6 | 4 | 155.59 | 160.31 | +3.03% | 38/48 |
| 8 | 1 | 70.87 | 72.91 | +2.87% | 48/48 |
| 8 | 4 | 144.79 | 147.29 | +1.73% | 41/48 |

At width six and four clients, the subset matched 14 and then 24
of the first full pass's 24 outputs. At width eight and four clients,
the first subset pass agreed with
all 24 replies of the **second** full pass. The second subset pass
matched all 24 of the first full pass. Each head produced two distinct
sets of output IDs in the opposite order. We treat that configuration
as sensitive to scheduling. A width-eight instrumented prototype
compared 513,287,936 retained BF16 words and 55,216 selected values
over 497 replays without a mismatch.

On the integrated Triton path we repeated the projection checks
at widths 4, 6 and 8. Across 3,959 replays, every one of the
2,606,152,192 retained BF16 scores and 280,352 selected scores
matched the same-input full projection. We observed no invalid IDs
or errors selecting from the retained columns. Each width then
alternated eligible and excluded inputs at B1–4 for 12 cycles,
96 groups and 240 prompts. All 660 responses after the first cycle
reproduced their original hashes across the three launches.

The eight-slot check added B5–8 at all three widths. It covered
1,572 replays with 2,156,374,528 retained BF16 scores and 231,968
selected scores. There were no mismatches, invalid IDs or incorrect
top-k selections. Each eight-slot test also ran the same excluded
batch before and after an eligible batch at each size. The two sets
of excluded outputs agreed for all 12 pairs.
[Device comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/draft-graphs.json)

### Where the draft head saves time

We traced width four with eight slots and Triton draft attention.
Each run used a single fixed batch of 256 generated tokens on the
holdout prompts. We requested five profiler steps with a start offset
of three. The trace contained four complete graph replays and three
intervals between target graph starts. Times below are means in ms.
Kernels can overlap, including across streams. Adding the kernel
columns would overstate the time per verification.

| Mode | Clients | Target kernel sum | Draft kernel sum | Between target starts |
|---|---:|---:|---:|---:|
| Deterministic, native indexer | 1 | 43.19 | 6.70 | 45.35 |
| Deterministic, skip scoring | 1 | 41.71 | 6.66 | 45.21 |
| Deterministic, native indexer | 4 | 58.03 | 7.20 | 62.07 |
| Deterministic, skip scoring | 4 | 56.75 | 7.33 | 62.26 |
| Deterministic, native indexer | 8 | 74.45 | 8.49 | 81.75 |
| Deterministic, skip scoring | 8 | 72.93 | 8.56 | 81.63 |
| Throughput, full head | 1 | 35.41 | 6.46 | 38.40 |
| Throughput, subset | 1 | 35.20 | 4.84 | 36.65 |
| Throughput, full head | 4 | 51.97 | 6.95 | 56.68 |
| Throughput, subset | 4 | 51.46 | 5.45 | 54.61 |
| Throughput, full head | 8 | 67.81 | 8.26 | 75.31 |
| Throughput, subset | 8 | 67.48 | 6.78 | 73.84 |

Bypassing deterministic QSA scoring removed 100 kernels per target
graph. The interval between starts changed by less than 0.2 ms at
every concurrency, consistent with the small HTTP gain. In throughput
mode both heads used stable HC and short-context QSA. The subset added
six draft launches but saved 1.48–1.62 ms of draft kernel time. Across
these twelve traces the mean interval contained just 64–102 µs without
recorded device activity. Use the cold-start comparisons for serving
performance.

At eight clients with the subset, nvjet and CUTLASS kernels accounted
for 21.63 and 20.47 ms of the target sum. The 30 Gated DeltaNet
recurrent updates accounted for another 10.06 ms. Their FP32 snapshot
buffer is a different path from the Tendem tree and ReplaySSM ring.
[CUDA trace summaries](../../docs/reports/data/2026-12-17-thor-nvfp4/profiles.json)

### Dense GDN verification on SM110

An isolated process on Thor-01 exercised the installed day-0
`fused_sigmoid_gating_delta_rule_update` kernel with seed 42.
We captured the unmodified selector first. For each candidate, we
changed only the value tile and warp count during warmup and capture.
The test used 16 query and key heads, 32 value heads, dimensions 128,
BF16 inputs, FP32 state, L2 normalization, variable-length offsets,
no parent table and no in-place update. Every step wrote a snapshot.

We checked batch sizes one through eight and widths 4, 6 and 8.
The three input cases covered strided QKV with packed beta rounding,
padding and negative slots with a larger snapshot pitch, and
contiguous QKV without beta rounding. Each candidate was checked
against the original on 7,962,624 BF16 output words and 1,635,778,560
FP32 snapshot words including 953,155,584 active ones. The source
state and unused sentinel slots were checked separately.

The table gives per-layer median µs with four verification positions.
We timed the strided packed case, rotating at least eight requests'
worth of state per graph. Each candidate had 17 interleaved timing
samples with seven replays per sample, after warmup.

| Value tile | Warps | Exact cases | B1 | B4 | B8 |
|---:|---:|---:|---:|---:|---:|
| 32, original | 1 | 72/72 | 63.25 | 237.71 | 373.95 |
| 16 | 1 | 72/72 | 70.22 | 237.13 | 368.13 |
| 8 | 1 | 72/72 | 66.27 | 231.23 | 364.76 |
| 4 | 1 | 72/72 | 66.57 | 237.36 | 366.74 |

All five two-warp variants differed on 374 output words and
147,762,859 snapshot words apiece. The four-warp variant differed
on 371 and 146,201,542. None of these six variants reproduced a
whole case. Among exact candidates the best B8 reduction at width
four was 2.46%, and all three regressed at B1. The best isolated
reduction anywhere was 6.29%, below the 20% screen. We kept the
original launch and made no HTTP speed projection from this test.
[Kernel hash, shapes, exact comparisons and timing](../../docs/reports/data/2026-12-17-thor-nvfp4/dense-gdn.json)

### Draft head across four cold starts

The A/B tool launched full, subset, subset and full servers. For each
width it used the installed plugin, FlashInfer draft attention, four
slots and 24 held-out prompts with independent refill. These earlier
builds skipped built-in warmup. Each start still used a separate
client warmup. This client uses `/generate`, so rates can differ from
the streamed `/v1/completions` measurements above.

| Width | Clients | Full tok/s | Subset tok/s | Change | Subset rounds | Matches within the two pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 62.55 | 64.97 | +3.88% | 100% | 24 / 24 |
| 4 | 2 | 101.13 | 102.95 | +1.80% | 100% | 24 / 24 |
| 4 | 4 | 143.20 | 145.70 | +1.74% | 100% | 24 / 24 |
| 6 | 1 | 69.66 | 71.79 | +3.05% | 100% | 24 / 24 |
| 6 | 2 | 95.63 | 96.93 | +1.36% | 95.8% | 16 / 16 |
| 6 | 4 | 140.62 | 143.82 | +2.28% | 92.7% | 20 / 24 |
| 8 | 1 | 70.31 | 72.17 | +2.64% | 100% | 24 / 24 |
| 8 | 2 | 92.75 | 94.60 | +1.99% | 100% | 24 / 24 |
| 8 | 4 | 133.18 | 134.79 | +1.21% | 92.5% | 24 / 24 |

Each number in the last column counts out of 24. At width six
and C4, the full head repeated 24/24 over restarts and the subset
repeated 20/24. Both full and subset servers repeated their outputs
at C2, where the two different heads agreed on 16/24 in both orders.
The isolated four-prompt fallback tests used only the full graph and
returned identical hashes across all four starts at each width.
The sampled request and the two-request mixed batch also used the
full graph in every start.
[A/B client receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/ab-draft-vocab.json)

### Triton draft head with two arrival patterns

We repeated the same four-start order with Triton draft attention,
stable HC, bounded prefill capture and short QSA. Each row uses the
24 holdout prompts through `/generate`, 128 generated tokens apiece.
Refill clients issue the next prompt independently. Batch clients
submit one list at a time. The last column compares full and subset
within each of the two orders, out of 24 per order. The subset share
counts recorded decode rounds rather than requests.

| Slots | Width | Arrival | Clients | Full tok/s | Subset tok/s | Subset share | Matches |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 4 | Refill | 1 | 68.62 | 70.90 | 100% | 24 / 24 |
| 4 | 4 | Refill | 2 | 108.48 | 111.22 | 100% | 22 / 22 |
| 4 | 4 | Refill | 4 | 151.65 | 152.80 | 100% | 24 / 12 |
| 4 | 6 | Refill | 1 | 75.53 | 78.12 | 100% | 24 / 24 |
| 4 | 6 | Refill | 2 | 98.39 | 105.28 | 95.9% | 5 / 5 |
| 4 | 6 | Refill | 4 | 140.44 | 146.73 | 93.4% | 18 / 18 |
| 4 | 8 | Refill | 1 | 76.11 | 78.54 | 100% | 24 / 24 |
| 4 | 8 | Refill | 2 | 98.06 | 100.52 | 100% | 24 / 24 |
| 4 | 8 | Refill | 4 | 137.70 | 139.58 | 92.7% | 24 / 10 |
| 8 | 4 | Refill | 1 | 68.50 | 71.12 | 100% | 24 / 24 |
| 8 | 4 | Refill | 4 | 151.54 | 155.30 | 100% | 24 / 24 |
| 8 | 4 | Refill | 8 | 204.34 | 207.53 | 85.9% | 24 / 24 |
| 8 | 8 | Batch | 1 | 76.13 | 78.40 | 100% | 24 / 24 |
| 8 | 8 | Batch | 4 | 133.49 | 136.20 | 100% | 24 / 24 |
| 8 | 8 | Batch | 8 | 193.56 | 196.04 | 100% | 24 / 24 |

These are screening results. This earlier build skipped server
warmup and four of its 20 starts missed the post-start GC freeze.
The width-six C2 gain came with only five matching outputs in either
order. At eight slots and C8, independent refill used the subset for
292 of 340 rounds. Fixed batches used it for all 320. Both width
and arrival pattern changed between these two eight-slot tests.
Every start also ran excluded, sampled and mixed fallback controls.
All of those controls stayed on the full graph.
[Arrival modes, GC status and decode counts](../../docs/reports/data/2026-12-17-thor-nvfp4/ab-draft-vocab.json)

### Repeating the draft-head study with server warmup

We reran the five Triton configurations with built-in warmup. All
20 starts logged a successful GC freeze. For each row the order
was full, subset, subset, full, with the same request protocol as
above. Rates are pooled output tok/s. Matches at full concurrency
compare the two heads in each order, out of 24 each.

| Slots | Width | Arrival | Clients | Full | Subset | Matches |
|---:|---:|---|---|---:|---:|---:|
| 4 | 4 | Refill | 1 / 2 / 4 | 68.33 / 107.74 / 151.38 | 71.06 / 111.17 / 154.75 | 24 / 24 |
| 4 | 6 | Refill | 1 / 2 / 4 | 75.51 / 99.98 / 143.87 | 77.56 / 104.86 / 146.59 | 15 / 24 |
| 4 | 8 | Refill | 1 / 2 / 4 | 75.96 / 98.02 / 138.05 | 78.62 / 100.72 / 140.41 | 24 / 24 |
| 8 | 4 | Refill | 1 / 4 / 8 | 68.92 / 152.20 / 204.13 | 70.83 / 155.38 / 207.75 | 4 / 24 |
| 8 | 8 | Batch | 1 / 4 / 8 | 75.93 / 133.24 / 193.46 | 78.21 / 136.41 / 196.39 | 24 / 24 |

The full-concurrency improvement ranged from 1.51% to 2.23%.
At C4 independent refill favored width four. The streaming
completions benchmark favored width six. The two clients differ
in admission timing and protocol.

Eight further starts measured both the scheduler-visible history
check and the draft graphs. The history column is the mean host
time for deciding whether to use the subset, including fallback
checks. The other two columns are CUDA event durations on draft
graph replays with the indicated number of active rows. The subset
column includes only rounds actually using that graph. The two
graphs can cover different rounds, particularly as requests finish.

| Slots | Width | Clients | Host check µs | Full draft ms | Subset draft ms |
|---:|---:|---:|---:|---:|---:|
| 4 | 6 | 1 | 18.69 | 6.583 | 5.060 |
| 4 | 6 | 2 | 24.59 | 6.946 | 5.358 |
| 4 | 6 | 4 | 34.97 | 7.523 | 5.960 |
| 8 | 4 | 1 | 18.33 | 6.618 | 5.059 |
| 8 | 4 | 4 | 34.41 | 7.386 | 5.872 |
| 8 | 4 | 8 | 48.74 | 8.360 | 6.931 |

At eight clients, the 374 history checks cost 18.23 ms in total
across both subset starts. Host and device work can overlap. The
small host cost supports rescanning up to 64 IDs instead of
preserving mutable per-request state across scheduler operations.
[Warmup runs and timing counters](../../docs/reports/data/2026-12-17-thor-nvfp4/ab-draft-vocab.json)

### Qwen4 launcher with built-in warmup

We repeated the comparison on the installed AX wheel through
`run_qwen4_5090.sh ax-tune`. Each start used four slots, stable HC,
short-context QSA, bounded prefill and FlashInfer draft attention.
The 24 holdout requests used streaming `/v1/completions`. The order
was 4 full, 4 subset, 8 subset, 8 full, then the reverse. Starts
alternated ascending and descending client counts.

| Width | Clients | Full tok/s | Subset tok/s | Change | Paired matches | Restart matches, full / subset |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 62.79 | 64.61 | +2.90% | 24 / 24 | 24 / 24 |
| 4 | 2 | 100.32 | 102.85 | +2.52% | 24 / 22 | 22 / 24 |
| 4 | 4 | 136.45 | 139.05 | +1.91% | 24 / 24 | 24 / 24 |
| 8 | 1 | 70.35 | 72.48 | +3.03% | 24 / 24 | 24 / 24 |
| 8 | 2 | 90.26 | 90.62 | +0.40% | 11 / 11 | 24 / 24 |
| 8 | 4 | 132.29 | 137.08 | +3.62% | 19 / 14 | 14 / 19 |

Each match count is out of 24, comparing within the same width.
At width eight and four clients, the full-head starts themselves
differed on ten replies. Throughput includes this workload drift.
Both subset restarts also ran 240 random stress requests and mixed
traffic after the timed passes.
[Launcher data and pairwise output matches](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Eight slots and time to first token

The Qwen4 build normally waits for two free slots before admitting a
fresh prefill when eight slots are in use. Each width got an eight-slot
server with default admission and a second with
`--min-free-slots-delay 1`. Both used FlashInfer draft attention,
the full draft vocabulary, stable HC, short QSA, 16,384 total tokens and
decode graphs for sizes 1 through 8. One server ran C4, C8, C8, C4
and the other ran C8, C4, C4, C8. Width six started at C8 under
default admission. Widths four and eight started at C4.

| Draft width | C4 default → immediate | C8 default → immediate | C8 change | C8 p95 TTFT, ms | C8 exact vs first default pass |
|---:|---:|---:|---:|---:|---:|
| 4 | 144.34 → 145.29 | 196.00 → 207.86 | +6.05% | 2,549–2,560 → 359–378 | 11/48 |
| 6 | 148.15 → 147.92 | 179.71 → 189.29 | +5.33% | 1,182 → 371–408 | 5/48 |
| 8 | 140.79 → 145.70 | 175.16 → 178.17 | +1.72% | 1,708–2,319 → 371–385 | 10/48 |

The table uses output tok/s and ranges of the two per-pass p95s.
At C8, default admission itself repeated 16/24, 24/24 and 7/24
sequences on its second pass. Admitting a request earlier changes
batch composition for the rest of the run. Use
`QWEN4_TUNE_SLOTS=8` for saturated workloads that tolerate these
differences. Four slots retain the original admission policy.
[Pass data](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Eight slots with Triton draft attention

The next screen retained immediate admission and changed the draft
backend to Triton. Each row used two passes at C4 and two at C8,
with the same 24 screen inputs. The match column uses the first
same-width full-vocabulary pass at C8. The last column instead
compares the two C8 passes within the same configuration.

| Width | Vocabulary | C4 tok/s | C8 tok/s | C8 p95 TTFT, ms | C8 vs full | C8 repeat |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Full | 151.01 | 214.38 | 341–346 | 30/48 | 6/24 |
| 4 | Subset | 154.80 | 217.55 | 341–346 | 30/48 | 6/24 |
| 6 | Full | 155.91 | 199.32 | 346–365 | 48/48 | 24/24 |
| 6 | Subset | 158.57 | 201.40 | 363–396 | 2/48 | 6/24 |
| 8 | Full | 144.61 | 189.55 | 351–352 | 48/48 | 24/24 |
| 8 | Subset | 148.48 | 189.57 | 358–385 | 38/48 | 24/24 |

Width four led at C8. Neither vocabulary setting consistently
repeated that width's C8 outputs. At width eight the subset gave
essentially the same C8 throughput as the full vocabulary. These
results motivate a separate deterministic configuration for callers
that compare complete output sequences.
[Pass timings](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Choosing a width for the throughput shortcut

The installed wheel ran the six slot and width pairs below with
Triton draft attention, the eligible subset, stable HC, short QSA
and bounded prefill graphs. Each pair had its own fresh launch
with built-in warmup. Rates use the 24 held-out streamed completions.
A dash denotes a concurrency we did not run on that server.

| Slots | Width | C1 tok/s | C2 tok/s | C4 tok/s | C8 tok/s | p95 TTFT at capacity |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 71.09 | 111.39 | 147.44 | — | 277 ms |
| 4 | 6 | 77.35 | 100.36 | 150.12 | — | 309 ms |
| 4 | 8 | 78.22 | 96.53 | 138.51 | — | 321 ms |
| 8 | 4 | — | — | 147.68 | 205.09 | 373 ms |
| 8 | 6 | — | — | 150.05 | 204.12 | 378 ms |
| 8 | 8 | — | — | 138.57 | 193.12 | 415 ms |

The four-slot streaming shortcut uses width six. Among these three
widths it led at C4 on both the screen and this holdout. Choose four for shorter C4 first-token
latency or C2 throughput. The separate `/generate` refill screen also
favored four at C4. Eight slots use width four. Its small advantage at
C8 over six in this pass accompanied a larger one on the screen.
Neither width six nor eight matched any of the 24 width-four C8
token sequences. At C1 all three widths reproduced all 24 replies
of the width-four FlashInfer full-head control.
[Streaming passes and references](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Screening all draft widths on Thor

A second sweep included the odd widths. We started one server
per slot count and width in the order 4, 5, 3, 7, 2, 8, 6 and
then reversed the order. Each of the 28 starts ran both prompt
sets at one client, half capacity and full capacity, reversing
the client order on alternating widths. The runs used the installed
wheel, `ax-tune`, the throughput settings and seed 42. Rates pool
the two starts per cell. Repeats compare the 24 concurrent replies
in the second start with those of the first at the same width.

| Width | Four slots, screen C4 | Holdout C1 / C2 / C4 tok/s | Holdout C4 p95 TTFT ms | C4 repeats, screen / holdout |
|---:|---:|---:|---:|---:|
| 2 | 127.60 | 50.89 / 84.58 / 132.04 | 353–355 | 16 / 24 |
| 3 | 148.25 | 62.73 / 100.68 / 142.55 | 258 | 20 / 24 |
| 4 | 153.77 | 70.99 / 111.01 / 146.95 | 276–280 | 24 / 24 |
| 5 | 156.37 | 74.83 / 101.28 / 153.35 | 282–286 | 24 / 24 |
| 6 | 160.55 | 77.66 / 100.89 / 150.43 | 309–314 | 14 / 24 |
| 7 | 153.96 | 78.11 / 98.97 / 148.68 | 296–301 | 14 / 10 |
| 8 | 147.37 | 78.43 / 96.85 / 139.67 | 322 | 17 / 10 |

| Width | Eight slots, screen C8 | Holdout C1 / C4 / C8 tok/s | Holdout C8 p95 TTFT ms | C8 repeats, screen / holdout |
|---:|---:|---:|---:|---:|
| 2 | 187.57 | 50.88 / 130.78 / 186.83 | 373–380 | 24 / 24 |
| 3 | 216.91 | 62.92 / 142.55 / 204.63 | 374–376 | 3 / 24 |
| 4 | 216.69 | 70.99 / 146.78 / 204.29 | 371–378 | 6 / 24 |
| 5 | 206.78 | 75.03 / 153.99 / 220.10 | 376–380 | 2 / 5 |
| 6 | 200.59 | 78.05 / 150.59 / 203.74 | 378–390 | 1 / 24 |
| 7 | 195.39 | 78.03 / 146.37 / 209.64 | 407–413 | 24 / 24 |
| 8 | 188.36 | 78.25 / 138.78 / 193.22 | 420 | 4 / 24 |

Width five led both full-concurrency holdout comparisons. At eight
slots it gained 7.74% over width four on that set but lost 4.57%
on the screen. Only five of its 24 C8 holdout replies repeated.
At four slots, widths five and six exchanged the lead between prompt
sets. The earlier six-configuration comparison omitted width five.

These are throughput runs. None of the 4,032 complete sequences
matched the deterministic target-only serial outputs. This count
reuses 48 prompts across starts and concurrency levels. The servers
also differ in target arithmetic. To check answers rather than exact
token sequences, use the [numerical workload](#time-to-finish-88-questions).
[All 168 timed passes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4-widths.json)

### Eight-slot streaming holdout across restarts

On new prompts, four starts used the installed wheel with built-in
warmup in control, candidate, candidate, control order. The control
used the AX CLI with default admission, FlashInfer draft attention and
the full draft head. The candidate used `ax-tune` with a one-slot
threshold, Triton draft attention and the eligible subset. Both used
width four, FlashInfer on the target, non-atomic HC, short QSA,
bounded prefill capture and 16,384 KV tokens. Each start ran C4 and
C8, reversing client order for the second half.

| Clients | Control tok/s | Candidate tok/s | Change | Control p95 TTFT ms | Candidate p95 TTFT ms | Candidate vs first control |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 136.45 | 147.62 | +8.18% | 297–298 | 278–280 | 36/48 |
| 8 | 192.67 | 204.74 | +6.27% | 1,685–1,686 | 373–375 | 18/48 |

Both configurations repeated all 48 of their own replies on the
second start. The first candidate also passed 360 turnover requests
with 98 observed cancellations. These measurements combine admission,
backend and draft-head changes. The same results do not establish
a speed gain for an individual kernel. The low cross-configuration
match at eight clients is a reason to evaluate representative answers
before enabling the throughput recipe.
[Holdout passes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)
· [Turnover checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Choosing an eight-slot Qwen4 profile

For **eight short streams**, the two commands were within 1%
on throughput. The throughput preset delivered the first token
sooner. The deterministic command with smaller tiles reproduced
every reference reply and reduced p95 request time by about
120 ms at this load. For **eight multilingual streams**,
the throughput preset was faster on all four pairs, but only
363/576 responses matched that preset's first start in the
three later starts.

We compared two commands with the same wheel at `fea2200`.
Both used eight slots, width four, FlashInfer target attention,
Triton draft attention, the same KV budget, seed 42 and warm
compilation caches on Thor-01.

- **F** uses `thor-throughput 8`. This enables the non-atomic
  HC operation, short-context QSA and a draft subset for
  eligible batches.
- **D** uses `QWEN4_TUNE_WIDTH=4 AX_THOR_BF16_TILES=1` with
  `thor-deterministic triton 8`. It uses deterministic inference,
  the native HC and QSA paths and the full draft vocabulary.

These are whole-command comparisons. To isolate the BF16
change, use the [same deterministic command with and without
the flag](#qwen4-with-smaller-bf16-tiles).

We launched four adjacent pairs in F/D, D/F, D/F, F/D order.
Each start served 456 timed requests with refill, for 3,648
requests and 466,944 output tokens in total. The client used
`/v1/completions` with streamed token IDs and verification
details. All requests generated 128 greedy tokens, ignoring
EOS. We used the 24 short prompts at C1, C4 and C8, followed
by the 192 multilingual prompts at C4 and C8. We reversed the
five passes for both starts of the second and fourth pairs.
Each pass had its own eight-request warmup. Both prompt sets
had been used in earlier experiments.

The change is the pooled rate for D relative to F. Each
interval uses the mean and standard error of the four paired
log rate ratios and a Student critical value of 3.182 with
three degrees of freedom, transformed back to percentages.
The [decision rule](../../docs/decisions/2026-12-17-thor-nvfp4.md#choosing-between-the-two-eight-slot-commands)
requires four wins, an interval excluding zero and a pooled
difference greater than 1% of F. These are descriptive checks
on one machine with few independent starts. Eight clients
was the primary comparison for each prompt set.

| Prompts | Clients | F tok/s | D tok/s | D vs F | Range across pairs | Paired 95% interval | Faster under rule |
|---|---:|---:|---:|---:|---:|---:|---|
| Short | 1 | 71.12 | 61.09 | −14.11% | −14.47 to −13.87% | −14.52 to −13.69% | F |
| Short | 4 | 147.06 | 144.90 | −1.47% | −2.09 to −1.15% | −2.14 to −0.80% | F |
| Short | 8 | 204.64 | 206.08 | +0.70% | +0.54 to +1.05% | +0.33 to +1.07% | Tie |
| Multilingual | 4 | 153.76 | 141.46 | −8.00% | −8.58 to −7.55% | −8.72 to −7.27% | F |
| Multilingual | 8 | 208.69 | 195.45 | −6.34% | −6.95 to −5.22% | −7.57 to −5.11% | F |

The latency columns pool individual requests from all four
starts of each command. Each arrow goes from F to D.
The last two columns count whole output sequences by prompt.
The first compares the two commands within each pair. The
second compares F's three later starts to its own first
start at that client count.

| Prompts | Clients | TTFT p95 ms | Request p95 s | Tokens per request verification | F vs D matches | F repeats |
|---|---:|---:|---:|---:|---:|---:|
| Short | 1 | 201.97 → 223.28 | 2.13 → 2.67 | 2.91 → 2.78 | 0/96 | 72/72 |
| Short | 4 | 279.70 → 302.76 | 4.11 → 4.54 | 2.61 → 2.78 | 0/96 | 72/72 |
| Short | 8 | 373.20 → 450.12 | 6.28 → 6.16 | 2.64 → 2.78 | 0/96 | 72/72 |
| Multilingual | 4 | 336.56 → 365.10 | 3.96 → 4.42 | 2.89 → 2.87 | 8/768 | 576/576 |
| Multilingual | 8 | 483.05 → 517.62 | 6.00 → 6.56 | 2.90 → 2.87 | 8/768 | 363/576 |

All **1,824/1,824** D replies matched the corresponding earlier
deterministic DFlash2 references. For each prompt, D also kept
the same verification count across starts and client counts.
Between F and D, only **16/1,824** complete replies matched.
Even those 16 took different numbers of verifications. Within F,
the three later C8 multilingual passes changed 45, 54 and 114
sequences respectively. Their verification counts changed on
40, 46 and 96 requests. These workloads have no answer key.
Use the [graded questions](#time-to-finish-88-questions) and
[normal-EOS multilingual runs](#qwen4-with-192-multilingual-questions-and-normal-eos)
when evaluating variable-length traffic.

We verified the initial settings and the worker messages on
all eight starts. Scheduler logs accounted for 4,848 prefill
tokens per short pass and 60,170 per multilingual pass. No
requests were retracted. Readiness took 107.08–110.52 seconds.
Median sampled GPU frequency was 1,386 MHz on every start
and peak sampled temperature stayed under 70 °C.
[Start order, timings, counts and digests](../../docs/reports/data/2026-12-17-thor-nvfp4/profile-choice.json)
· [Run these commands](#comparing-the-two-qwen4-commands-at-eight-slots)

### Matched Qwen4 launch arguments

We compared installed wheels with the same explicit backend choices
and the same startup command apart from the wheel path. Both sides
used the day-0 runtime, FlashInfer target attention, FlashInfer
CUTLASS MoE, non-atomic HC, Triton draft attention, BF16 draft KV,
width four and bounded prefill graphs. C and D additionally set
environment flags. Each slot count used eight fresh processes in
A, B, C, D, D, C, B, A order with alternating client order. All
rates use the same 24 holdout prompts and two passes per cell.

| Wheel and optional features | Four slots C1 / C2 / C4 tok/s | Eight slots C1 / C4 / C8 tok/s |
|---|---:|---:|
| A, reference `ccc5db3` | 68.31 / 107.66 / 148.30 | 68.11 / 143.24 / 200.18 |
| B, updated wheel | 68.30 / 107.57 / 143.16 | 68.36 / 143.55 / 200.91 |
| C, B plus short QSA | 68.45 / 107.76 / 143.83 | 68.29 / 144.20 / 201.84 |
| D, C plus draft subset | 71.16 / 111.22 / 147.44 | 71.17 / 147.64 / 204.63 |

At eight slots all three candidates reproduced the first reference
at each client count. The wheel change alone gave +0.37% at C8.
Enabling both options gave +2.22% relative to A. The larger
[eight-slot launcher effect](#eight-slot-streaming-holdout-across-restarts)
includes the backend and admission changes.

At four slots and C4 the two reference starts measured 142.93 and
154.08 tok/s, agreeing on just 7/24 replies. B, C and D each matched
48/48 replies against the first reference at each client count.
The two-start mean for B was 3.46% below A at C4. The output shift
on the second A start complicates timing attribution.
[Run order, digests and prior-start matches](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Repeating the four-slot Qwen4 comparison

The 154.08 tok/s control above changed 17 of the 24 replies, so
we checked how often this happened. We used four new starts per
configuration and four C4 passes per start. Each pass had eight
warmups followed by the same 24 timed holdout requests. Runs used
A B C D, D C B A, D C B A, A B C D. Here both C and D enable
**both** short QSA and the draft subset. B and A keep both off.
The last two columns compare to the first pass of A. The main rate
includes every pass.

| Configuration | HTTP tok/s | Per-pass range | Exact replies | Whole passes identical |
|---|---:|---:|---:|---:|
| A, reference wheel, width 4 | 143.36 | 142.48–143.98 | 384/384 | 16/16 |
| B, updated wheel, width 4 | 143.62 | 142.76–150.41 | 371/384 | 15/16 |
| C, B plus both options | 147.67 | 147.23–148.04 | 376/384 | 15/16 |
| D, C at width 6 | 149.95 | 146.49–150.68 | 0/384 | 0/16 |

Relative to A, B gained 0.18%, C gained 3.01% and D gained 4.59%.
For the subset of passes with identical output, A, B and C measured
143.36, 143.19 and 147.65 tok/s respectively. This secondary
comparison conditions on the generated answers. D had no such
passes.

The server logs give a clue to the outlier. Including the original
eight four-slot launches, 53 of 56 width-four C4 passes started
timing with four requests admitted for prefill together, totaling
336 input tokens. All 53 produced the same 24 token sequences.
The remaining three started with one request and then three.
Those runs included the earlier 154.08 control, B at 150.41 and
C at 148.04, with 17, 13 and eight differences respectively.
All three were the first C4 pass on their server. This pattern
occurred with both wheels. The logs do not isolate a specific
operation as the cause.

At width six the 14 passes starting with four requests agreed with
one another. The two starting with one request agreed with each
other and changed eight replies relative to the first group.
Use the deterministic command for reproducibility across admission
patterns. [Pass timings, digests and prefill groups](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4-matched-repeats.json)

### Qwen4 without the plugin

Here the control runs the pinned day-0 runtime directly with
`SGLANG_PLUGINS=none`. It differs from the earlier wheel replacement
test, in which both sides used AX. We explicitly set CUTLASS MoE
and BF16 draft KV to avoid the control's automatic launch failure.
Both sides keep built-in warmup, the same width, FlashInfer target
attention, Triton draft attention, block verification and the same
bounded prefill graphs. Each slot has 2,048 KV positions, with
1,792 available for a request. At eight slots both sides admit new
work with one slot free.

The throughput profile adds non-atomic HC, short-context QSA and
the draft subset. The deterministic profile keeps the native HC and
QSA paths with the full vocabulary. We set the batch-invariant
DeepGEMM switch to zero on the corresponding control. The profiles
use the following widths.

| Slots | Throughput | Deterministic |
|---:|---:|---:|
| 4 | 6 | 8 |
| 8 | 4 | 8 |

For each slot count and profile we launch SGLang alone, AX twice,
then SGLang alone again. The second half reverses the client counts
and runs continuous refill before fixed groups on the numerical
questions. Each process also runs the 240-request cancellation
check after the timed passes. An initial reference mismatch fails
the check and remains in the [cancellation totals](#cancellation-totals-across-the-experiments).
The timing record retains the measurements that completed before
that failure.
[Matched settings and control outcomes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4-upstream.json)

At full load the throughput command increased the pooled rate
by **3.13%** at four slots and **1.98%** at eight. The results
reversed at half load. The last column counts matches to the
first SGLang-only pass at the same client count, out of 48.

| Slots and mode | Clients | SGLang tok/s | AX tok/s | Change | Identical replies |
|---|---:|---:|---:|---:|---:|
| 4 throughput | 1 | 69.11 | 77.41 | +12.00% | 0 |
| 4 throughput | 2 | 107.81 | 100.49 | −6.79% | 0 |
| 4 throughput | 4 | 145.14 | 149.68 | +3.13% | 44 |
| 8 throughput | 1 | 65.82 | 71.04 | +7.94% | 0 |
| 8 throughput | 4 | 154.87 | 147.33 | −4.87% | 0 |
| 8 throughput | 8 | 201.97 | 205.97 | +1.98% | 33 |
| 4 deterministic | 1 | 62.90 | 62.73 | −0.27% | 48 |
| 4 deterministic | 2 | 95.89 | 95.63 | −0.27% | 48 |
| 4 deterministic | 4 | 140.90 | 140.57 | −0.24% | 48 |
| 8 deterministic | 1 | 62.76 | 62.69 | −0.11% | 48 |
| 8 deterministic | 4 | 140.43 | 140.40 | −0.02% | 48 |
| 8 deterministic | 8 | 191.08 | 190.40 | −0.35% | 48 |

For throughput at half load, the second SGLang-only pass reproduced
0/24 replies at four slots and 1/24 at eight. The AX passes repeated
24/24 at both half loads, but at eight slots and full load they
repeated only 10/24. The deterministic passes all matched the
corresponding target-only output. The sub-percent changes in their
rates do not demonstrate a speedup.

For the 88 numerical questions, seconds are means across two starts.
Strict scores combine both starts, out of 176 per arrival pattern.
The last column compares AX to the earlier target-only output on the
same questions. Each pair lists fixed groups first, then refill.

| Slots and mode | Fixed seconds SGLang → AX | Refill seconds SGLang → AX | Strict SGLang → AX | AX matches target |
|---|---:|---:|---:|---:|
| 4 throughput | 79.58 → 73.17 | 61.68 → 61.46 | 169 / 170 → 170 / 170 | 32 / 28 |
| 8 throughput | 54.11 → 51.09 | 46.67 → 46.76 | 174 / 171 → 174 / 171 | 24 / 30 |
| 4 deterministic | 80.18 → 80.49 | 60.15 → 60.25 | 172 / 172 → 172 / 172 | 176 / 176 |
| 8 deterministic | 60.35 → 60.39 | 45.17 → 45.23 | 172 / 172 → 172 / 172 | 176 / 176 |

The fixed-group throughput command saved 8.06% and 5.59% of
elapsed time at four and eight slots. With continuous refill the
change was within 0.4% at both slot counts. Two four-slot
SGLang-only fixed answers reached the 1,536-token cap. Every other
answer stopped earlier.

All four SGLang-only throughput controls failed the serial repeat
check before cancellation. Just **3/48** outputs matched the first
serial answers before the stress test, and 5/48 did afterward.
The four AX throughput launches gave 48/48 before and after. All
eight deterministic launches gave 96/96 each time. The 16 stress
tests observed all 1,088 requested aborts across 3,840 requests
and returned to idle. We retain all four failing controls in the
comparison. Their initial mismatches precede the aborts.

The control CLI below shows the eight-slot throughput arguments.
For four slots, set both slot counts to four, set the token pool
to 8,192, remove `--min-free-slots-delay 1` and change the width
to six. For deterministic runs, use width eight, add
`--enable-deterministic-inference` and export
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`.

```bash
SGLANG_PLUGINS=none python -m sglang.launch_server --model-path "$TARGET" \
  --host 127.0.0.1 --port 31857 --served-model-name qwen --trust-remote-code --tp-size 1 \
  --random-seed 42 --disable-radix-cache --disable-flashinfer-autotune \
  --max-running-requests 8 --cuda-graph-max-bs-decode 8 --min-free-slots-delay 1 \
  --context-length 1792 --max-total-tokens 16384 --mem-fraction-static 0.60 \
  --moe-runner-backend flashinfer_cutlass --kv-cache-dtype bf16 --attention-backend flashinfer \
  --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" \
  --speculative-dflash-block-size 4 --speculative-use-block-verification \
  --speculative-draft-kv-cache-dtype bf16 --speculative-draft-attention-backend triton
```

### Qwen4 at half occupancy

The [Qwen4 stream client](../../benchmarks/sglang/bench_qwen4_dflash2.py)
can request SGLang's speculative details in the original
`/v1/completions` stream with `--stream-token-ids --verify-counts`.
The reference and AX runs use identical client options. This gives
the elapsed time, token IDs and verification count from the same
response. The ratio of returned tokens to request verifications
includes the first token. Several requests can share one target
forward pass, so this ratio alone cannot give the cost of a step.

We use both the screen and holdout at half occupancy and full
occupancy. Each pass starts with eight warmups, followed by 24
measured requests of 128 tokens each. A separate half-load control
submits fixed groups to `/generate` on the holdout. Six requests
also run alone before and after the comparisons. The second start
reverses the order of workloads and client counts.

The comparison begins with the same explicit settings as the
[plugin-free control](#qwen4-without-the-plugin). We load AX with the
three optimizations off, then add non-atomic HC, short-context QSA
and the draft subset in order. The last two configurations trade
widths between the slot counts, once with all three options and once
without AX. All comparisons stay on the same device. The order then
reverses, including the control. We leave the throughput shortcut's
other settings unchanged.
[Per-request verification counts and GPU profiles](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4-partial.json)

Each row covers two starts. The four load columns show pooled
output tok/s followed by tokens per request verification. The
last column counts half-load holdout replies that matched on
the second start. “AX, off” loads the plugin with HC, short QSA
and the draft subset disabled. The next three rows add those
features one at a time. “AX swapped” keeps all three and changes
width. “SGLang swapped” changes just the control's width.

| Slots | Width | Configuration | Half holdout | Half screen | Half fixed | Full holdout | Half repeat |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 6 | SGLang | 109.97 / 3.317 | 103.70 / 3.097 | 104.79 / 3.261 | 145.64 / 3.001 | 2/24 |
| 4 | 6 | AX, off | 109.19 / 3.352 | 100.94 / 3.036 | 106.01 / 3.301 | 145.17 / 2.997 | 1/24 |
| 4 | 6 | + HC | 97.33 / 2.929 | 106.37 / 3.197 | 99.64 / 3.057 | 146.38 / 3.015 | 24/24 |
| 4 | 6 | + QSA | 97.85 / 2.929 | 110.26 / 3.326 | 100.05 / 3.057 | 147.11 / 3.015 | 24/24 |
| 4 | 6 | + subset | 100.86 / 2.929 | 115.00 / 3.372 | 103.34 / 3.057 | 150.27 / 3.015 | 24/24 |
| 4 | 4 | AX swapped | 111.43 / 2.926 | 106.14 / 2.766 | 104.90 / 2.778 | 147.16 / 2.606 | 22/24 |
| 4 | 4 | SGLang swapped | 103.48 / 2.862 | 101.80 / 2.729 | 99.89 / 2.774 | 158.25 / 2.876 | 0/24 |
| 8 | 4 | SGLang | 154.64 / 2.858 | 147.66 / 2.671 | 148.43 / 2.691 | 199.74 / 2.639 | 0/24 |
| 8 | 4 | AX, off | 156.44 / 2.902 | 149.81 / 2.669 | 147.42 / 2.671 | 201.58 / 2.663 | 3/24 |
| 8 | 4 | + HC | 143.07 / 2.606 | 149.38 / 2.726 | 146.82 / 2.612 | 201.07 / 2.644 | 24/24 |
| 8 | 4 | + QSA | 143.77 / 2.606 | 150.37 / 2.726 | 147.20 / 2.612 | 203.10 / 2.663 | 24/24 |
| 8 | 4 | + subset | 146.95 / 2.606 | 153.56 / 2.726 | 150.70 / 2.612 | 203.97 / 2.644 | 24/24 |
| 8 | 6 | AX swapped | 150.63 / 3.015 | 159.10 / 3.200 | 145.74 / 2.954 | 203.61 / 3.091 | 24/24 |
| 8 | 6 | SGLang swapped | 145.78 / 3.000 | 153.15 / 3.169 | 142.17 / 2.962 | 200.23 / 3.089 | 22/24 |

**Why did the shortcut slow down at half load?** On the four-slot
server, the half-load holdout needed 1,833 request verifications
without the three options. With non-atomic HC it needed 2,098
for the same 6,144 returned tokens. The pooled rate fell from
109.19 to 97.33 tok/s. The measured time between target starts in
a separate profile barely changed, from 49.56 to 49.92 ms.
Adding short QSA and the vocabulary subset brought the interval
down to 48.40 ms, while the verification count stayed at 2,098.
The resulting 100.86 tok/s was still below the plugin-free 109.97.

At eight slots the same comparison went from 2,117 to 2,358
request verifications when HC changed. The mean profiled interval
fell slightly from 55.83 to 55.32 ms. With all three options it
fell further to 53.45 ms. The short holdout still ran at 146.95
versus 154.64 tok/s without AX. For fixed groups the eight-slot
result changed direction, from 148.43 to 150.70 tok/s. The number
of verifications on the slowest request in each group also
matters for that pattern.

In these profiles the SGLang controls and the plugin with all
three options off used the atomic HC kernel at 16 or fewer target
rows. At higher row counts they used the compiled path. We
recorded four target replays and three intervals at each half
load on each start. The time spent on the HC kernels alone changed
from 3.65 to 3.75 ms for four slots and from 3.68 to 3.79 ms for
eight when enabling non-atomic HC. Kernel times can overlap.

The six serial checks repeated on both starts for all eight
configurations using non-atomic HC explicitly, including the
width swaps. Only four of the 72 serial checks on the other six
configurations repeated their output IDs. This comparison includes
different greedy replies. Faster runs can reflect easier-to-draft
sequences. On the screen, the relative advantage of the shortcut
at half occupancy reversed for both slot counts. Measure on
representative prompts before changing the width or HC path.

### Reproducing the Qwen4 throughput command

For each slot count the final shortcut ran once in a clean shell
and once with conflicting prior tuning choices. The launch script
overrode the inherited draft backend, slot count, graph sizes, width,
HC, QSA and vocabulary choices. Manual `ax-tune` controls with the
intended settings ran before and after these starts. The table pools
the two launches for each method on the same holdout.

| Slots and width | Clients | Manual tok/s | Shortcut tok/s | Shortcut vs first manual |
|---|---|---:|---:|---:|
| 4, width 6 | 1 / 2 / 4 | 78.19 / 101.19 / 150.41 | 77.75 / 100.82 / 150.38 | 144/144 |
| 8, width 4 | 1 / 4 / 8 | 71.21 / 147.69 / 208.32 | 71.27 / 147.74 / 204.94 | 144/144 |

Only 5/24 C8 replies from the second manual start matched the
first. The C8 p95 TTFT was 370–380 ms for the two shortcut starts.
These comparisons check command construction and observed behavior.
Same-command restarts can still differ in throughput mode.
[Manual and shortcut passes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### Qwen4 FlashInfer tuning at eight slots

We used one installed build, the width-four throughput settings
and the 24 holdout prompts. The order of the six cold starts was
disabled, fresh, reuse, reuse, fresh and disabled. Each fresh run
started with an empty tactic directory. The two reuse runs read
the first fresh run's cache. The second half reversed client order.
Each enabled start logged two completed autotune steps and two
cache paths, each with 42 records. Both reuse starts had identical
file digests to the first fresh run. The second fresh run wrote
different digests. Both disabled starts logged zero tuning steps.

| Tuning | C1 tok/s | C4 tok/s | C8 tok/s | C8 p95 TTFT ms | C8 vs first disabled | C8 restart matches |
|---|---:|---:|---:|---:|---:|---:|
| Disabled | 71.02 | 147.22 | 204.73 | 388–413 | 48/48 | 24/24 |
| Fresh | 71.18 | 147.96 | 204.34 | 372–377 | 48/48 | 24/24 |
| Reuse | 71.11 | 148.09 | 206.08 | 369–416 | 36/48 | 12/24 |

All C1 and C4 replies matched the corresponding first disabled
pass. Reuse gained 0.66% at C8. Even the two starts sharing the same
tactics gave different outputs. Admission order also varies on this
server, so the cache alone cannot explain those differences. Time to
readiness ranged from 110 to 148 seconds with tuning disabled, 130 to
170 seconds with fresh tuning and 109 to 111 seconds with a populated
cache. We kept autotuning disabled.
[Cache digests, startup and HTTP passes](../../docs/reports/data/2026-12-17-thor-nvfp4/autotune.json)

### Other controls

- Upstream ReplaySSM with FP32 state freed the 1.17 GB intermediate
  allocation at width four and measured 62.44 / 147.09 tok/s at C1 / C4.
  At width eight it measured 67.23 / 142.81. All 96 replies differed
  from the same-width controls. This experiment changed both the state
  representation and the update path.
- Keeping the PLE embedding on device produced 60.27 / 146.00 tok/s
  at width four. All 48 replies matched. Reported weight loading time
  rose from about 70 to 131.5 s on this start.
- Marlin produced 61.06 / 143.40 tok/s at width four. Only three of
  48 replies matched the CUTLASS control. AX retains explicit MoE
  choices without recommending this change.
- A separate four-slot launch with a fresh FlashInfer tuning cache
  measured 60.22 / 95.41 / 146.31 tok/s at C1 / C2 / C4. The matching
  earlier launch without tuning measured 59.99 / 96.11 / 145.08.
  All 96 C1 and C4 replies and 46/48 at C2 agreed with the first
  untuned pass at the same concurrency. Both used the width-four
  FlashInfer draft. This screen compared different plugin builds and
  the C4 difference was below 1%. We left autotuning disabled.
  [Run records](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)

### QSA indices

`AX_QSA_SHORT_CONTEXT=1` requires the entire physical request table to
fit the 2,048-token top-k budget. With a 1,792-token context the widths
were 1,863 and 1,871 slots for draft blocks four and eight. A longer
table stays native from the first forward. This preserves the index
keys a later long request would need. The paged kernel uses SGLang's
compressed counts, including graph padding, and emits 512 relative
indices with unused entries set to −1.

| Index construction, CUDA graph medians | Tensor code, µs | Triton, µs |
|---|---:|---:|
| Prefill, 32 rows | 13.50 | 2.31 |
| Prefill, 256 rows | 26.80 | 9.23 |
| Deferred expansion, 4 rows | 5.45 | 0.94 |
| Deferred expansion, 16 rows | 5.45 | 0.96 |
| Deferred expansion, 32 rows | 5.54 | 0.98 |

Each sample covers 32 replays of 32 operations. Six samples per path
alternate in ABBA order. A separate instrumented server compared native
and candidate indices on the same forward, including CUDA graph replay,
32 boundary requests of 1–1,767 tokens and 48 measured C1/C4 requests.
Verification covered 4, 8, 12 and 16 rows. Packed prefills included
shapes larger than the 256-row kernel limit.
[Device samples](../../docs/reports/data/2026-12-17-thor-nvfp4/kernels.json)

### Long context and repeated prompts

We expanded the context to 4,096 with a 16,384-token KV budget. The
physical request table had 4,175 columns. With short QSA requested,
the plugin reported that the table exceeded the 2,048-token limit
and retained native indexing. Independent `/generate` streams at
C1 and C4 each received 12 prompts of 63, 512, 1,792, 1,984, 2,015, 2,047, 2,048, 2,049,
2,080, 3,072, 3,968 and 4,016 tokens. All returned 64 tokens, reported
speculative verification and had zero cached prompt tokens.

On the first pass, native indexing and the gated shortcut differed
at 3,072 tokens at C1. A cold restart of the native server itself
reproduced the second result. With FlashInfer draft attention and
stable HC, three more passes per client count each on native,
short-context fallback and stable Top-K gave the same output IDs
across all three launches at each client count. The 63-token prompt
differed between C1 and C4. The deterministic server repeated all 12
answers across client counts, three passes and a restart.

We repeated the six passes at width eight with Triton draft attention.
The deterministic run reproduced all 72 sequences from the matching
FlashInfer deterministic passes. With stable HC and the full draft
vocabulary, the 3,072-token prompt changed on the second and third
pass at each client count. The 63-token prompt also differed across
C1 and C4. With the subset, only the 63-token cross-client difference
remained in this run. This does not establish that changing vocabulary
fixes the variability.

The instrumented subset run covered 576 draft replays, including
prompts beyond the 2,048-token draft attention window. All
927,666,432 retained BF16 scores and all 99,792 selected scores
matched the corresponding full projection. The synthetic prompts
repeat each of the first 12 timed screen inputs to the requested
length and truncate the last copy. No prefix caching was used.
[Length-by-length comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/long-context.json)

### Qwen4 occupancy at the context limit

Both shortcuts keep the user context at 1,792 tokens and allocate
2,048 KV positions per slot. We compared this with allocating just the
context length. Each slot count and profile used the smaller control,
two starts with the normal pool, then a second control. Only the total
KV budget changed within each comparison. We verified both KV pools
and the recurrent slot count in the log. Each server ran the same
[ten context tests](#testing-live-kv-capacity) with 64-token pages.

The four bursts per start at exactly 1,792 positions used **1,728
input + 64 output** or **1,664 input + 128 output**. Each length ran
as one fixed group and as independent streams. We sampled the number
of running requests every 120 ms. The table shows the range of peak
occupancy, the number of bursts that reached full occupancy and the
mean time per start for the four bursts. The last column compares
all 20 concurrent groups per start with the corresponding serial
replies on the same server.

| Slots and profile | KV per slot | Peak running | Full bursts | Four bursts s | All 20 groups s | Same as serial |
|---|---:|---:|---:|---:|---:|---:|
| 4 deterministic | 1,792 | 3 | 0/8 | 13.61 | 50.87 | 160/160 |
| 4 deterministic | 2,048 | 4 | 8/8 | 11.05 | 45.70 | 160/160 |
| 4 throughput | 1,792 | 3 | 0/8 | 12.90 | 47.43 | 130/160 |
| 4 throughput | 2,048 | 4 | 8/8 | 10.49 | 42.26 | 128/160 |
| 8 deterministic | 1,792 | 7 | 0/8 | 22.42 | 87.95 | 320/320 |
| 8 deterministic | 2,048 | 8 | 8/8 | 20.45 | 83.90 | 320/320 |
| 8 throughput | 1,792 | 7 | 0/8 | 23.05 | 87.27 | 272/320 |
| 8 throughput | 2,048 | 8 | 8/8 | 20.26 | 81.46 | 262/320 |

The normal pool cut elapsed time for the four exact-limit bursts
by 18.7–18.8% at four slots and 8.8–12.1% at eight. This is a check
of an existing launch choice. It does not establish the minimum KV
budget. Every undersized control returned status 1 from the client
because it missed full occupancy. Both pool sizes recovered the
original sentinel and kept all serial outputs unchanged within a
profile and slot count. None retracted a request. No request stopped
early in the ordinary EOS cases. Each separate forced stop succeeded.
[Allocation, output and occupancy records](../../docs/reports/data/2026-12-17-thor-nvfp4/residency.json)

### DFlash2 and target-only generation near the limit

With the normal pool we also ran the deterministic target alone
and repeated deterministic width eight with the optional mixed
selector enabled. All requests here were greedy. The mixed selector
therefore leaves them on the native greedy path. The table compares
one start per setting at each slot count. Time covers the 20
concurrent groups, excluding the separate serial requests. The
target-only reference used the same length vectors, order, arrival
patterns and greedy stopping rules. A group matches only when every
request matches the target's **serial** output IDs.

| Slots | Server | Concurrent s | Same as own serial | Groups equal to target | Short stream at full load tok/s |
|---:|---|---:|---:|---:|---:|
| 4 | Target only | 87.14 | 80/80 | 20/20 | — |
| 4 | Deterministic | 45.67 | 80/80 | 20/20 | 140.43 |
| 4 | Deterministic with mixed selector | 45.79 | 80/80 | 20/20 | 140.17 |
| 4 | Throughput, width six | 42.29 | 64/80 | 15/20 | 150.14 |
| 8 | Target only | 132.96 | 160/160 | 20/20 | — |
| 8 | Deterministic | 83.86 | 160/160 | 20/20 | 190.59 |
| 8 | Deterministic with mixed selector | 83.93 | 160/160 | 20/20 | 190.66 |
| 8 | Throughput, width four | 81.41 | 131/160 | 2/20 | 205.41 |

The deterministic DFlash2 runs matched the target on all 480
concurrent replies and all 40 serial groups. With the mixed selector
off the speedups over the target alone were 1.91× at four slots
and 1.59× at eight. The throughput rows are the first of the two normal
pool starts in the occupancy table. Their second starts took 42.24
and 81.51 seconds and matched the same number of groups. The last
column uses a separate 24-prompt holdout at 128 output tokens after
the context tests. All four deterministic starts matched the serial
target on this holdout at each concurrency.
[Per-request checks and whole-group digests](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4-capacity.json)

## Tendem NVFP4

We inspected the active draft model during graph warmup. In each of
its five layers the combined gate/up and down projections used ModelOpt
FP4 W4A4, and the QKV and attention output weights used BF16. The
input projection and three selector parameters used BF16. The shared
vocabulary head belonged to the NVFP4 target and used W4A4. The actual
KV allocations were FP8 E4M3 for the target and BF16 for the draft.
Using BF16 target KV in a separate trial lowered C1 / C4 streaming
throughput from 62.06 / 175.10 to 58.50 / 158.55 tok/s. Three of
48 replies matched. The benchmark launcher retains automatic KV selection.

### What the launcher changes

The base plugin can run the paired drafter with just
`--speculative-algorithm FC1_DFLASH_TREE`, the model paths and
`--fp4-gemm-backend flashinfer_cutlass` in addition to the common
benchmark settings. Without the four chain and state variables, it
selected FlashInfer and verified multiple requests as chains. Both
rows below use the **same original code** on the 24-prompt screen.

| Four slots, streaming | C1 tok/s | C2 tok/s | C4 tok/s | Tokens per verify at C4 | C4 p95 TTFT |
|---|---:|---:|---:|---:|---:|
| Paired models, no chain settings | 53.43 | 60.74 | 99.47 | 4.33 | 413 ms |
| Width-eight chain, Triton, batched trees | 62.07 | 103.55 | 175.68 | 6.37 | 363 ms |

The second row sets the chain and state variables before Python
starts. It uses FP32 state, replay for chain rounds, Triton attention
and 32 nodes per request through C4. Only one C1 response and no C2
or C4 responses matched the first row. The same minimal launch at
eight slots gave 54.85 / 100.86 / 127.31 tok/s at C1 / C4 / C8.
This gap motivated a dedicated launcher and a launch-plan hint.
Changing the general fast profile would also change existing replies.

The draft block matters separately. Overriding the pairing with the
drafter config's eight positions gave 51.78 / 88.55 / 148.32 tok/s
at C1 / C2 / C4. Only 5/72 responses matched block 16. The benchmark
uses the paired length even with a standalone copy of the draft.

### Four-slot launcher across restarts

![The Tendem launcher increased streaming throughput at all five client and slot combinations. The largest gain was 74.4% at eight clients.](../../docs/figures/jetson-thor-nvfp4-tendem.svg)

We ran 72 new prompts with four cold server starts in A, B, B, A
order. A used the reference plugin and the minimal paired-model
command. B used the installed wheel and `run_tendem_thor.sh serve 4`.
Both used built-in server warmup, an identical 16,384-token budget,
the same FP4 GEMM backend and disabled radix caching. The first pair
ran C1, C2, C4 and the second C4, C2, C1. The effective draft block
was 16 and the reported verification width was 32 in both lanes.

| Clients | A tok/s | B tok/s | Change | Tokens per verify A → B | p95 TTFT ms A → B | Exact B vs A |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.24 | 65.52 | +6.99% | 6.51 → 6.56 | 199 → 195–200 | 6/144 |
| 2 | 72.78 | 111.31 | +52.92% | 5.11 → 6.67 | 410–415 → 291–292 | 12/144 |
| 4 | 113.25 | 177.60 | +56.82% | 5.00 → 6.55 | 435–440 → 360–369 | 4/144 |

Each lane reproduced all 216 of its own first-pass token sequences
after restart. Most replies changed across lanes. The gains measure
the entire launch configuration, including the switch from FlashInfer
to Triton and enabling batched trees and replay. The two optional
kernels in this change were disabled on these launches.
[Client timings](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

### Eight-slot launcher across restarts

The same experiment at eight slots used 32,768 total tokens, C4
and C8 with the order reversed halfway through. B used the existing
automatic policy of 32 nodes up to four requests and 16 from five.
The optional fused builder and direct-row inverse stayed off.

| Clients | A tok/s | B tok/s | Change | Tokens per verify A → B | p95 TTFT ms A → B | Exact B vs A |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 113.09 | 176.83 | +56.36% | 5.00 → 6.55 | 433–440 → 369 | 4/144 |
| 8 | 156.86 | 273.57 | +74.40% | 4.97 → 5.82 | 500–509 → 394–407 | 6/144 |

Both launches of B gave identical output IDs on all 144 requests.
A repeated all 144 as well. Comparing A to B changes the verification
path, and the small number of exact matches warrants an application
quality check before switching a deployed endpoint.

### Matched Tendem launch arguments

We next held the throughput settings constant, including Triton
attention, speculative replay, a 16-position draft block, 512-token
chunks and the slot-specific tree policy. We installed the reference
and candidate wheels separately. Each slot count used four starts
in reference, candidate, candidate, reference order with alternating
client order. Each mode ran the same 72 prompts per pass.

| Slots | Submission | Clients | Reference tok/s | Candidate tok/s | Full concurrency change |
|---:|---|---|---:|---:|---:|
| 4 | Stream | 1 / 2 / 4 | 65.08 / 110.72 / 177.39 | 65.26 / 110.86 / 177.37 | −0.01% |
| 4 | Fixed | 1 / 2 / 4 | 65.10 / 101.28 / 149.84 | 65.29 / 101.37 / 149.97 | +0.09% |
| 8 | Stream | 1 / 4 / 8 | 65.30 / 177.34 / 274.09 | 65.08 / 177.26 / 273.85 | −0.09% |
| 8 | Fixed | 1 / 4 / 8 | 65.28 / 149.91 / 236.84 | 65.02 / 149.86 / 236.56 | −0.12% |

All 1,728 candidate replies matched the first reference for the
same slot count, client count and submission mode. The references
also reproduced one another. Rate changes stayed within 0.4%
throughout. The large differences in the preceding tables come
from using the optimized launch configuration. These passes used
the original 4,096 KV positions per slot.
[Per-pass results](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

### Prefill capture

Five breakable prefill graphs at 32, 64, 128, 256 and 512 cut capture
from 15.27 to 4.23 s and reported allocation from 1.50 to 0.66 GB on
the first four-slot comparison. All 48 C1 and C4 responses on the
screen matched. With built-in server warmup restored, that trial
measured 62.41 / 174.81 tok/s and also matched all 48.

The larger set changed the decision. With the same installed wheel,
the 30-graph and five-graph launches gave 111.04 / 110.86 tok/s at
C2 and 177.37 / 177.23 tok/s at C4. All 72 C2 replies matched, but
six C4 replies differed, one at the first token. The five-graph server
also ran boundary requests before the timed passes, and arrival order
can affect streaming batches.

At eight slots, capture fell from 14.44 to 3.91 s and 1.48 to 0.86 GB.
At C4, 66/72 streams and 61/72 fixed-group responses matched between
configurations. At C6 and C8, all 288 streams and fixed-group replies
matched. Throughput changes were under 0.5% in both directions. The
launcher retains SGLang's prefill selection and runs the built-in
startup warmup.

### Node policy and request scheduling

The frozen [v1 refresh](../thor_v1_refresh/REPORT.md) forces
`AX_BTREE_NODES_BY_BATCH=2:16` on its four-slot AX servers. The existing
Thor default keeps 32 nodes through four requests. These screen results
use the original plugin with the same drafter and change just the node
table. They quantify a launch choice that predates this patch.

| Client pattern | Nodes at B2–4 | C2 tok/s | C4 tok/s | C2 / C4 output tokens per verify |
|---|---:|---:|---:|---|
| Streaming | 16 | 97.21 | 154.59 | 5.47 / 5.22 |
| Streaming | 32 | 103.79 | 175.64 | 6.27 / 6.37 |
| Fixed | 16 | 83.98 | 134.47 | 5.35 / 5.53 |
| Fixed | 32 | 93.65 | 134.19 | 6.24 / 6.01 |

At C4 the 32-node policy gained 13.6% on independently refilled
streams. Fixed groups changed by −0.2%. Just 1/24 streamed outputs per
pass matched across the two policies at C2 and C4. The A/B controls
below keep node count fixed. At C1 a 64-node trial fell from 62.07 to
55.63 tok/s.

### Installed wheel and larger prompt set

An installed candidate wheel ran the 72-prompt workload using
`tendem.json` to select the draft block and AX defaults to select
attention and replay. The logs confirmed the fused search at B2–4 on
the four-slot server and B2–8 on the eight-slot server. Each cell is
one pass. We changed the node policy between server starts.

| Slots | Policy | C2 stream | C4 stream | C6 stream | C8 stream | C6 fixed | C8 fixed |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Automatic, 32 nodes | 111.04 | 177.37 | – | – | – | – |
| 4 | 16 from B2 | 107.16 | 177.42 | – | – | – | – |
| 8 | Automatic, 16 from B5 | – | 176.81 | 233.44 | 273.16 | 189.38 | 236.59 |
| 8 | Always 32 | – | 177.26 | 232.20 | 271.24 | 197.54 | 234.32 |

All rates are output tok/s. The large C4 difference on the screen
disappeared on this set. The two four-slot policies agreed on 6/72
replies at C2 and 5/72 at C4. At eight slots the policies agreed on
all C4 replies in both modes and on only 9/72 streamed C8 replies.
C8 streaming p95 TTFT was 393 ms with the default table and 496 ms
with 32 nodes. Always using 32 nodes gave the higher C6 fixed-group
throughput. We kept the existing table and explicit override.

### Fixed verification trees at eight slots

We tested a change to the **deterministic** server at `fea2200`.
An isolated copy of the launcher replaced `FC1_TREE_N=32` with
`FC1_TREE_N=16`. We checked the launcher hash, resolved number of
verification nodes and batched tree counters. Both arms kept the
16-position Tendem draft, Triton, 64-token KV pages, 1,024-token
chunks, 17 prefill sizes, 4,608 KV positions per slot, seed 42 and
no radix cache. Each tree kept its node count at every occupancy.
The launcher still uses 32. See the
[decision criteria](../../docs/decisions/2026-12-17-thor-nvfp4.md#testing-a-fixed-16-node-tendem-tree)
and [measurements per restart](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-fixed-tree.json).

The four paired restarts used 16, 32, 32, 16, 32, 16, 16, 32
nodes in order. Pairs one and three ran increasing client counts
and stream before fixed groups. Pairs two and four reversed
both orders. Each cell pools four passes of the same 72 prompts
with 128 tokens each. Gains and wins refer to 16 nodes.

| Mode | Clients | tok/s, 32 → 16 | Gain | Wins | Paired range |
|---|---:|---:|---:|---:|---:|
| stream | 1 | 64.84 → 61.89 | −4.54% | 0/4 | −5.33% to −4.13% |
| stream | 2 | 108.73 → 106.31 | −2.22% | 0/4 | −2.65% to −2.02% |
| stream | 4 | 177.60 → 179.19 | +0.90% | 4/4 | +0.67% to +1.07% |
| stream | 6 | 229.74 → 234.25 | +1.97% | 4/4 | +1.74% to +2.15% |
| stream | 8 | 264.51 → 274.54 | +3.79% | 4/4 | +3.64% to +4.00% |
| fixed | 1 | 64.81 → 61.90 | −4.49% | 0/4 | −5.38% to −4.01% |
| fixed | 2 | 98.16 → 95.55 | −2.66% | 0/4 | −3.33% to −2.31% |
| fixed | 4 | 151.28 → 152.41 | +0.75% | 4/4 | +0.22% to +1.04% |
| fixed | 6 | 197.11 → 202.55 | +2.76% | 4/4 | +2.52% to +2.97% |
| fixed | 8 | 237.08 → 246.78 | +4.09% | 4/4 | +3.71% to +4.31% |

At eight clients the stream p95 TTFT dropped from 439–446 ms
to 396–401 ms. Output tokens per verification fell from
6.611 to 5.992 at every occupancy. In each arm **2,880/2,880**
replies and counts matched the arm's first single-client stream
pass. Across arms just **6/72** sequences matched in each pass.
Two of 72 with 32 nodes and three with 16 nodes matched the
earlier target-only control. No run logged a chain fallback,
short allocation or retracted request.

#### Numerical answers on the two trees

Each start served 88 questions with normal EOS and a 1,536-token
cap under both submission patterns. The same pairs reversed the
submission order. Each tree gave consistent output hashes,
lengths, finish reasons and counts over all eight passes. Both
scored 84/88 under each grading rule and hit the cap twice per
pass. They agreed on **14/88** complete sequences, and on
verification counts for 8/88 replies. Only 12/88 outputs at
32 nodes and 9/88 at 16 matched the target alone.

| Nodes | Tokens | Verifications | Fixed s | Refill s | Mean refill request s | Strict misses, zero-based |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 30,261 | 2,997 | 116.09 | 74.64 | 6.03 | 8, 32, 56, 68 |
| 16 | 30,633 | 3,369 | 112.64 | 67.12 | 5.95 | 8, 32, 68, 82 |

The 16-node tree completed the full refill workload at an
11.21% higher request rate. Mean request time improved only
1.33%. The sum of individual request times divided by eight
was 66.35 s at 32 nodes and 65.46 s at 16. That leaves 8.29
and 1.66 s of wall time respectively when averaged across the
eight client slots. The difference includes idle time at the
end of the queue and client overhead.

A late question at index 82 went from a **correct** 924-token
reply taking 16.68 s on average to an **incorrect** 148-token
reply taking 3.45 s. The opposite score change occurred at
index 56, from 342 to 427 tokens. The two capped positions
changed from 8 and 68 to 8 and 32. This timing includes a
different distribution of work and answers. The
[question-by-question comparison](../../docs/reports/data/2026-12-17-thor-nvfp4/paired-answers.json)
found the same loss and gain on each of eight comparisons.
The input file was pinned independently because the original
client saved only the prompt digest.

The smaller tree cleared the eight-client throughput and TTFT
checks in all four pairs. It missed the single-client rate
requirement and lost a previously correct answer. We kept the
fixed 32-node tree for deterministic serving.

#### Single-client and state checks on the two trees

Four additional starts ran in order 16, 32, 32, 16. On one
client the same 88 questions took **299.06 s with 32 nodes**
and **320.65 s with 16**, averaged over two passes per setting.
All 352 serial replies and verification counts matched the
corresponding multi-client reference for that node count.

We compared two C8 submissions to a one-client pass on 32
synthetic prompt lengths spanning 1,024-token prefill boundaries.
Independent streams kept the forward order. Fixed groups
reversed it and the client restored prompt order before
comparing IDs and counts. Each output had 64 tokens. All
**256/256** matched both checks on their own server. Between
node counts, 16/32 sequences and 14/32 counts matched on the
serial controls. See the [prompt lengths](#long-prompts-on-the-tree-server)
and [comparison commands](../../benchmarks/sglang/README.md#tendem-repeatability-on-jetson-thor).

In the [KV and turnover tests](#testing-live-kv-capacity),
all 16 full bursts reached eight running requests. The 640
concurrent capacity replies and 384 live replies repeated
their serial controls. The tests disconnected 512 additional
chat streams and waited at most 682 ms for idle, including
polling time. All 32 probes, 16 chat survivors and 112 chat
replacements matched. No retractions or unrecovered slots
were observed. Repetition with the same tree size does not make
the two settings interchangeable.

### Chunked prefill and output differences

One eight-slot test let us isolate the first difference. With SGLang
deterministic inference, Triton attention and one tree shape at all
batch sizes, C4 matched C1 on all 24 prompts. At C8, the changed
fixed-group replies lined up with the first request crossing 512
prefill tokens in each group. We saw this for both fixed 16- and
32-node policies, at exactly the same generated positions. All
positions below start at zero. The 16- and 32-node controls each
use their own C1 reference.

| Group | Total prompt tokens | Cumulative length across 512 | Changed request | First different output position |
|---:|---:|---:|---:|---:|
| 0 | 656 | 472 → 552 | 6 | 46 |
| 1 | 609 | 502 → 535 | 14 | 0 |
| 2 | 777 | 434 → 530 | 20 | 4 |

With independent refill, only request 6 differed. The cumulative
positions are calculated from the submitted order in the fixed
groups. They do not reconstruct the scheduler's internal prefill
order for streams. Supplying Triton explicitly bypasses the automatic
node table. We verified the active node counts in the server log and
set `AX_BTREE_NODES_BY_BATCH=0` explicitly for the additional runs.

| Node policy | Chunk size | C8 stream tok/s | C8 fixed tok/s | Stream / fixed equal to C1 |
|---|---:|---:|---:|---:|
| 32, then 16 at B5 | 512 | 232.43 | 209.01 | 3 / 3 |
| 16 | 512 | 231.10 | 205.36 | 23 / 21 |
| 32 | 512 | 238.28 | 214.76 | 23 / 21 |
| 32 | 1,024 | 239.48 | 223.67 | 24 / 24 |
| 32 | Disabled | 227.49 | 223.63 | 24 / 24 |
| 32, one request per prefill | 512 | 225.66 | 200.55 | 24 / 24 |

The larger and disabled chunk settings reproduced the same 32-node
C1 reference. At 1,024 the entire largest group fits. This is a
specific test of the boundary observation. It cannot establish what
happens when prompts or groups exceed 1,024 tokens. The varying node
policy changed many more answers than chunking alone.

Setting `--prefill-max-requests 1` also kept these short prompts
whole. This reduced C8 fixed-group throughput to 200.55 tok/s.
As a negative control we repeated the 1,024-token case without
deterministic inference or the DeepGEMM override. All 32 nodes stayed
enabled. At C8 just 5/24 streamed and 3/24 fixed responses matched
that run's own C1 results, at 247.26 and 216.92 tok/s. Increasing the
chunk size alone did not stabilize that configuration.
[Prompt lengths and divergence positions](../../docs/reports/data/2026-12-17-thor-nvfp4/split-positions.json)
· [Cross-concurrency checks](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

### Deterministic tree startup

Attention and matrix multiplication have separate backend choices.
With eight slots, no prefill chunks, Triton attention and a fixed
32-node tree, the earlier AX build failed during the first warmup
without a matmul override. DeepGEMM rejected the Thor architecture
for a matrix of shape M=256, N=96, K=5,120. We repeated the same
server arguments with the new AX wheel, then removed the explicit
attention and tree-size overrides too. Both tests invoked the AX
CLI directly. The benchmark shell script sets the matmul switch
itself, which would hide an error in AX defaults.

| Run | Attention | Batch-invariant matmul | C8 stream / fixed tok/s | Matches to streamed C1 |
|---|---|---|---:|---:|
| Earlier wheel, fixed tree | Explicit Triton | DeepGEMM | Warmup failed | — |
| Updated wheel, fixed tree | Explicit Triton | Automatic Triton | 225.96 / 223.63 | 120/120 |
| Updated wheel, automatic tree | Automatic Triton | Automatic Triton | 228.13 / 223.80 | 120/120 |

Each successful server handled 24 screen prompts at C1, C4 and
C8 in both modes. Each row excludes its own 24 reference replies.
Both references have the same digest. The log on both new starts
attributes `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` to
the plugin. Across the two servers we also saw all 128 requested
aborts after the first chunk in 480 stress requests, zero request
errors and 16/16 greedy matches in the mixed checks.
[Launch and stress checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)
· [Per-pass comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

The next four starts used earlier, updated, updated and earlier
wheels. We held the matmul switch at zero for all four so each
could start. The server command specified deterministic inference
and disabled chunking. It left attention and the node table to AX.
The second pair reversed client counts. Both earlier starts logged
SGLang's deterministic FA3 fallback before ultimately using Triton.
Both updated starts chose Triton before that fallback. We confirmed
the final backend through the server and the node counts through
AX's runtime counters.

| Mode | Wheel | Automatic nodes | C1 / C4 / C8 tok/s | C8 vs C1 | C8 vs first start |
|---|---|---|---:|---:|---:|
| Stream | Earlier | Switch at B5 | 57.58 / 152.16 / 213.92 | 4/48 | 24/24 |
| Stream | Updated | Fixed 32 | 57.34 / 151.50 / 222.89 | 48/48 | 24/24 |
| Fixed | Earlier | Switch at B5 | 57.66 / 138.19 / 214.39 | 4/48 | 24/24 |
| Fixed | Updated | Fixed 32 | 57.58 / 138.05 / 223.27 | 48/48 | 24/24 |

The last column compares restarts of the same wheel. All C1 and C4
outputs matched the same streamed C1 reference. C8 throughput rose
4.19% for streaming and 4.14% for fixed groups on these short inputs.
The C8 output change limits any inference about time per verification
round. The earlier wheel here is the intermediate `twheel10`, which
already includes the tree hot-path changes. The updated wheel is
`twheel16`.
[Wheel hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/inputs.json)
· [Cold starts](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

### Separating the node policy and deterministic inference

We held the prefill chunk at 512, explicitly selected Triton attention,
set the batch-invariant DeepGEMM switch to zero and specified the
node policy on all four eight-slot starts. Each mode used 72 new
prompts at C1, C4 and C6, followed by eight passes at C8.
“Switch” selects 32 nodes through B4 and 16 from B5. Each row uses
its own streamed C1 output as the reference.

| Deterministic | Nodes | Mode | C8 tok/s | C4 vs C1 /72 | C6 vs C1 /72 | C8 vs C1 /576 | C8 repeats /504 |
|---|---|---|---:|---:|---:|---:|---:|
| Off | 32 | Stream | 271.37 | 6 | 6 | 47 | 490 |
| Off | 32 | Fixed | 235.55 | 5 | 6 | 48 | 504 |
| Off | Switch | Stream | 273.57 | 6 | 5 | 48 | 504 |
| Off | Switch | Fixed | 236.66 | 5 | 7 | 56 | 504 |
| On | 32 | Stream | 261.33 | 72 | 72 | 568 | 502 |
| On | 32 | Fixed | 235.09 | 72 | 66 | 504 | 504 |
| On | Switch | Stream | 276.36 | 72 | 5 | 48 | 504 |
| On | Switch | Fixed | 246.09 | 72 | 6 | 48 | 504 |

The last column compares C8 passes two through eight with the first
C8 pass in the same mode. The deterministic switching configuration
reproduced all 504 C8 streams yet agreed with C1 on only six of 72
per pass. That distinction matters when one caller's batch size
depends on other traffic. AX now leaves the automatic node table
unset on deterministic SM110 tree launches. Explicit settings still
take precedence.
[Pass counts, node counters and digests](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

The reverse run restarted the four configurations in reverse order
and measured C8, C6, C4 and C1 once per mode. Comparing these to
the first corresponding passes gave 2,303 exact matches in 2,304
comparisons. The one difference was a C8 stream with deterministic
inference and a fixed 32-node tree.

The fixed-group failures under deterministic inference with 32 nodes
also replicated the screen's boundary effect. In both launch orders,
the C6 groups had six requests crossing the 512-token boundary and
the C8 groups had nine. Exactly those requests changed in each case.
All C4 groups fit. By contrast, the varying node policy affected far
more replies than the boundary count predicts.
[Input lengths, projected boundaries and first differing positions](../../docs/reports/data/2026-12-17-thor-nvfp4/split-positions.json)

### Long prompts on the tree server

We constructed 32 longer inputs by repeating or truncating the first
32 interleaved prompts in the 72-prompt holdout. Their lengths range
from 63 to 3,904 tokens. Groups of eight cover short prompts, the
512- and 1,024-token boundaries, prompts between 1,512 and 3,872
tokens, and a group entirely above 3,775 tokens. We asked for 64
output tokens and checked the reported input length, zero cached
tokens, positive verification counts and the entire output. Each
start ran C1 streamed, C8 fixed and C8 streamed, then the reverse
sequence with group and prompt order reversed. A pass uses 32
requests. Matches below exclude the first C1 pass.

| Profile | C1 tok/s | C8 fixed / stream tok/s | C8 stream p95 TTFT s | C8 fixed / stream matches vs C1 | All matches |
|---|---:|---:|---:|---:|---:|
| Throughput launcher, chunk 512 | 40.45 | 75.77 / 75.37 | 9.06 | 33 / 35 | 100/160 |
| Deterministic, 32 nodes, chunk 512 | 39.17 | 71.18 / 71.00 | 9.27 | 44 / 44 | 120/160 |
| Deterministic, 32 nodes, chunk 1,024 | 40.25 | 73.88 / 73.71 | 9.12 | 50 / 45 | 127/160 |
| Deterministic, 32 nodes, no chunking | 37.27 | 55.38 / 55.32 | 15.91 | 64 / 64 | 160/160 |

The p95 here pools 64 C8 streams from both orders. Rates use the
sum of the timed group durations and include long prefills. All
four starts repeated their own 32 C1 outputs. The three deterministic
starts also had identical C1 hashes for all four groups. The 1,024
setting reproduced the short test yet changed 33 longer replies.
With chunking off, the runtime set no automatic prefill graph sizes
and logged that it disabled prefill graphs. Host memory available
at group boundaries reached 75.2 GiB on that run and 84.4 GiB on
the 512-token deterministic control. These samples can miss transient
allocations during a forward.
[Lengths, digests, first mismatches and timings](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Deterministic prefill budgets on eight slots

The long test above exposed a cost of disabling chunking. We ran
eight more servers with Triton attention, 32 nodes, deterministic
inference and 32,768 total KV tokens. Each ran the same 32 long
prompts, then the separate 24 short prompts at C1, C4 and C8 in
both streaming and fixed batches.

The budget is `--max-prefill-tokens`. The request count is
`--prefill-max-requests`. A blank request limit lets the scheduler
group requests as usual. These controls affect work admitted for
a prefill, while the per-request context stays at 4,096. The full
graph list contains 22 sizes from 32 through 4,096. The 512-token
case used SGLang's automatic list of 30 sizes.

| Chunk | Budget | Requests | Graphs | Long C8 fixed / stream tok/s | Long p95 TTFT s | Short C8 fixed / stream tok/s | Min available GiB |
|---|---:|---:|---|---:|---:|---:|---:|
| Off | 16,384 | — | Off | 56.03 / 56.19 | 15.84 | 224.05 / 226.59 | 75.2 |
| Off | 4,096 | — | Off | 60.04 / 60.25 | 14.50 | 223.48 / 217.94 | 80.9 |
| Off | 4,096 | — | Full | 59.90 / 59.89 | 14.52 | 223.85 / 239.71 | 79.4 |
| Off | 16,384 | — | Full | 55.86 / 56.00 | 15.90 | 223.70 / 239.46 | 73.6 |
| 512 | 16,384 | 1 | Auto | 69.85 / 69.90 | 9.53 | 200.67 / 226.18 | 84.4 |
| 4,096 | 16,384 | 1 | Full | 64.19 / 64.25 | 11.36 | 200.12 / 225.14 | 82.6 |
| 8,192 | 16,384 | 2 | Full | 59.63 / 59.81 | 14.72 | 213.91 / 235.58 | 79.3 |
| Off | 8,192 | — | Full | 57.95 / 58.03 | 14.89 | 223.74 / 238.81 | 78.1 |

All eight servers matched the unchunked C1 digests and reproduced
160/160 long and 120/120 short replies against their respective
streamed C1 passes. The minimum in the last column uses group
boundaries. The scheduler could split long prompts at 512 and still
match C1 when each prefill handled just one request. This avoids
placing the first part of a new prompt in the unused space at the
end of another prompt's chunk. It also prevents short prompts from
sharing a prefill, lowering short fixed-group throughput by 10.4%
against the unchunked 4,096-budget run with graphs. The 512 run used
14.76 s and 1.11 GB during prefill capture, compared with 24.56 s
and 2.00 GB for that 4,096-budget run.
[Long tests](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)
· [Short tests](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)


### Packing short requests without splitting the next prompt

We tried a local scheduler change. When a prefill already has work
and a new prompt would spill into another chunk, the diagnostic
returns the stock scheduler's `AddReqResult.OTHER` for that request.
The next prefill can admit it first. The first request can still
span multiple chunks. The two single-request controls set
`--prefill-max-requests 1`. The last control disables chunking and
requests a budget of 1,024 tokens with 13 graph sizes up to 1,024.
The table reports one cold start per row with eight slots. We used
the same fixed 32-node tree for all six.

| Chunk and policy | Short C8 fixed / stream tok/s | Long C8 stream tok/s | Long p95 TTFT s | Staggered tok/s | Staggered p95 TTFT s | Capture s | Min available GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512, one request | 200.68 / 226.30 | 69.98 | 9.51 | 89.27 | 5.79 | 15.05 | 84.4 |
| 512, fit diagnostic | 221.39 / 239.07 | 71.31 | 9.52 | 90.02 | 5.32 | 14.54 | 84.4 |
| 1,024, one request | 200.34 / 226.02 | 72.44 | 9.00 | 90.00 | 5.25 | 19.78 | 83.9 |
| 1,024, fit diagnostic | 223.63 / 239.71 | 74.17 | 9.09 | 90.81 | 4.78 | 18.39 | 83.9 |
| 2,048, fit diagnostic | 223.72 / 239.51 | 70.77 | 9.75 | 90.00 | 5.23 | 22.47 | 83.3 |
| Off, 1,024 budget | 223.80 / 239.34 | 66.65 | 11.61 | 88.13 | 6.69 | 7.75 | 81.7 |

The 1,024 fit diagnostic logged 132 of 975 prefills with multiple
sequences, including 18 with eight. All 1,288 prefills in the
corresponding single-request run logged one. With chunking off,
a request can exceed the budget, and the scheduler has a separate
path for requests ignoring EOS. The last server logged a prefill
with 4,478 new tokens. A budget of 1,024 cannot serve as a hard
allocation or context limit.

For the staggered test we shuffled 48 short, 24 medium and 24 long
requests drawn from the 32-prompt length test. Interarrival times
were exponential with rate 1.6 requests/s and seed 42. Each reply
contained 64 tokens. The clock started before dispatch and stopped
after the last completion. The test includes time waiting for the
next arrival. The 1,024 fit diagnostic had p95 TTFT of 4.94 s for
short prompts and 4.63 s for long prompts in this arrival order.
Completion time was 8.64 s at p95 with a maximum of 10.50 s.
Memory is host `MemAvailable` sampled every 50 ms during the length
and arrival checks. It includes other uses of unified memory.

Every row reproduced the unchunked reference on the 32 long prompts
and 24 short prompts. Comparisons against same-server C1 gave
160/160 long, 120/120 short, 128/128 on a separate 16-prompt
boundary test, 32/32 in deliberately mixed length groups and 96/96
staggered. On each server a 4,032-token input received 64 tokens.
The 4,095+1, 4,096+1 and 4,100+1 probes returned HTTP 400. A
subsequent 63+64 probe reproduced its earlier response. Each of the
six 160-request stress tests confirmed 44 explicit aborts.

[Prompt sizes, hashes, admission counts and latency](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)
· [Short comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

### Unchunked prefill across 16 cold starts

With deterministic inference and the fixed 32-node tree, we ran
each slot count in this order, then reversed it. The four cases
were the stock 16,384-token prefill budget with no captured prefill
graphs, then a 4,096 budget with explicit graph lists ending at
4,096, 1,024 or 512. All runs had chunking off. The explicit lists
contained 22, 13 and 9 sizes. We pooled the two starts for each
row. Short and long are streaming output tok/s at the slot count.
The last two columns use the staggered arrival test above.

| Slots | Budget | Graph max | Short | Long | Long p95 TTFT s | Staggered tok/s | Staggered p95 TTFT s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 16,384 | Off | 149.99 | 55.30 | 7.55 | 81.27 | 11.82 |
| 4 | 4,096 | 4,096 | 160.40 | 55.74 | 7.24 | 82.62 | 10.93 |
| 4 | 4,096 | 1,024 | 161.06 | 56.34 | 7.30 | 83.47 | 10.01 |
| 4 | 4,096 | 512 | 160.86 | 56.40 | 7.22 | 83.46 | 10.01 |
| 8 | 16,384 | Off | 222.94 | 55.73 | 15.88 | 86.84 | 7.46 |
| 8 | 4,096 | 4,096 | 239.34 | 59.61 | 14.52 | 87.01 | 7.34 |
| 8 | 4,096 | 1,024 | 239.14 | 60.14 | 14.49 | 88.08 | 6.74 |
| 8 | 4,096 | 512 | 238.94 | 60.04 | 14.49 | 87.96 | 6.82 |

Relative to the first row for each slot count, the explicit cases
change **both** the prefill budget and the captured graphs. To isolate
the graph limit, compare the three 4,096-budget rows. The 1,024 list
took 7.56–8.02 s to capture across the two slot counts. The 4,096
list took 24.28–24.44 s for little change in throughput. At eight
slots, the minimum observed host memory available was 80.4 GiB for
the 1,024 list, versus 78.8 GiB for 4,096.

All 8,192 output comparisons matched their respective references.
These included 2,560 long, 1,536 short, 2,048 medium (129–349 input
tokens), 512 mixed-length and 1,536 staggered requests. Each long
serial pass also matched the earlier unchunked control. All 16
servers accepted a 4,032-token prompt with 64 generated tokens.
Requests for one token after 4,095, 4,096 or 4,100 input tokens
returned HTTP 400 on this stack. Each server then reproduced a
63-token prompt's reference reply.
[Paired timing and context checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)
· [Short prompt references](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)

### Lowering the unchunked prefill budget

To isolate the scheduler budget, we held all 13 prefill graph
sizes fixed through 1,024 and kept chunking off. The 4,096 rows
repeat the controls above. Two starts per setting ran the same
short, long, medium, mixed-length, staggered and boundary tests.
The short and long columns are streaming output tok/s at capacity.

| Slots | Budget | Short | Long | Long p95 TTFT s | Staggered tok/s | Staggered p95 TTFT s | Min available GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4,096 | 161.06 | 56.34 | 7.30 | 83.47 | 10.01 | 81.9 |
| 4 | 1,024 | 160.82 | 59.90 | 5.33 | 83.59 | 10.00 | 84.9 |
| 8 | 4,096 | 239.14 | 60.14 | 14.49 | 88.08 | 6.74 | 80.4 |
| 8 | 1,024 | 239.98 | 66.66 | 11.61 | 88.13 | 6.69 | 81.6 |

With the smaller budget, long streaming throughput improved by 6.31%
at C4 and 10.84% at C8. Long-prompt p95 TTFT fell by 26.96% and
19.92% respectively. The effect is much smaller for staggered arrivals.
The four 1,024-budget starts matched all 2,048 reference outputs,
including the 384 staggered replies. Graph capture took 7.62–7.75 s.

Three additional eight-slot screens changed the budget and graph
maximum together. At 512, 768 and 1,536 tokens the long rates were
66.38, 66.58 and 66.33 tok/s. The corresponding short fixed-group
rates were 219.73, 223.06 and 223.73 tok/s. There was little benefit
to a larger list. We selected the 1,024 budget and graph maximum
for the unchunked control. The context limit remains 4,096.
[Paired results and individual sweeps](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Unchunked launcher on the 72-prompt holdout

With unchunked prefill, a 1,024-token budget and 13 graph sizes,
we restarted the installed launcher in order eight, four, four,
eight slots. The original pool provided 4,096 KV positions per slot.
Each submission method ran each client count once per start except
C8, which ran eight passes per start. We reversed the client order
for the second start at each slot count.

| Slots | Clients | Streaming tok/s | Fixed tok/s | All replies equal to first streamed C1 |
|---:|---|---:|---:|---:|
| 4 | 1 / 2 / 4 | 65.28 / 109.24 / 178.33 | 65.30 / 98.81 / 152.03 | 864/864 |
| 8 | 1 / 4 / 6 / 8 | 65.02 / 178.28 / 230.53 / 265.29 | 65.02 / 151.99 / 197.97 / 239.03 | 3,168/3,168 |

The counts include the first 72 reference responses. A separate
eight-slot confirmation ran C8, C4 and C1 for both methods. All
432 outputs matched the same reference. On the 24-prompt screen,
all six passes matched the screen's own serial reference.

We also exercised the `--prefill-boundaries` command at eight
slots, submitting the original 32 lengths with a reference file
across four invocations. The unchunked server matched on 160/160
comparisons. A negative control with 512-token chunks had 8,
9, 11 and 11 differences on streamed forward, fixed forward,
fixed reverse and streamed reverse comparisons. Each invocation of
`--require-exact` correctly exited 1 on the negative control. The
serial reference hashes matched between the two servers. The
[near-limit tests](#disentangling-page-alignment-and-kv-capacity)
below expose a separate problem at higher occupancy.
[Pass counts and matches](../../docs/reports/data/2026-12-17-thor-nvfp4/repeatability.json)
· [Boundary CLI results](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### KV pages and speculative reservations

Before changing chunk sizes, we compared one cold start per page
size with chunking disabled, the 16,384 prefill budget and the same
deterministic eight-slot tree. The logs confirmed eight recurrent
slots and both KV pools at 32,768 positions. The one-token row
reuses the first unchunked control. Retraction events count scheduler
warnings once per line. The request total sums the counts on those
lines. A request could be retracted more than once.

| Tokens per page | Reserve per request | Events / retracted requests | Long C8 tok/s | p95 TTFT, s | Long IDs vs C1 | Staggered IDs vs C1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0 / 0 | 55.41 | 15.83 | 160/160 | 96/96 |
| 64 | 512 | 4 / 4 | 52.66 | 16.14 | 160/160 | 96/96 |
| 128 | 1,024 | 4 / 8 | 50.80 | 18.66 | 160/160 | 96/96 |
| 256 | 2,048 | 12 / 18 | 47.99 | 19.91 | 158/160 | 96/96 |

SGLang 1.0.0 resolves the tree to 15 speculative steps, top-k two
and 32 verification positions. For this configuration,
`sglang/srt/mem_cache/allocation_sizing.py` computes a decode reserve
of `2 * max(15 * 2, 32)` at page size one. With larger pages of size
`p`, it uses `2 * max(ceil((p - 1 + 15) / p) * p * 2, 32)`.
The allocator rounds the committed length plus this reserve to a
page boundary. This calculation describes how far allocation can
run ahead of the current sequence. It does not extend the context
limit.

All four C1 group digests matched across the page sweep. Both misses
on the largest pages occurred on prompt index 20, length 2,559,
at zero-based output position 18, once in each forward submission
mode. Each forward run logged a full pool after prefilling the first
seven prompts of that group (16,870 tokens). All reverse replies
matched. These observations motivated a separate capacity control.
They do not isolate the effect of the retraction from batch order
or page allocation.
[Page settings, counts and first differences](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Chunk boundaries, EOS and close-to-full contexts

We repeated the page test with 1,024-token chunks and the same
16,384-token prefill budget. Each row is one fresh eight-slot
server with 32,768 KV positions. The last row also applies the
[experimental scheduler change](#packing-short-requests-without-splitting-the-next-prompt).
The events and request totals cover the full run, including the
new tests below.

| Page | Events / retracted requests | Long C8 tok/s | p95 TTFT, s | Long | Boundary | Mixed lengths | Staggered | EOS tests | Near limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 / 2 | 74.62 | 9.20 | 131/160 | 114/128 | 26/32 | 92/96 | 153/160 | 9/16 |
| 64 | 6 / 6 | 70.56 | 9.30 | 160/160 | 128/128 | 32/32 | 96/96 | 160/160 | 16/16 |
| 128 | 8 / 14 | 67.71 | 9.21 | 160/160 | 128/128 | 32/32 | 96/96 | 160/160 | 16/16 |
| 256 | 26 / 40 | 59.28 | 9.34 | 154/160 | 128/128 | 32/32 | 96/96 | 160/160 | 16/16 |
| 1, fit diagnostic | 2 / 2 | 73.85 | 9.04 | 160/160 | 128/128 | 32/32 | 96/96 | 160/160 | 14/16 |

For the EOS test, 32 prompts of 64 to 4,032 tokens each had a
64-token output limit. We repeated the ordinary stopping policy in
forward, reverse and seed-42 shuffled order. Two further orders
mixed eight requests ignoring EOS, eight with explicit stop IDs
drawn from their serial replies, and 16 with ordinary EOS. Each
comparison checked IDs, completion count and finish type against
C1 with the same stopping policy. The five servers agreed on both
serial digests.

Finally we streamed eight prompts of 3,999 to 4,032 tokens to
64 output tokens, first serially and then at C8 in both orders.
All five servers produced the same serial digest and passed a
short prompt check after both bursts. The fit diagnostic missed
one reply per order despite its earlier perfect long-prompt
result. The two larger page sizes that passed all comparisons
still incurred repeated retractions. This ruled out using those
page sizes with the original KV pool.

[Page, EOS, pressure and recovery results](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Disentangling page alignment and KV capacity

Two diagnostic launches recorded the committed prefix and new token
count at each prefill admission. A partial admission leaves some
prompt tokens for another step. We counted the admissions where
the new prefix length was not divisible by 64. The second interval
includes the EOS and near-limit tests.

| Page | Boundary tests, partial / unaligned | EOS interval, partial / unaligned | Long matches | EOS matches |
|---:|---:|---:|---:|---:|
| 1 | 357 / 223 | 424 / 268 | 131/160 | 153/160 |
| 64 | 374 / 0 | 411 / 0 | 160/160 | 160/160 |

The 64-token pages still allowed several requests per prefill. In
the first interval 105 partial admissions followed another request
within the same step. The test associates alignment with the observed
matches. It does not isolate rounding in a specific GDN kernel.

We doubled the eight-slot pool to 65,536 positions while retaining
the 4,096 context. Each cell used a separate cold start with a
16,384 prefill budget. All eight starts completed without retractions.

| Page | Unchunked C8 tok/s | 1,024 chunks C8 tok/s | Chunked p95 TTFT s | Chunked long | Chunked EOS | Chunked near limit |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55.95 | 73.36 | 9.13 | 128/160 | 153/160 | 12/16 |
| 64 | 55.44 | 73.66 | 9.34 | 160/160 | 160/160 | 16/16 |
| 128 | 55.45 | 73.86 | 9.26 | 160/160 | 160/160 | 16/16 |
| 256 | 56.09 | 73.57 | 9.20 | 160/160 | 160/160 | 16/16 |

Every unchunked start matched on the long, boundary, mixed-length,
staggered, EOS and near-limit cases. Chunked unit pages still failed
in all six categories. A larger pool by itself cannot correct those
differences. With all 65,536 positions available, the largest page
size recovered the six long replies missed at 32,768 positions.
This does not prove that retraction caused each miss.

We then used the runtime's per-request speculative reserve at
1- and 64-token pages. Each row is one eight-slot start. The last
column compares the near-limit C8 bursts against C1. The first
two rows use exactly the same token pool but different unchunked
budgets and graph sizes.

| Page | Chunk | Budget | Pool | Retracted | Long tok/s | Long p95 s | Near-limit time, s | Near-limit matches |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Off | 16,384 | 32,768 | 2 | 56.09 | 15.84 | 20.50 | 14/16 |
| 1 | Off | 1,024 | 32,768 | 2 | 66.60 | 11.61 | 16.85 | 14/16 |
| 1 | Off | 1,024 | 33,280 | 0 | 66.57 | 11.60 | 15.20 | 16/16 |
| 64 | 1,024 | 16,384 | 36,864 | 0 | 73.70 | 9.33 | 13.02 | 16/16 |

All four near-limit serial digests matched, and all four servers
passed the five other categories. The last two rows cost 7.55 s
and 17.84 s to capture prefill graphs, respectively, with logged
graph allocations of 0.83 and 1.47 GB. Available host memory
sampled during the prompt tests is a separate measurement.
[Admission observations, larger pools and smaller reservations](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Occupancy at the context limit

We separately compared 4,096 and 4,160 KV positions per slot on the
same installed wheel with unit pages. We ran original, larger, larger,
original at each slot count and profile. Each start used slot-sized
groups from family positions 32–39. We tested 3,904 + 64, 4,032 + 64,
3,968 + 128 with EOS ignored, then 4,032 + 64 with ordinary EOS.
Each test ran serially, as a fixed batch, and in the reverse order
with independent streams or another fixed batch for ordinary EOS.
The client sampled `/v1/loads` every 120 ms. The log confirmed
the requested KV allocation for both target and draft, and the
requested recurrent slot count.

The occupancy and time columns below cover only the two groups
that fill the context with EOS ignored, eight bursts per cell.
Full means at least one observation with all slots running. Time
is the mean per burst. The short tests used 24 prompts and 128
output tokens with two passes per mode on each start.

| Slots | Profile | Full bursts | Mean seconds | Short stream tok/s | Short fixed tok/s |
|---:|---|---:|---:|---:|---:|
| 4 | Throughput | 0 → 8 | 8.128 → 7.714 | 181.83 → 181.84 | 160.40 → 160.38 |
| 4 | Deterministic | 0 → 8 | 9.482 → 9.201 | 182.81 → 182.60 | 156.58 → 156.34 |
| 8 | Throughput | 0 → 8 | 13.891 → 13.752 | 255.24 → 255.37 | 235.59 → 235.62 |
| 8 | Deterministic | 0 → 8 | 16.676 → 16.591 | 265.35 → 265.55 | 239.73 → 240.05 |

In all 32 original bursts the observed maximum was one request
short of capacity. All 32 larger-pool bursts reached full occupancy.
A further four starts at 4,159 positions per slot also filled all
slots in 16/16 bursts. The extra 64 positions follow the sizing
formula. The experiment does not identify a minimum.

There were no retractions in these 20 starts. With the two main
budgets the deterministic servers matched C1 in 384/384 concurrent
comparisons across the four tests. Throughput mode had 90 and 96
differences out of 192 on the original and expanded pools, respectively.
All tests recovered the short sentinel and returned to zero used
tokens. The smallest observed host memory available during a
concurrent pass exceeded 82 GiB. This check covers occupancy and
recovery, without establishing a CUDA peak-memory bound.

We also ran the public `--fill-context` client on the first launch
of each budget and slot count with deterministic inference. It
checked eight 4,032-token prompts at C1 and full concurrency,
then a reversed fixed pass against the streaming reference. All
96 non-reference replies matched. Token checks alone would have
missed the original occupancy limit.
[Occupancy samples, retractions, output digests and CLI checks](../../docs/reports/data/2026-12-17-thor-nvfp4/kv-capacity.json)

### Repeating deterministic prefill with 64-token pages

We held the draft at 16 positions, the tree at 32 nodes and the
context at 4,096 tokens. With 64-token pages the speculative reserve
is 512 positions per request. The pool therefore used 18,432 positions
at four slots or 36,864 at eight. These servers used 1,024-token
chunks, the 16,384-token prefill budget and 38 automatically selected
prefill graph sizes. The eight-slot results include the first start
in the [capacity comparison](#disentangling-page-alignment-and-kv-capacity).
Rates pool three independent starts at each slot count. Each p95
range gives the smallest and largest per-start p95.

| Slots | Long stream tok/s | Long p95 TTFT s | Staggered p95 TTFT s | Short stream / fixed tok/s | Capture s | Capture GB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 65.35 | 4.23–4.25 | 7.95–7.98 | 161.10 / 139.43 | 18.42–19.01 | 1.13–1.34 |
| 8 | 74.10 | 9.11–9.33 | 4.85–4.99 | 239.27 / 223.39 | 17.78–18.17 | 1.43–1.47 |

The long rate uses 64 streams of 64 tokens per start across both
orders. Short runs use the 24-prompt screen and 128 output tokens.
The separate eight-slot unchunked control with the 64-position
reserve measured 66.57 tok/s on long prompts, a p95 of 11.60 s
and 238.69 / 223.21 tok/s on short prompts. Its capture took 7.55 s
and 0.83 GB. The chunked configuration improved long throughput at
the cost of more capture time and memory.

| Compared to serial generation | Four slots, three starts | Eight slots, three starts |
|---|---:|---:|
| Long prompts | 480/480 | 480/480 |
| Chunk boundaries | 384/384 | 384/384 |
| Mixed lengths | 48/48 | 96/96 |
| Staggered | 288/288 | 288/288 |
| EOS and stop IDs | 480/480 | 480/480 |
| Near the context limit | 48/48 | 48/48 |

All serial long-prompt digests matched the unchunked control.
Across the six starts we saw zero retractions. These tests compare
3,504 repeated replies on fixed prompt sets. A match at the context
limit does not tell us how many requests were resident together.
[Long and boundary records](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Full occupancy on a second Tendem prompt set

We selected indices 20–27 per family, interleaved code, math and
chat, and used the same 24 prompts on both configurations. For the
context tests we repeated and truncated these inputs. We held the
context at 4,096, enabled deterministic inference and fixed the
tree at 32 nodes. Each slot count used fresh starts in A B B A
order.

* **A** used one-token pages, 4,160 positions per slot, unchunked
  prefill, a 1,024-token budget and 13 prefill graph sizes.
* **B** used 64-token pages, 4,608 positions per slot, 1,024-token
  chunks, a 16,384-token budget and 38 prefill graph sizes.

The ten cases included uniform 3,904 + 64, 4,032 + 64 and
3,968 + 128 requests with EOS ignored, normal EOS stopping,
uneven long contexts and mixtures of short and long inputs.
Each case ran serially first. Then we sent a fixed group and
reversed the order for a streaming group. The two normal-EOS
cases used a second fixed group instead. The last two streaming
cases staggered arrivals by up to 680 ms.

We sampled scheduler load every 120 ms. The clock for a group
started before sending it and ended after all replies, excluding
the idle checks. The table averages the sum of the 20 concurrent
group times across two starts. The two short rates use **separate**
128-token runs on the original 24 prompts. Each rate pools six
passes at the configured slot count.

| Slots | Long and mixed total A → B, s | Time saved | Short stream A → B, tok/s | Short fixed A → B, tok/s | Short stream p95 TTFT A → B, ms |
|---:|---:|---:|---:|---:|---:|
| 4 | 156.75 → 139.48 | 11.02% | 166.27 → 165.73 | 149.91 → 149.33 | 363–370 → 363–364 |
| 8 | 282.84 → 248.20 | 12.25% | 235.91 → 235.64 | 222.72 → 221.53 | 427–435 → 426–428 |

Every start produced 5,782 tokens in the four-slot concurrent
tests or 11,460 at eight slots. The serial digests agreed across
both configurations, and all 960 concurrent replies matched their
serial controls. All 48 short passes matched the initial stream
for the respective slot count. We observed zero retractions, and
each test returned to zero used KV tokens.

Across A and B we saw full occupancy in all 32 exact-limit groups
with EOS ignored. Across **all** cases each configuration reached
full occupancy in 40/40 four-slot groups and 36/40 eight-slot groups.
With mixed lengths and normal EOS the eight-slot sampler saw seven
active requests at most. Six of the eight replies stopped before
the token limit in that case. Sampling can miss short overlaps.
[Request lengths, per-group checks and memory samples](../../docs/reports/data/2026-12-17-thor-nvfp4/capacity-confirmation.json)

### Capacity controls with 64-token pages

Keeping the same workload, graphs and chunks as B, we tried
4,096 and 8,192 KV positions per slot in one more start each.
The 4,608-position comparison uses the two B starts above.
The full column counts observations of all slots in use on the
4,032 + 64 and 3,968 + 128 groups, in both orders. The last
column counts all replies against C1, including normal EOS.

| Slots | KV per slot | Total time per start, s | Full | Retracted requests | Matches |
|---:|---:|---:|---:|---:|---:|
| 4 | 4,096 | 146.18 | 0/4 | 4 | 80/80 |
| 4 | 4,608 | 139.48 | 8/8 | 0 | 160/160 |
| 4 | 8,192 | 139.42 | 4/4 | 0 | 80/80 |
| 8 | 4,096 | 251.17 | 0/4 | 2 | 160/160 |
| 8 | 4,608 | 248.20 | 8/8 | 0 | 320/320 |
| 8 | 8,192 | 248.33 | 4/4 | 0 | 160/160 |

At 4,096 positions the observed maximum was always one short
on the exact-limit groups. The retractions occurred on **other**
requests. The 3,904 + 64 groups had one retraction in each order
on both servers. The last mixed-length group also had one in each
order at four slots. Both larger capacities avoided all six. The
largest pool brought no measurable advantage here. This comparison
checks the runtime's calculated reserve without finding the minimum
safe allocation.
[Occupancy and retraction counts](../../docs/reports/data/2026-12-17-thor-nvfp4/capacity-confirmation.json)

### Limiting deterministic prefill to 13 graph sizes

The 38 prefill graphs in B include sizes we can omit for these
prompts. We kept the page size, chunk length and KV pool, requesting
only 32, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896 and
1,024 tokens. All four starts captured this list. Each slot count ran
twice on the [long and staggered workloads](#repeating-deterministic-prefill-with-64-token-pages).

| Slots | Long stream tok/s | Long p95 TTFT s | Staggered p95 TTFT s | Short stream / fixed tok/s | Capture s | Capture GB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 65.19 | 4.23–4.26 | 8.05–8.11 | 160.28 / 139.15 | 7.56–7.72 | 0.70–0.71 |
| 8 | 73.77 | 9.30 | 4.98–5.01 | 238.90 / 223.48 | 7.58–7.62 | 0.79–0.83 |

Capture saved at least ten seconds per start. Long and short rates
were within 0.6% of the 38-graph results. The four-slot staggered
p95 rose by roughly a tenth of a second. All 2,336 replies on long,
boundary, mixed-length, staggered, EOS and near-limit comparisons
matched serial generation. None of the four servers retracted a
request. Capture sizes come from SGLang's log.
[Graph lists and per-start results](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Four-token prefill after a full batch

We ran two more starts per slot count on the second prompt set,
retaining 64-token pages, 4,608 positions per slot and the 13-size
list. The ten context tests took 139.50 s with four slots and
248.10 s with eight. All 480 concurrent replies matched serial
generation, all 16 exact-limit bursts filled the server and no
requests were retracted. Short streaming and fixed rates were
165.46 / 149.13 tok/s at four slots and 234.33 / 219.64 at eight.

At eight slots there was a repeatable **first-burst latency cost**.
Each start ran three passes of 24 streams. All 16 requests above
500 ms came from the first eight requests of the first pass on the
two 13-size launches. The table reports p95 over 72 requests and
over the 64 remaining after those first eight. It retains the
first burst in the primary figure.

| Prefill graphs | Stream order | First group TTFT range, ms | All p95, ms | Later p95, ms | Four-token graph hits |
|---|---|---:|---:|---:|---:|
| 38 | After fixed | 416–447 | 428 | 428 | 4/4 |
| 38 | Before fixed | 417–446 | 426 | 426 | 4/4 |
| 13 | After fixed | 522–528 | 524 | 432 | 0/4 |
| 13 | Before fixed | 613–620 | 615 | 427 | 0/4 |
| 16 | After fixed | 428–452 | 430 | 427 | 4/4 |
| 16 | Before fixed | 421–450 | 428 | 427 | 4/4 |
| 17 | After fixed | 433–450 | 434 | 431 | 4/4 |
| 17 | Before fixed | 431–453 | 433 | 432 | 4/4 |

The first eight prompts totaled 835 tokens. Both graph configurations
logged a prefill of 831 tokens followed by a four-token remainder.
The hit counts cover the whole launch, including the fixed tests.
SGLang 1.0.0's prefill graph runner rejects a bucket if it pads to
more than twice the input length. The smallest bucket was four
in the automatic list and 32 in the 13-size list. Adding 4, 8 and
16 restored replay for the short fragment on all eight observations
and brought the two p95 times below 450 ms. Some later
four-token misses had no comparable latency spike. That limits what
the counts alone can explain.
[Graph hits, timings and input hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/capacity-confirmation.json)

### Prefill graphs for short final chunks

A single long request gave a more direct way to test small prefills.
We repeated a held-out prompt to reach one or three full 1,024-token
chunks plus a final fragment of 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16
or 17 tokens. After truncating to the chosen length, we requested 32
output tokens. For every request we read the log lines written between
the idle checks on either side. They confirmed the exact final fragment
and whether SGLang replayed its graph. All other serving settings
matched the eight-slot, 64-token-page configuration above.

The order was 13, 14, 16, 16, 14, 13, then two separate launches
with 17 graphs. Each list
extends the 13 sizes from 32 through 1,024. Times in the middle
columns are median TTFT in milliseconds at the indicated **total
input length**. Capture time measures the target's prefill graphs
only.

| Extra sizes | Graph hits on fragments | 1,025 | 1,028 | 1,033 | 3,073 | 3,076 | 3,081 | Capture s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 8/48 | 564 | 565 | 565 | 1,176 | 1,178 | 1,179 | 7.55–7.61 |
| 4 | 20/48 | 564 | 402 | 569 | 1,166 | 1,085 | 1,175 | 8.23–8.33 |
| 4, 8, 16 | 44/48 | 565 | 401 | 403 | 1,178 | 1,087 | 1,090 | 8.87–8.97 |
| 2, 4, 8, 16 | 48/48 | 417 | 401 | 401 | 1,082 | 1,088 | 1,088 | 9.08–9.59 |

The two-token graph covered the remaining one-token fragments.
For 1,025 input tokens, TTFT was 414 and 420 ms with 17 graphs,
down from 568 and 562 ms with 16. Mean prefill capture time rose
by 0.42 s over 16 graphs and 1.76 s over 13. Memory use reported
during capture ranged from 0.83 to 1.08 GB for 17 graphs. All
168 fragment outputs after the first start matched the corresponding
13-graph reference. We saw no retractions.

Each start also ran three 24-prompt streaming passes at eight clients
on each of two slices, 20–27 and 52–59 per family. The runner warmed
up in the same process and started with a fresh queue. On the first
slice the server admitted one prompt followed by seven, a 119-token
prefill followed by 716 tokens. This misses the 831 + 4 split seen
after the context tests. All starts stayed below 450 ms p95 on both
slices. The short 17-graph streams measured 236.06 and 248.45 tok/s
on the two slices compared with 235.87 and 248.22 with 13 graphs.
All 1,152 streamed replies matched C1. The graph-hit measurements
and the runs after the context tests show where the shorter graphs
helped.
[Fragment lengths, prefill observations and client timings](../../docs/reports/data/2026-12-17-thor-nvfp4/small-prefill.json)

We then returned to the [ten context tests](#four-token-prefill-after-a-full-batch)
and the short requests following them. Four more 17-graph starts
ran at four, eight, eight and four slots. All ten single-token prefills
and eight four-token prefills in those logs replayed a graph. All 480
concurrent replies matched serial generation, the 16 exact-limit bursts
filled the server and no requests were retracted.

| Slots | Graph sizes | Context tests s | Short stream / fixed tok/s | Capture s |
|---:|---:|---:|---:|---:|
| 4 | 38 | 139.48 | 165.73 / 149.33 | 18.24–18.50 |
| 4 | 16 | 139.17 | 166.08 / 149.69 | 8.73–8.82 |
| 4 | 17 | 139.27 | 165.78 / 149.48 | 9.06–9.40 |
| 8 | 38 | 248.20 | 235.64 / 221.53 | 17.61–18.44 |
| 8 | 16 | 248.10 | 235.29 / 221.28 | 8.88–9.18 |
| 8 | 17 | 248.29 | 235.27 / 221.41 | 9.12–9.22 |

The chunked deterministic command uses 17 sizes. Both short rates
at both slot counts stayed within 0.2% of the automatic 38-size
list. The 17-size list covered single-token fragments, captured
in about half the time of the automatic list and met the first-group
maximum of 500 ms and p95 of 450 ms on the eight-slot slice above.
This is a measured result for that prompt set. On other workloads
TTFT also depends on the input lengths and admission order.
[Controlled restarts and graph observations](../../docs/reports/data/2026-12-17-thor-nvfp4/capacity-confirmation.json)

The separate [long, staggered and EOS workload](#repeating-deterministic-prefill-with-64-token-pages)
ran once per slot count on each of the 16- and 17-graph lists. All
1,168 replies per list matched the relevant serial controls, with
zero retractions. The two additional 17-graph starts took 9.66
and 9.80 seconds to capture. The largest observed increase over
a 13-graph start at the same slot count was 2.22 seconds. This exceeded
the two-second startup preference from one design review. We accepted
that cost to cover one-token fragments on a long-lived server.

| Slots | Graph sizes | Long stream tok/s | Long p95 TTFT s | Staggered p95 TTFT s | Short stream / fixed tok/s |
|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 64.95 | 4.27 | 8.09 | 160.43 / 138.97 |
| 4 | 17 | 65.44 | 4.25 | 8.02 | 160.69 / 139.39 |
| 8 | 16 | 73.52 | 9.33 | 5.01 | 238.61 / 222.97 |
| 8 | 17 | 73.65 | 9.32 | 4.93 | 238.77 / 223.29 |

[Long prompt, graph and state checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json)

### Deterministic commands on the 72-prompt holdout

We compared the unchunked command with the chunked command using
the 13 prefill sizes on both. Each kept 32 verification nodes at
every batch size and disabled prefix caching. We ran eight and four
slots unchunked, four and eight chunked, then reversed the order.
The table pools the short HTTP passes over 72 prompts per start.
The last column is the mean total time for the 20 concurrent runs
in the ten context tests per start. The serial comparisons are
outside that time.

| Slots | Prefill | KV per slot | Stream tok/s at 1 / half / full | Fixed tok/s at 1 / half / full | Full stream p95 TTFT ms | Context tests s |
|---:|---|---:|---|---|---:|---:|
| 4 | Unchunked | 4,160 | 65.27 / 109.32 / 177.91 | 65.24 / 98.78 / 151.72 | 362–369 | 141.47 |
| 4 | 1,024 | 4,608 | 64.86 / 108.76 / 177.89 | 64.84 / 98.24 / 151.46 | 361–364 | 123.73 |
| 8 | Unchunked | 4,160 | 64.88 / 177.60 / 264.89 | 64.89 / 151.43 / 238.31 | 442–448 | 265.06 |
| 8 | 1,024 | 4,608 | 65.14 / 177.97 / 264.33 | 65.16 / 151.82 / 235.76 | 441–458 | 229.22 |

Chunking, 64-token pages and the larger pool together cut the time for
the context tests by **12.5% at four slots** and **13.5% at eight**.
At eight slots short fixed groups lost 1.1% and short streams lost
0.2%. All 3,456 short outputs matched the serial control. Across the
eight starts the 960 concurrent context outputs matched their serial
references, the chunked serial references matched the unchunked ones,
and all 32 bursts at the limit filled the server. No requests were
retracted. Each command also passed its full-window prompts, confirmed
128 live aborts over two starts and matched all replies on the
[slot-reuse checks](#tendem-disconnections-and-live-slot-reuse).
[Per-start timing and consistency checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-release.json)

### Repeating the holdout with the 17 prefill sizes

We ran the packaged `deterministic` command at eight, four, four
and eight slots. We kept the prompts, 1,024-token chunks and KV
pool from the preceding test. The last column excludes startup.

| Slots | Prefill capture s | Stream tok/s at 1 / half / full | Fixed tok/s at 1 / half / full | Full stream p95 TTFT ms | Context tests s |
|---:|---:|---|---|---:|---:|
| 4 | 9.58–9.97 | 65.21 / 109.22 / 178.14 | 65.20 / 98.72 / 151.88 | 362–368 | 123.92 |
| 8 | 9.34–9.92 | 64.72 / 177.58 / 264.44 | 64.74 / 151.35 / 237.09 | 439–440 | 229.28 |

All 1,728 short replies and 480 concurrent context replies matched
their serial controls. The context controls also matched the unchunked
controls. All 16 bursts at the context limit filled every slot,
with zero retractions. The servers confirmed 256 live aborts.
Closing 192 streams in separate waves left no occupied slots.
All 144 complete replies during live replacement matched C1.

The extra four graph sizes cover short final chunks. The two context
times stayed within 0.2% of the 13-size runs. At eight slots, the
slowest capture added 2.23 seconds over 7.69 seconds for 13 sizes.
Allow for that extra startup time when using short-lived workers.
[Per-start results under `tpfRelease`](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-release.json)

### Tendem throughput with the enlarged KV pool

We ran the launcher's `doctor` and `serve` commands using the
installed plugin in order eight, four, four, eight slots. Each
slot count ran the same 72 release prompts as the
[matched comparison](#matched-tendem-launch-arguments). The order
of both the client counts and the two protocols reversed halfway
through. The throughput configuration used 4,160 KV positions per
slot. The C1 column below compares replies with this launcher's
own first serial stream. The matched control compares with the
reference wheel on the **same protocol and concurrency**, using
the original 4,096-position pool.

| Slots | Protocol | Clients | HTTP tok/s | Same as C1 | Same as matched control |
|---:|---|---|---:|---:|---:|
| 4 | Stream | 1 / 2 / 4 | 65.25 / 110.78 / 177.24 | 290/432 | 432/432 |
| 4 | Fixed | 1 / 2 / 4 | 65.23 / 101.26 / 149.87 | 198/432 | 432/432 |
| 8 | Stream | 1 / 4 / 8 | 65.27 / 177.29 / 274.18 | 168/432 | 432/432 |
| 8 | Fixed | 1 / 4 / 8 | 65.24 / 149.90 / 236.41 | 168/432 | 432/432 |

At full concurrency p95 TTFT ranged from 367 to 368 ms with four
slots and 387 to 388 ms with eight. The larger pool preserved all
1,728 replies relative to the matched control. Many replies still
depend on concurrency.

We also ran the ten context tests with a fresh selection of base
prompts from indices 32–39 in each family. All 16 exact-limit
groups reached full occupancy and no requests were retracted. The
concurrent replies matched C1 on 72/160 comparisons at four slots
and 172/320 at eight. The four starts completed 960 stress requests
and confirmed 256 live aborts. Both second starts also ran the
[disconnect and slot-reuse protocols](#tendem-disconnections-and-live-slot-reuse).
[Launcher receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-release.json)

### Checking the final Tendem KV budgets with the capacity client

We tested [the public capacity client](#testing-live-kv-capacity)
at family offset 32, using a new process for each start. The
ten scenarios include fixed groups, staggered streams and normal
EOS. We ran all four configurations first with only 4,096 KV
positions per slot, then with the launcher's extra space. We
repeated those starts in reverse order. Context length stayed at
4,096. The target and draft allocation logs agreed with the
configured budget on every start.

The arrows go from 4,096 positions to the listed budget. Times are
the mean seconds per start for the 20 concurrent groups, excluding
the serial control for each case. Full counts the eight bursts in
which prompt plus forced generation exactly filled the context.
The last column compares concurrent replies to the same launch's
serial references across all ten scenarios.

| Slots and launch | KV per slot | Full | Retracted requests | Context tests s | Matches to C1 |
|---|---:|---:|---:|---:|---:|
| 4, deterministic | 4,608 | 0 → 8 | 8 → 0 | 133.18 → 123.46 | 160 → 160 of 160 |
| 8, deterministic | 4,608 | 0 → 8 | 4 → 0 | 234.68 → 230.53 | 320 → 320 of 320 |
| 4, throughput | 4,160 | 0 → 8 | 8 → 0 | 130.28 → 122.26 | 76 → 72 of 160 |
| 8, throughput | 4,160 | 0 → 8 | 8 → 0 | 227.59 → 221.06 | 173 → 172 of 320 |

With no headroom, all 32 bursts peaked one slot short and the
client returned a failing exit code on all eight control starts.
With the extra space all 32 bursts filled the server and all eight
starts passed. The client enforces equality with C1 only when
requested, here for both deterministic configurations. It checked
serial isolation and recovery on every run.

The first start of each configuration with extra space reproduced
all ten serial and 20 concurrent output digests from its corresponding
earlier holdout start. Together these four servers confirmed another
256 live aborts in the follow-up stress runs.
[Allocation and occupancy comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/residency.json)
· [Checks against the earlier client](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-capacity-client.json)

### Matching the target-only server

With all AX plugins disabled, we ran the target alone under
SGLang 1.0.0. The closest tree comparison uses deterministic inference,
no chunking, eight slots and 32 nodes for all batches. Both servers
used Triton attention, FlashInfer CUTLASS for NVFP4, FP32 GDN state,
the resolved FP8 E4M3 KV cache, and immediate admission. The target
alone uses the same 4,096-token context and 32,768-token pool.
The table uses the 24-prompt screen, 128 new tokens and a separate
warmup for each concurrency.

| Mode | Route | C1 / C4 / C8 tok/s | C4 and C8 vs same C1 | All three vs target C1 |
|---|---|---|---:|---:|
| Stream | Target only | 13.52 / 50.56 / 94.28 | 48/48 | 72/72 |
| Stream | Tendem tree | 57.36 / 153.50 / 228.17 | 48/48 | 3/72 |
| Fixed | Target only | 13.56 / 51.16 / 95.13 | 48/48 | 72/72 |
| Fixed | Tendem tree | 57.88 / 138.02 / 223.03 | 48/48 | 3/72 |

Only one of the 24 tree replies matched the target at each concurrency.
On the streamed C1 pass, the first generated token matched on all
24 prompts, the first eight matched on 17, and the first 64 matched
on two. The median common prefix was 19.5 tokens. A separate test
with 512-token chunks and one request per prefill reproduced all
72 streamed replies from this unchunked tree run. Changing the
prefill policy alone cannot account for the target-only differences.

On the larger 72-prompt set, the target alone reproduced all 288
comparisons at C4 and C8 against the corresponding C1 stream or
fixed reference. It achieved 13.54 / 50.36 / 94.05 tok/s on the stream
test and 13.49 / 50.93 / 94.97 on the fixed test. The earlier
32-node, 512-token chunk tree matched only 2/72 target C1 outputs
at each concurrency. Its C1 common prefix had median length 29,
with all first tokens equal. These are comparisons between different
decoding routes. The tree does not qualify as an exact replacement
for target-only decoding on this runtime.
[Target-only comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/ar-parity.json)
· [Prefix lengths and controls](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-controls.json)


### Separating the verifier and the recurrent state update

We held the same screen, eight slots, unchunked prefill, Triton
attention, FP32 recurrent state and deterministic inference fixed.
Each row is one fresh launch. The two native DFlash2 tests used a
diagnostic build that exposes the Tendem mixed-precision loader to
SGLang's linear DFLASH verifier. At the time of this experiment
only tree launches loaded those weights through AX. The
[standalone replay chain](#tendem-with-a-fixed-chain) now uses the
same loader. The two alternate tree controls also change the
verification algorithm. Their differences cannot be attributed to one kernel.

| Verifier | Stream C1 / C4 / C8 tok/s | C4 + C8 vs own C1 | C4 vs C8 | C1 vs target-only C1 |
|---|---:|---:|---:|---:|
| Linear DFLASH, width 8 | 39.14 / 108.05 / 155.44 | 48/48 | 24/24 | 2/24 |
| Linear DFLASH, width 16 | 40.68 / 100.66 / 137.67 | 48/48 | 24/24 | 2/24 |
| Recurrent verification, unfused tree | 46.32 / 108.36 / 154.35 | 4/48 | 24/24 | 1/24 |
| Native tree verification, replay off | 56.74 / 98.33 / 120.89 | 4/48 | 23/24 | 1/24 |
| Fused tree with replay | 57.63 / 152.26 / 225.33 | 48/48 | 24/24 | 1/24 |

Both linear widths produced the same 24 C1 sequences. Their median
shared prefix with target-only C1 was 33 tokens, versus 19.5 for
the fused tree. Every C1 route in the table agreed on the first token
for every prompt. Disabling the tree therefore leaves substantial
target-only differences on this stack. Disabling replay in the
alternate tree implementations also exposed differences *within*
a launch. We retained the fused tree with replay enabled for the
deterministic profile.
[Settings, launch flags and comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-controls.json)

### Isolating the target's GDN decode kernel

We also launched the target alone through the same AX wheel four
times. The commands were identical. Only `AX_GDN_UNPACKED_DECODE`
changed, in on, off, off, on order. The first start preceded the
other verifier experiments. Each launch used C1, C4 and C8 in that
order on the 24-prompt screen. The first reply token agreed on all
24 prompts between the two modes, shrinking to 18 common eight-token
prefixes and five common 64-token prefixes.

| Target-only GDN | C1 / C4 / C8 tok/s | Same mode vs first C1 | vs stock target C1 |
|---|---:|---:|---:|
| Packed | 13.54 / 50.52 / 94.41 | 144/144 | 144/144 |
| Unpacked | 13.46 / 50.31 / 93.96 | 144/144 | 6/144 |

The same-mode figures include each mode's 24 reference replies.
With the plugin loaded and the unpacked override off, all 144 outputs
matched the stock target. The unpacked path matched just one of
24 per pass. There was no throughput benefit to changing the
target-only kernel. The results also show why an internally
repeatable GDN path cannot establish parity with a different one.
[Paired GDN checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-controls.json)

### Other Tendem controls
On the 24-prompt screen, the installed four-slot control with the
server's built-in warmup measured 62.28 / 176.53 tok/s at C1 / C4.
These probes changed one setting each.

- `--min-free-slots-delay 1` measured 62.56 / 176.58 tok/s and retained
  all 48 output sequences. C4 p95 TTFT went from 356 to 362 ms.
- `AX_NORM_FP4=1` measured 61.99 / 166.83 tok/s. C4 acceptance
  fell from 6.37 to 5.98 output tokens per verification. Three of
  the 48 replies matched the control. The benchmark leaves it off.
- `--linear-attn-prefill-backend flashinfer` failed during startup.
  The installed SGLang stack reported that the GDN prefill DSL kernel
  was unavailable. The launch recipe keeps the Triton GDN path.
- With a fresh FlashInfer tuning cache the C1 / C4 screen measured
  61.93 / 175.54 tok/s. All 96 replies agreed with the earlier
  untuned screen at 62.06 / 175.10. The two starts used different
  builds of the plugin. The small difference does not justify
  enabling tuning in the server recipe.
  [Tendem controls](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

### Tendem FlashInfer tuning at eight slots

A single wheel ran the throughput policy with Triton attention on
24 prompts, positions 32–39 from each family. We used the same
six-start order as the [Qwen4 cache test](#qwen4-flashinfer-tuning-at-eight-slots).
The enabled starts logged two cache paths with 18 and 26 records.
The first and second reuse starts retained both file digests of
the first fresh start. Both files differed on the second fresh
start. Disabled runs logged no tuning, including the final run
with files still present.

| Tuning | C1 stream | C4 stream | C8 stream | C8 fixed | C8 stream p95 TTFT ms |
|---|---:|---:|---:|---:|---:|
| Disabled | 68.30 | 180.12 | 253.47 | 236.56 | 395–396 |
| Fresh | 67.19 | 179.95 | 250.21 | 235.17 | 397–503 |
| Reuse | 67.42 | 180.08 | 252.59 | 235.44 | 397–398 |

Rates are output tok/s. All C8 starts repeated the first disabled
output IDs for the corresponding submission pattern. Streamed C8
averaged 6.059 output tokens per verification in each pair. The
two starts of each pair matched on 17/24 streamed C4 outputs and
24/24 fixed C4 outputs. At C8 tuning reduced streaming throughput
by 1.29% with an empty cache and 0.35% with a populated one. The
Tendem launcher keeps autotuning disabled.
[Cache and run data](../../docs/reports/data/2026-12-17-thor-nvfp4/autotune.json)

### Tree temperature

We recorded 36 fixed-group requests at C1 and C4, using examples
20–31 of each family. Of 1,608 rounds, 162 lacked enough continuation
to score a full 15-position path. Replay with the original tree
temperature of 1.55 matched the accepted lengths of all 1,446 usable
rounds. **This simulation scores proposals at the original anchors.**
It cannot predict a new server's wall time or changed future tokens.

- A 150-trial seed-42 search with `tune_tree_optuna.py` scored
  +2.03% on the fitting half and −0.05% on the other half. We dropped
  that combination of temperature, branch penalty and depth limit.
- A separate 75-trial search varied only the temperature from 0.6 to
  2.1 in steps of 0.025. It selected 1.225 using even-numbered prompts
  in each family. The geometric mean projected token-count gain per
  prompt was 0.63% on those prompts and 1.46% on the odd prompts.
  Pooling all original rounds gave 1.12%.
  [Simulation inputs and counts](../../docs/reports/data/2026-12-17-thor-nvfp4/temperature.json)

The first live check used a separate 24 prompts, positions 12–19.
At 1.55 and 1.225 respectively, C1 streaming measured 58.83 and
60.79 tok/s. C4 measured 151.00 and 160.76 tok/s, with p95 TTFT
rising from 329 to 367 ms. Only 1/24 C1 and 5/24 C4 responses matched
between temperatures.

On the larger 72-prompt test, four starts used 1.55, 1.225, 1.225
and 1.55 in that order, with 32 nodes throughout. The reported change
uses pooled HTTP time. Both restarts at a given temperature produced
the same tokens for every request at the same concurrency.

| Clients | 1.55 tok/s | 1.225 tok/s | Change | Matches across settings | 1.55 / 1.225 p95 TTFT (ms) |
|---:|---:|---:|---:|---:|---|
| 1 | 65.30 | 66.47 | +1.79% | 18/144 | 194–201 / 191–199 |
| 2 | 111.19 | 112.50 | +1.18% | 18/144 | 291–292 / 288–291 |
| 4 | 178.04 | 181.04 | +1.68% | 14/144 | 361–368 / 369–371 |

Only 50 of 432 responses matched across temperatures. The small
throughput gain came with higher four-client p95 TTFT. We retained
1.55 as the default. `AX_TREE_TEMP=1.225` is an explicit experiment
for applications that can re-evaluate outputs.

### Temperature at six and eight clients

A separate four-start test repeated the same temperature order with
the eight-slot launcher, which drops from 32 to 16 nodes at B5.
Each of the 72 inputs ran once per concurrency and submission method
on every cold start. The first 1.55 pass at that concurrency is the
reference for the cross-setting column. Restart matches compare the
two launches of each temperature directly.

| Mode | Clients | 1.55 → 1.225 tok/s | Change | 1.225 vs 1.55 IDs | Restart matches at 1.55 / 1.225, out of 72 |
|---|---:|---:|---:|---:|---:|
| Stream | 6 | 234.06 → 236.75 | +1.15% | 18/144 | 72 / 72 |
| Stream | 8 | 272.75 → 280.43 | +2.82% | 13/144 | 61 / 52 |
| Fixed | 6 | 190.07 → 206.21 | +8.49% | 16/144 | 72 / 72 |
| Fixed | 8 | 236.81 → 237.84 | +0.43% | 16/144 | 72 / 72 |

At C8, changing temperature increased tokens per verify from 5.805
to 5.992 for streams. The p95 TTFT ranges were 390–392 and
392–393 ms. The two 1.225 runs repeated fewer full responses than
the two 1.55 runs at C8. Both settings repeated every fixed group.
The temperature controls tree construction. The user sampling
temperature remained zero throughout. Use
`AX_TREE_TEMP=1.225 bash benchmarks/sglang/run_tendem_thor.sh serve 8`
to try the faster setting explicitly.
[Eight-slot passes](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

### Why the tree keeps the full vocabulary

We also tested a throwaway build with a shorter, static NVFP4 draft
projection in the **tree** sampler. Each projection included the last
384 IDs. Unlike Qwen4's selector, the tree also consumes the log
partition of the entire vocabulary. All four runs held 32 nodes and
the same search and attention backends. Each used one pass per client
count. The totals below count verification steps across the 24 requests.

| Rows including tail | C1 tok/s | C4 tok/s | C1 / C4 verifies | C1 / C4 matches to full |
|---:|---:|---:|---|---|
| 248,320 | 62.22 | 175.82 | 491 / 482 | 24 / 24 |
| 148,736 | 62.27 | 165.56 | 494 / 504 | 15 / 12 |
| 65,920 | 59.96 | 163.86 | 526 / 528 | 5 / 2 |
| 33,152 | 50.38 | 142.46 | 632 / 603 | 5 / 2 |

The shorter projections increased the number of verifications and
changed replies. This diagnostic skipped the production history guard.
Its first launch attempts lacked the input partition size on the
temporary packed head, which SGLang rejected during capture. All rates
above come from fresh starts after restoring that field. We excluded
the experiment from the plugin. `AX_DFLASH_DRAFT_VOCAB` rejects the
tree algorithm.

### Regression control for native DFlash2

The graph selection code also runs with the older GDN replay route.
We tested it separately on df-thor-02 with a five-layer **BF16** draft
model, the same NVFP4 target, FlashInfer attention, block size eight
and the native DFLASH algorithm. The first screen used 48 output tokens
at C1 and C4. All 48 outputs matched across full and subset heads and
the live graph switch checks passed.

An installed wheel then ran the full, subset, subset and full servers
in sequence. Each timed pass used 12 prompts, independent refill and
128 output tokens. The two subset passes matched both full passes for
all 72 comparisons at the same concurrency. In every launch the four
excluded prompts stayed on the full graph for 31 rounds and produced
identical output hashes. The sampled and mixed-batch checks passed.

| Clients | Full tok/s | Subset tok/s | Subset graph share on enabled servers | Verifications per pass, full / subset |
|---|---:|---:|---:|---:|
| 1 | 37.32 | 37.54 | 79.3% | 400 / 402 |
| 2 | 65.29 | 65.90 | 62.9% | 396 / 396 |
| 4 | 112.89 | 113.66 | 47.9% | 399 / 399 |

The observed differences are below 1%. The shared target head here
uses the packed NVFP4 path. These results cover compatibility with
the existing replay option. The Tendem tree keeps the full projection.
[Per-launch checks](../../docs/reports/data/2026-12-17-thor-nvfp4/ab-draft-vocab.json)

### Live buffers and tree search

The single-request graph now reads the sampler's first row directly
and reuses its read-only retrieval index. It retains a private anchor.
Both builders check ownership, address, shape, strides, dtype and device
before replay. Rebinding the sampler or its backing storage requires
rebuilding both graphs. Warmup reads the live lattice without changing
it or consuming random numbers.

The opt-in `AX_BTREE_FUSED_BUILD=1` combines beam expansion and masking,
then reconstructs the tree from selected edges in one kernel. Both top-k
selections retain PyTorch tie ordering. The captured builder compares
all result tensors with PyTorch during warmup and falls back on a
difference. The check adds no device readback to replay. The regular
single-request path uses the existing compiled builder.

| CUDA graph search, four requests | Reference, µs | Fused, µs |
|---|---:|---:|
| 16 nodes | 565.25 | 247.99 |
| 32 nodes | 666.14 | 372.47 |

An early search prototype disagreed on a synthetic 32-node input
and was discarded. The replacement passed the device comparison
at both tree sizes. It replayed 786 traced rows and 40 changing
synthetic inputs per shape, including masks and ties. Timings use
synthetic inputs only, 12 samples of 25 replays per path. A second
trace contributed 822 single-client rows. At B1 with 32 nodes the
uncompiled reference took 564 µs and the Triton search took 348 µs.
That comparison excludes the default compiled B1 builder.

In a separate
service profile, the C4 search graph fell from 261 to 68 kernels and
summed kernel time from 747 to 454 µs. A full cycle between consecutive
verification starts still took about 116 ms. CUTLASS GEMMs consumed
about 77 ms of the original C4 target graph. Kernel sums can count
overlapping work more than once.
[Profiler summaries](../../docs/reports/data/2026-12-17-thor-nvfp4/profiles.json)

### Four cold server starts

The launch order was reference, candidate, candidate, reference.
Each build ran both orders of C1, C2 and C4 over 72 previously unused
prompts. The candidate used live inputs and the batched kernel before
the final unsigned mask and first-use self-check changes. The profiled
candidate above includes both changes.

| Mode | Clients | Reference tok/s | Candidate tok/s | Change | Candidate matches |
|---|---:|---:|---:|---:|---:|
| Streaming | 1 | 65.38 | 64.85 | −0.81% | 144/144 |
| Streaming | 2 | 110.99 | 110.74 | −0.22% | 144/144 |
| Streaming | 4 | 177.34 | 177.19 | −0.08% | 144/144 |
| Fixed | 1 | 65.36 | 64.82 | −0.81% | 144/144 |
| Fixed | 2 | 101.50 | 100.96 | −0.53% | 144/144 |
| Fixed | 4 | 150.07 | 149.46 | −0.41% | 144/144 |

All 864 candidate responses matched the first reference at the same
client count and mode. C4 streaming p95 TTFT was 364–370 ms on the
reference and 361–363 ms on the candidate. All six throughput estimates
were slightly lower. There is no demonstrated end-to-end speedup from
the search kernel, so it stays off by default.
[Tendem pass receipts](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

### GDN triangular inverse

The C4 profile on Thor-02 attributed 1.64 ms of a roughly 116 ms
verification cycle to triangular inversion. The reference extracts
one diagonal-block row at a time with a masked reduction. The trial
loads that row directly, adds zero before negation to reproduce the
sign of zero and retains the rest of the recurrence, four warps, one
stage and the same 32-node block merge. A barrier separates the last
read from the first in-place store. Only SM110, 16 or 32 nodes and
the measured GDN head layout at B1–8 can use the trial.

On the first isolated screen at six shapes, four warps reproduced
all 9,043,968 input-dependent FP32 words of the reference. One and
two warps changed results and were dropped. At C4 with 32 nodes,
direct row loads reduced the median from 37.57 to 26.89 µs. At C8
with 16 nodes the median fell from 31.24 to 18.36 µs. These two
timings include the same input copy on both paths.

The integrated test uses eight layers and all 16 batch and node
combinations. It changes inputs between replays, including sparse
and all-negative-zero matrices, subnormals in both diagonal blocks,
random, chain and star trees, negative state slots and large decays.
For each host and compiler, it compares 17,694,720 FP32 words in
the standalone inverse and 159,252,480 inverse words from the full
GDN pipeline. Each of the 1,152 layer comparisons also checks output,
keys, values and gains byte for byte. Holding the finish projection
fixed avoids counting prior launch tuning as a new speedup.

| Host | ptxas | C1, 32 nodes µs | C4, 32 nodes µs | C8, 16 nodes µs | Median time change across 16 shapes |
|---|---|---:|---:|---:|---:|
| Thor-01 | 13.0 | 56.87 → 53.00 | 165.65 → 154.18 | 197.99 → 185.41 | −6.31% |
| Thor-01 | 13.3 | 60.64 → 56.96 | 189.44 → 178.67 | 198.73 → 185.79 | −6.02% |
| Thor-02 | 13.0 | 56.08 → 53.56 | 166.32 → 154.96 | 198.51 → 183.61 | −7.13% |
| Thor-02 | 13.3 | 55.38 → 52.76 | 167.19 → 155.48 | 198.89 → 186.36 | −6.76% |

All 64 shape and compiler comparisons matched. Each time is the
median of 15 interleaved samples of eight replays, in µs per GDN
layer including preparation, inversion and finish. Seeds were 142
on Thor-01 and 42 on Thor-02. We checked the generated machine code
on both hosts. The 16- and 32-node versions used 30 and 56 registers
respectively, with no local-memory spills. Both contained additions
with the zero register and synchronization between the last global
load and the first global store.
[Compiler, kernel and bitwise checks](../../docs/reports/data/2026-12-17-thor-nvfp4/inverse.json)

### Inference and accepted GDN state

On Thor-02 the executable section of each inverse kernel on the
instrumented model server matched the CUDA 13.0 device benchmark
by SHA-256. In a disposable copy of the installed wheel, we ran both
inverse paths on the same inputs at each of the 48 real GDN layers.
The reference used separate key, value and gain buffers. The graph
compared those outputs, the inverse and the layer output by integer
bit patterns. At the state commit we computed the reference snapshot
into a separate clone of the original pool. After the in-place update,
we compared the **entire** persistent FP32 pool, including unused
slots. The checks synchronize after every commit and do not contribute
to any throughput numbers.

One batch of each size 1 through 8 ran twice, 72 requests in all,
with 96 output tokens per request. All eight group hashes repeated.
The 350 observed commit calls covered 1,040 working rows, including
all node counts in the automatic policy. Every intermediate and
each full state comparison matched. The 118,908,518,400 state words
include repeated reads of unchanged entries. Commit calls count
internal work, distinct from the per-response verification counters.
Radix caching was disabled, so this run did not exercise radix
checkpoint writes.
[Per-group counts and hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/tree-state.json)

A separate worker-isolation test had assumed that a two-request
batch always took the chain. Enabling `AX_BTREE=4` correctly chose
a batched tree. The test now checks that route and requests one more
than the configured capacity to exercise the chain. All nine runtime
checks passed with replay enabled, including the physical slot
capacity test. The original configuration passed eight with the
replay-only test skipped.

### GDN inverse in the eight-slot HTTP server

We installed the same wheel for all four launches on Thor-02 and
varied only `AX_GDN_TREE_INVERSE`, in order 0, 1, 1, 0. Each start
included both submission methods and all 72 prompts. The first two
starts ran C1, C4, C8 and the last two reversed that order. All
1,296 requests on the subsequent three starts matched the corresponding
432 reference sequences and their per-request verification counts.

| Mode | Clients | Original → direct rows tok/s | Change | Tokens per verify |
|---|---:|---:|---:|---:|
| Stream | 1 | 65.258 → 65.193 | −0.10% | 6.564 |
| Stream | 4 | 177.636 → 177.868 | +0.13% | 6.545 |
| Stream | 8 | 274.256 → 275.066 | +0.30% | 5.822 |
| Fixed | 1 | 65.245 → 65.203 | −0.06% | 6.564 |
| Fixed | 4 | 150.273 → 150.460 | +0.12% | 6.532 |
| Fixed | 8 | 237.070 → 237.620 | +0.23% | 5.874 |

C8 stream p95 TTFT was 391–395 ms with the original inverse and
390–396 ms with direct rows. The layer-level improvement translates
into a much smaller difference at the HTTP boundary. With two starts
per setting we cannot isolate such small changes from run-to-run
variation. The direct-row implementation remains opt-in.
[Pass timings and token hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

Separate CUDA profiles on the four-slot server recorded four
32-node target graph replays per setting. The sum of inverse kernel
durations per replay went from 579.49 to 420.48 µs at C1 and
1,637.82 to 1,128.72 µs at C4. On the original graph the inverse
accounted for 0.74% and 1.66% of all recorded target kernel time
respectively. FlashInfer CUTLASS kernels alone took 41.14 and
44.62 ms. These sums can include overlapping kernels and exclude
work outside the graph. They help explain the much smaller
end-to-end change.
[Profile breakdown](../../docs/reports/data/2026-12-17-thor-nvfp4/profiles.json)

### Tendem kernel times with eight slots

Two additional eight-slot launches traced the default throughput
policy (32 nodes through four requests, then 16) and deterministic
inference with 32 nodes throughout. Both used Triton attention and
the same paired models. The first used 512-token chunks. The second
had chunking off. Each trace used one fixed group of 256-token
replies. Times are in ms. Target, draft and search are mean sums of
kernel durations in each graph. State is the accepted-state snapshot
kernel between target starts. The final column is elapsed time
between target starts. The columns overlap.

| Mode | Clients | Target | Draft | Search | State | Between starts |
|---|---:|---:|---:|---:|---:|---:|
| Throughput | 1 | 77.81 | 9.24 | 0.35 | 1.33 | 89.00 |
| Throughput | 4 | 97.99 | 10.88 | 0.74 | 5.15 | 115.46 |
| Throughput | 8 | 101.15 | 13.02 | 0.64 | 10.23 | 130.96 |
| Deterministic | 1 | 91.00 | 9.70 | 0.43 | 1.31 | 89.96 |
| Deterministic | 4 | 109.45 | 11.28 | 0.81 | 5.14 | 116.01 |
| Deterministic | 8 | 128.19 | 13.40 | 0.84 | 10.25 | 151.67 |

Each trace had four full replays and three intervals except the C8
throughput trace, with three replays and two intervals. At C8 the
first interval contained 10.24 and 11.39 ms respectively without
recorded device work. Subsequent intervals had at most 0.12 ms
without activity. The means include that first interval. These short
traces identify expensive operations. Use the HTTP passes for rates.

At C8 FlashInfer CUTLASS kernels alone accounted for 44.70 and
48.70 ms of the respective target sums. A full FP32 state read and
write for eight requests spans 2.25 GiB across 48 layers, 48 heads
and 128 × 128 words per head. This is the logical tensor volume.
The profiler did not measure memory bus traffic. Both servers used
the existing 16 × 128 snapshot tile. The earlier
[65-variant sweep](../../docs/reports/data/2026-12-14-thor-tree-verify/snapshot.json)
found little to gain by halving the reduction length on that tile
at eight requests. We retained the 32-position reduction.
[Replay counts and timing](../../docs/reports/data/2026-12-17-thor-nvfp4/profiles.json)

## Deterministic BF16 matrix multiplications

A batch of four draft positions on Qwen4 can leave much of this
20-SM GPU idle. In the C1, width-four target trace, 121 of 375
calls to the persistent matmul kernel launched only two blocks.
They used 7.3 ms of the 28.5 ms of summed matmul time per target
replay. On the Tendem deterministic tree at C8, 48 such calls
took 7.7 ms. These are GPU kernel durations. Overlap and work on
other streams prevent a direct conversion into request latency.
[Trace summaries](../../docs/reports/data/2026-12-17-thor-nvfp4/profiles.json)

We recorded the actual matrix shapes on separate servers, then
varied the output tile and warp count of the installed Triton
kernel on each host. The baseline used 128 rows, 128 columns
and eight warps. The K tile stayed at 64, with three stages,
a group size of eight and serial accumulation. We checked output
bits before timing. We captured each candidate with several sets
of inputs and weights, targeting 64 MiB of weights in total
(between three and 128 copies). We timed 13 replays with CUDA
events, shuffling the candidates and then reversing that order.
The confirmation used a new seed (44 after 42) and reversed
the shape order. The time reduction for a shape uses the two
medians in the same run.
[Shapes, selected tiles, per-replay times and device comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json)

### Qwen4 matrix sizes

The search covered 60 shapes and 1,386 shape and launch
combinations per run. The candidate covers ten output-width and
inner-dimension pairs with one to 64 input rows. On all 50 timed
shapes in that range, the chosen tiles reduced median kernel time
on the second run. Reductions ranged from 3.50% to 45.20% with
a median of **26.87%**. These percentages weight each shape
equally. Nsight Compute could not access the hardware counters
on Thor-01, so we could not measure DRAM traffic.

| Output columns | Inner dimension | Rows | Output tile | Warps |
|---:|---|---|---|---:|
| 256 | 2,048 or 8,192 | 1–16 | 16 × 32 | 2 |
| 256 | 2,048 or 8,192 | 17–32 | 32 × 16 | 2 |
| 256 | 2,048 or 8,192 | 33–64 | 64 × 32 | 4 |
| 512 or 640 | 2,048 | 1–32 / 33–64 | 32 × 64 / 64 × 64 | 2 / 4 |
| 1,024 | 2,048 | 1–32 / 33–64 | 32 × 128 / 64 × 128 | 4 |
| 2,048 | 512, 2,048, 4,096 or 6,144 | 1–32 / 33–64 | 32 × 128 / 64 × 128 | 4 |
| 8,192 | 256 | 1–32 / 33–64 | 32 × 128 / 64 × 128 | 4 |

The 16- and 32-row tiles compiled to `mma.sync` on this stack,
while the original used `tcgen05.mma`. Keeping the same K tile
does not prove equal rounding. A separate seed-43 test included
all 640 shapes, non-finite values, changes of scale, padded
rows and nonzero offsets. It matched **850,427,520/850,427,520**
BF16 words in eager execution and CUDA graph replays.

On a diagnostic width-eight server we then ran the original
and candidate kernels side by side on the same activations.
We compared the words on the device during capture and replay.
After warmup (8,058 calls), we ran one to eight clients and then
eight to one. All 106,158 measured calls passed, covering
**7,780,836,864 BF16 words**. This diagnostic doubles the selected
matrix multiplications, so we excluded it from timing. These
comparisons apply to the tested inputs and stack only.
Every one of the 22 Qwen4 tile rules was exercised during
both client sweeps.

### Tendem matrix sizes

During tree verification, each of the 48 GDN layers projects
5,120 inputs to 96 outputs. At 32 nodes per request, one to four
clients fit into just one 128 × 128 output tile. Eight clients
need two. We changed the launch for this projection and two
other small products in the mixed Tendem draft. We left the
NVFP4 kernels and the FP32 accumulation order along K alone.

| Output columns | Inner dimension | Rows | Output tile | Warps |
|---:|---:|---|---|---:|
| 96 | 5,120 | 1–64 | 16 × 32 | 2 |
| 96 | 5,120 | 65–256 | 64 × 32 | 4 |
| 256 | 5,120 | 1–64 | 32 × 32 | 2 |
| 256 | 5,120 | 65–128 | 64 × 32 | 4 |
| 1,280 | 5,120 | 1–64 | 32 × 128 | 4 |

The two sweeps each covered 21 shapes and 483 launches with
different shape or tile settings. On the second sweep, all 16
timed shapes covered by this policy ran faster. Reductions in
median kernel time ranged from 9.24% to 35.37%, with a median of
**21.93%**. At 96 outputs, the reductions were 32.7%, 11.6%
and 15.0% for 32, 128 and 256 rows. Nsight Compute could
not access the Thor-02 hardware counters either.

The seed-43 comparison covered all 448 row counts across
the three products. All **168,482,784 BF16 words** matched.
The diagnostic server compared 2,897 warmup calls, then
replayed 2,982 calls in ascending client order and 2,982 in
descending order. Both exercised all five tile rules. These
two passes matched on all **85,085,184
BF16 words** and returned the same replies. As on Qwen4, the
16- and 32-row kernels used `mma.sync`. The 64-row kernel
used `tcgen05.mma`. We retain the original launch for every
shape outside the table, for bias, for other data types, and
for inputs outside the tested dense layout and alignment.

### Wider matrix outputs

We ran two further sweeps per host on products outside these
policies. Each sweep covered 490 shape and launch combinations
on Qwen4 and 118 on Tendem. We selected the lowest median time
for each shape in the seed-42 sweep, including the original
launch as a candidate. The table measures the same selection
against the original kernel in the reverse-order seed-44 sweep.
Positive numbers mean lower kernel time.

| Host and outputs | Shapes faster | Median reduction | Range |
|---|---:|---:|---:|
| Qwen4, 2,560 through 12,352 columns | 25/25 | 8.09% | 0.84% to 29.24% |
| Qwen4, 248,320 vocabulary rows | 6/10 | 0.12% | −0.97% to 2.12% |
| Tendem, 5,120 and 6,144 columns | 9/10 | 3.19% | −0.12% to 9.69% |

The strongest Qwen4 result here was a four-row product with
2,048 inputs and 2,560 outputs. A 16 × 128 tile with four warps
saved 17.83 microseconds in the confirmation. For 64 rows of
the 12,352-column projection the savings were only 1.74
microseconds. We left these shapes and the full vocabulary
projection unchanged in the release. The sweeps used synthetic
inputs and CUDA events. Their percentage changes cannot be
added to the HTTP rates below.

### Testing more Qwen4 products with up to 32 rows

We tested a second wheel against `fea2200`. Both enabled the
same Qwen4 flag. The only modified package module was
`ax_thor_bf16.py`. For 2,048 inputs, outputs in the set
{2,560, 8,192, 9,216, 12,288, 12,352} and 1–32 rows, the new
version used 16 × 128 through 16 rows and 32 × 128 thereafter,
with four warps. Above 32 rows on these products the original
configuration handles the entire launch. The 12,352-column
case ends in a half-full tile. We did not change the vocabulary
projection or the first ten products.

We fixed this rule after the screens and used new seeds 47 and
49 for the additional test. Each run timed all five products
at every row count from 1 through 32 with 21 replays per launch.
The first order was shuffled and the second reversed it. The
selected tile beat the original in all 160 cases in both runs.
Median kernel-time reductions were 7.70% and 7.53%. The per-shape
ranges were 2.81–29.77% and 4.16–29.65%.

The seed-43 device check included row 33 on the new products
and the original rule boundaries. All 815 shapes and
1,728,403,072 BF16 words matched. The graphs that mix selected
and fallback launches also matched, including 86,826,240 BF16
and 15,888,384 FP32 values. On live model inputs the diagnostics
ran the two implementations side by side and returned the
original result. At draft widths eight and four we varied the
clients from one through eight, then reversed the order. All
ten new rules ran inside the graphs in each direction at both
widths. The four passes matched on 26,792 calls, including
26,272 in graph replays, and 4,564,987,904 BF16 words.
[Measured shapes, inputs and trial records](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json)

#### Where the five additional products run

We compared the installed smaller-tile wheel at `fea2200` to a
trial wheel that also changes the five products above. Both
set `AX_THOR_BF16_TILES=1`. Across four replays we matched the
sequence of kernel names on each CUDA stream in each graph.
The only different block sizes were the **41 target and ten
draft** matmuls that switched from eight warps to four. At
width eight and eight clients, none changed. The matrix
products had too many rows for the additional rules.

All times below are milliseconds. “Sum” adds the individual
durations of the 51 changed kernels. “Alone” counts wall time
with at least one of those kernels running and no kernel from
outside that set running in the same graph. For “All matmuls
alone” the set is all persistent matmuls, including the original
ones. This counts an interval shared by two matmuls once. We
take the union of the GPU intervals in each graph and subtract
the union for all kernels outside the set. “Graph spans” adds
the elapsed time between the first start and the last finish
in each of the target and draft graphs. We average over replays.
The final column uses the median interval between consecutive
target starts. Each row compares the released option to the trial.

| Width | Clients | Replays per graph | Sum | Alone | All matmuls alone | Graph spans | Start interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4 | 9.607 → 8.736 | 8.261 → 8.405 | 27.455 → 27.442 | 40.211 → 39.908 | 41.227 → 40.823 |
| 4 | 4 | 4 | 10.146 → 9.149 | 8.681 → 8.780 | 29.575 → 29.322 | 56.842 → 56.352 | 59.424 → 59.321 |
| 4 | 8 | 4 | 9.886 → 9.449 | 8.498 → 7.974 | 29.661 → 29.383 | 74.956 → 74.762 | 80.271 → 80.249 |
| 8 | 1 | 4 | 9.585 → 8.804 | 8.319 → 8.473 | 28.141 → 27.748 | 46.896 → 46.277 | 48.039 → 47.394 |
| 8 | 4 | 4 | 9.932 → 9.518 | 8.569 → 8.071 | 29.930 → 29.731 | 73.111 → 72.931 | 75.784 → 75.591 |
| 8 | 8 | 4 | 0.000 → 0.000 | 0.000 → 0.000 | 30.327 → 30.286 | 102.471 → 102.283 | 107.798 → 107.725 |

At one client the 51 kernels took less time in total, but they
also overlapped less with other kernels. Their time alone
**increased** by 0.14–0.15 ms. The time with only persistent
matmuls running fell by 0.013 ms at width four and by 0.393 ms
at width eight. The graph spans fell by 0.303 and 0.619 ms.
An interval free of other kernels gives a description of
concurrency. It cannot determine which kernel blocked the next
step. In the unchanged eight-client control, graph spans also
fell by 0.188 ms over these short traces.
[Per-replay measurements and wheel hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json)

#### Longer traces in reverse order

We repeated the four profiler launches in reverse order after
the HTTP tests below. For each server we submitted one group of
256-token responses at eight, four and one client, in that order.
A 26-step window starting at step three captured 25 full replays
of each graph per group. The target start interval uses the
24 gaps. All 26 paired responses matched on output hash and
verification count. The columns use the same definitions and
milliseconds as the shorter traces.
[Intervals under `long_kernel_spans`](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-matmul.json)

| Width | Clients | Replays per graph | Sum | Alone | All matmuls alone | Graph spans | Start interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 25 | 9.721 → 8.900 | 8.360 → 8.565 | 28.034 → 28.076 | 41.329 → 41.171 | 42.270 → 42.085 |
| 4 | 4 | 25 | 10.171 → 9.132 | 8.685 → 8.790 | 29.584 → 29.534 | 61.240 → 60.792 | 64.782 → 64.137 |
| 4 | 8 | 25 | 9.296 → 8.925 | 7.969 → 7.511 | 28.054 → 27.754 | 80.365 → 80.098 | 86.207 → 85.928 |
| 8 | 1 | 25 | 9.736 → 8.985 | 8.433 → 8.633 | 29.023 → 28.988 | 47.668 → 47.342 | 48.671 → 48.461 |
| 8 | 4 | 25 | 9.924 → 9.487 | 8.532 → 8.050 | 30.025 → 29.714 | 77.736 → 77.276 | 81.203 → 80.762 |
| 8 | 8 | 25 | 0.000 → 0.000 | 0.000 → 0.000 | 28.313 → 28.333 | 107.668 → 107.500 | 113.759 → 113.598 |

At one client the 51 projections again took **more** time
without other kernels running, about 0.20 ms more at each
width. The interval with only persistent matmuls running
changed by +0.042 and −0.035 ms. Median target start intervals
fell by 0.185 and 0.210 ms. Even the unchanged eight-client
width-eight control fell by 0.161 ms. This experiment did
not establish a consistent reduction in the time exposed at
one client.

#### Client measurements with the five additional products

The same deterministic commands compared the current rule for
ten products with the trial covering 15. Both sides enabled
`AX_THOR_BF16_TILES=1`. There were four paired restarts per slot
count and width, 32 starts overall. We reversed the launch order,
the order of the client counts and the order of fixed and
refilled answers between pairs. All runs used the same client.
We verified the installed module and wheel hashes since both
policies logged the same name. There were no retractions.
In the [`qwen4_tileexpand` results](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json),
`off` identifies the ten-product rule, `on` the 15-product trial.

Each streaming pass used the 24 prompts with 128 tokens
per request. Pooled rates divide total tokens by elapsed time
summed over all four starts of one arm. Paired ranges show
the gain within a restart pair. The last column gives the
range of per-pass p95 TTFT.

| Slots / width | Clients | tok/s, ten → 15 | Pooled gain | Paired range | Wins | p95 TTFT ms, ten → 15 |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 1 | 61.16 → 61.69 | +0.88% | +0.64% to +1.28% | 4/4 | 220–223 → 220–224 |
| 4 / 4 | 2 | 94.61 → 95.82 | +1.28% | +0.99% to +1.81% | 4/4 | 269–272 → 268–273 |
| 4 / 4 | 4 | 145.24 → 145.92 | +0.47% | +0.04% to +0.91% | 4/4 | 299–303 → 300–303 |
| 4 / 8 | 1 | 66.78 → 67.34 | +0.84% | +0.41% to +1.19% | 4/4 | 226–228 → 225–229 |
| 4 / 8 | 2 | 100.63 → 101.06 | +0.43% | +0.29% to +0.57% | 4/4 | 284–286 → 283–287 |
| 4 / 8 | 4 | 145.58 → 146.21 | +0.43% | +0.33% to +0.56% | 4/4 | 331–334 → 330–335 |
| 8 / 4 | 1 | 61.16 → 61.67 | +0.84% | +0.64% to +1.00% | 4/4 | 220–223 → 220–222 |
| 8 / 4 | 4 | 145.17 → 146.29 | +0.77% | +0.50% to +1.17% | 4/4 | 301–304 → 299–302 |
| 8 / 4 | 8 | 206.02 → 207.11 | +0.53% | +0.36% to +0.78% | 4/4 | 450–453 → 447–462 |
| 8 / 8 | 1 | 66.99 → 67.42 | +0.64% | +0.12% to +0.97% | 4/4 | 225–227 → 228–229 |
| 8 / 8 | 4 | 145.57 → 146.06 | +0.34% | +0.03% to +0.60% | 4/4 | 331–334 → 330–335 |
| 8 / 8 | 8 | 193.80 → 194.10 | +0.15% | −0.02% to +0.40% | 3/4 | 449–452 → 449–454 |

On the 88 numerical questions, the table gives mean seconds
per pass. Changes compare completed requests per second.
The 15-product trial was faster on 16/16 passes with fixed
groups and 14/16 passes with continuous refill.

| Slots / width | Fixed s, ten → 15 | Rate gain | Wins | Refill s, ten → 15 | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 97.69 → 96.99 | +0.73% | 4/4 | 70.66 → 70.34 | +0.45% | 4/4 |
| 4 / 8 | 76.54 → 76.11 | +0.57% | 4/4 | 58.30 → 58.05 | +0.43% | 4/4 |
| 8 / 4 | 70.41 → 69.95 | +0.66% | 4/4 | 51.36 → 51.09 | +0.52% | 4/4 |
| 8 / 8 | 58.10 → 57.90 | +0.35% | 4/4 | 44.44 → 44.45 | −0.03% | 2/4 |

The **2,816/2,816** numerical pairs and **1,152/1,152** streamed
pairs matched in output IDs and per-request verification counts.
Every numerical pass scored 86/88 strict without hitting the
cap. Only **2/16** one-client pairs reached 1% more throughput
before rounding. At eight slots, width eight, full occupancy
changed by +0.15% even though the five products keep the
original dispatch at 64 rows. The normal-EOS refill rate changed
by −0.03% there. We kept the ten-product policy in `fea2200`.
The [selection criteria](../../docs/decisions/2026-12-17-thor-nvfp4.md#choosing-a-wider-qwen4-trial)
require a repeatable one-client benefit.

### Comparing tile settings in the server

The primary paired series and GPU traces used revision
`11b0ccb`, which included both experiments. **Only the Qwen4
option remains in the current plugin.** The Tendem policy slowed
eight-client requests, so we removed its serving and test code.
To repeat that experiment, build and install the wheel from
`11b0ccb` in a separate environment and use that revision of
the launcher and device test. The Qwen4 switch selects
`qwen4_tiles` on the day-0 runtime. The experimental revision
selected `tendem_tiles` on 1.0.0. Each process checks its launch plan
and the 20-SM GPU, then verifies the PyTorch and Triton versions
and four pieces of SGLang source, including the grid mapping.
We check the server log for an actual selection during startup.
The flag stays off by default. Use a separate process to change it.

```bash
# df-thor-01, Triton draft attention and width eight
AX_THOR_BF16_TILES=1 QWEN4_TUNE_WIDTH=8 \
  bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8

# df-thor-02, historical experiment at 11b0ccb only
AX_TENDEM_BF16_TILES=1 \
  bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic
```

For each host, slot count and width, compare against the
same command with its tile flag set to `0`. The primary series
pairs four starts per setting. Two pairs run enabled first and
two run disabled first. The second and fourth pairs also reverse
the order of the two 88-question passes and the order of the
streaming client counts. The 88-question client uses normal EOS
with a 1,536-token cap. The holdout requests exactly 128 tokens
per prompt. For Qwen4 we add `--verify-counts` to the streaming
client. Tendem already reports this count. Each start serves
both types of traffic. Compare timings within each pair.

We report the total number of questions or tokens divided by the
sum of elapsed wall times. For a fixed number of questions,
a rate gain of 5% means the old time divided by the new time
is 1.05. A win counts a pair with a positive rate change.
First-token percentiles use the nearest rank within each start.
The [paired records](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)
include the request times, output digests, verification count
comparisons, variation across starts and one-second samples
of GPU frequency, temperature and GPU rail power after readiness.
A separate Qwen4 pilot used an earlier build on just one pair
and omitted the streamed verification counts. We exclude it
from the primary series.

### Qwen4 with smaller BF16 tiles

The smaller tiles improved the rate in every pair for all three
streaming loads, fixed groups and continuous refill. Each of the
32 launches used the installed wheel. We compared 16 enabled
starts to 16 controls. The change preserved all **2,816**
numerical answers and **1,152** streamed sequences. The
verification counts also agreed for every request. All numerical
sequences matched the target-only reference, including the two
answers per pass that failed strict grading. No numerical answer
hit the limit. The four-start coefficient of variation for each
rate or completion time was at most 0.31% within an arm.

For the numerical questions, the table reports the mean seconds
to finish all 88. The percentage measures the change in questions
per second. At eight slots, width eight still finished first.

| Slots / width | Fixed s, off → on | Rate gain | Wins | Refill s, off → on | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 104.22 → 97.66 | +6.72% | 4/4 | 73.86 → 70.60 | +4.62% | 4/4 |
| 4 / 8 | 80.48 → 76.54 | +5.14% | 4/4 | 60.26 → 58.28 | +3.39% | 4/4 |
| 8 / 4 | 74.31 → 70.49 | +5.41% | 4/4 | 52.98 → 51.42 | +3.05% | 4/4 |
| 8 / 8 | 60.42 → 58.15 | +3.90% | 4/4 | 45.19 → 44.53 | +1.49% | 4/4 |

![At both widths the Qwen4 streaming gain from smaller BF16 tiles was highest with one client and narrowed as the server filled.](../../docs/figures/jetson-thor-nvfp4-bf16.svg)

For 24 streams of 128 tokens each, width four gave the highest
rate at eight clients, **206.05 tok/s**. Width eight was faster
at one client. The last column gives the range of p95 first-token
times over restarts. At eight clients those ranges overlap for
both widths.

| Slots / width | Clients | tok/s, off → on | Pooled gain | Pair range | Wins | p95 TTFT ms, off → on |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 1 | 56.38 → 61.16 | +8.47% | +8.18% to +8.69% | 4/4 | 223–226 → 220–222 |
| 4 / 4 | 2 | 89.15 → 94.72 | +6.24% | +5.97% to +6.40% | 4/4 | 276–278 → 269–273 |
| 4 / 4 | 4 | 138.94 → 145.46 | +4.69% | +4.52% to +5.10% | 4/4 | 307–310 → 300–303 |
| 4 / 8 | 1 | 62.62 → 66.90 | +6.83% | +6.75% to +6.94% | 4/4 | 228–230 → 226–230 |
| 4 / 8 | 2 | 95.55 → 100.69 | +5.38% | +5.13% to +5.69% | 4/4 | 290–293 → 284–287 |
| 4 / 8 | 4 | 140.56 → 145.58 | +3.57% | +3.38% to +3.72% | 4/4 | 336–339 → 331–333 |
| 8 / 4 | 1 | 56.39 → 61.11 | +8.37% | +8.17% to +8.49% | 4/4 | 224–226 → 220–223 |
| 8 / 4 | 4 | 138.60 → 145.01 | +4.62% | +4.38% to +4.86% | 4/4 | 306–309 → 300–302 |
| 8 / 4 | 8 | 199.57 → 206.05 | +3.25% | +2.90% to +3.81% | 4/4 | 453–454 → 449–465 |
| 8 / 8 | 1 | 62.66 → 66.95 | +6.84% | +6.74% to +7.09% | 4/4 | 229–232 → 225–228 |
| 8 / 8 | 4 | 140.43 → 145.46 | +3.58% | +3.29% to +3.86% | 4/4 | 337–339 → 331–334 |
| 8 / 8 | 8 | 190.46 → 193.77 | +1.74% | +1.40% to +2.01% | 4/4 | 451–460 → 446–461 |

The next table uses the mean time until ready, then the mean
and p95 request latency over 352 refill requests per arm.
The last column gives the range of peak GPU temperature across
both arms. The GPU ran at the configured maximum of 1,386 MHz
in 8,631/8,860 samples. All 32 launches finished without
request retractions.

| Slots / width | Ready s, off → on | Mean request s, off → on | p95 request s, off → on | Peak GPU °C |
|---|---:|---:|---:|---:|
| 4 / 4 | 107.86 → 107.78 | 3.33 → 3.18 | 7.23 → 6.92 | 74.38–75.56 |
| 4 / 8 | 107.38 → 106.14 | 2.72 → 2.63 | 5.93 → 5.73 | 73.88–75.34 |
| 8 / 4 | 109.55 → 109.76 | 4.52 → 4.39 | 10.23 → 9.97 | 72.94–75.00 |
| 8 / 8 | 108.12 → 111.19 | 3.84 → 3.79 | 8.49 → 8.39 | 72.53–74.97 |

### Where Qwen4 saves GPU time

We profiled one fixed group of 256-token replies at each load
on separate eight-slot servers. The recorded settings matched
the eight-slot HTTP comparison. All times in this table are in
milliseconds. The two kernel columns show the average sum of
`matmul_kernel_persistent` durations per replay. The last
column is the median interval between target graph starts.
Each observation includes four replays and three intervals.
The columns can overlap. Use the HTTP tests above to estimate
the effect on client throughput.
[Graph launches, block counts and times](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tile-profiles.json)

| Width | Clients | Target matmul, off → on | Draft matmul, off → on | Start interval, off → on |
|---:|---:|---:|---:|---:|
| 4 | 1 | 28.619 → 24.564 | 6.355 → 6.108 | 45.491 → 41.653 |
| 4 | 4 | 29.916 → 26.248 | 6.408 → 6.248 | 63.117 → 59.864 |
| 4 | 8 | 29.234 → 26.614 | 6.317 → 6.214 | 83.324 → 80.649 |
| 8 | 1 | 28.573 → 24.523 | 6.309 → 6.171 | 51.725 → 47.941 |
| 8 | 4 | 29.446 → 26.723 | 6.256 → 6.205 | 78.431 → 75.957 |
| 8 | 8 | 28.962 → 27.287 | 6.283 → 6.256 | 109.406 → 107.622 |

Each target replay had 375 persistent matmuls. Of these, 333
switched from eight warps to two or four. For the draft graph
the count was 21 of 32. At one client the target kernels saved
about 4.05 ms per replay at either width. On the widest and
busiest case they saved 1.68 ms, and the draft kernels saved
only 0.03 ms. This explains why the relative benefit was greatest
at low concurrency.

In the Qwen4 traces, the sum of target matmul time outside
other target-graph streams at width four fell from 23.24 to
20.26 ms at one client and from 24.10 to 21.95 ms at eight.
This measure subtracts the union of intersecting kernel
intervals on other streams from each matmul duration. It
describes overlap within the target graph. It cannot identify
all dependencies between kernels.

### Tendem with smaller BF16 tiles

**Leave the original tiles in place on Tendem.** The eight-slot
server was slower on every paired refill run and on every
eight-client streaming run. The largest pooled rate change at
four slots was +0.22% at one client, with one pair losing 0.40%.
The numbers below come from four pairs per slot count. The
tree used 16 draft positions and 32 verification nodes.

| Slots / width | Fixed s, off → on | Rate gain | Wins | Refill s, off → on | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 16 | 159.30 → 159.25 | +0.03% | 2/4 | 108.59 → 108.69 | −0.09% | 1/4 |
| 8 / 16 | 115.82 → 116.01 | −0.16% | 1/4 | 74.58 → 74.87 | −0.39% | 0/4 |

Each streaming observation used 72 requests of 128 tokens.
All **1,728** streaming and **1,408** numerical replies matched
their paired controls, including the verification counts. Each
numerical pass still scored 84/88 strict with two length stops.
As with the original tree, only 12/88 sequences matched the
target-only reference.

| Slots / width | Clients | tok/s, off → on | Pooled gain | Pair range | Wins | p95 TTFT ms, off → on |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 16 | 1 | 65.14 → 65.29 | +0.22% | −0.40% to +0.60% | 3/4 | 194 → 193–194 |
| 4 / 16 | 2 | 109.18 → 109.20 | +0.02% | −0.27% to +0.36% | 2/4 | 337–345 → 337–342 |
| 4 / 16 | 4 | 177.96 → 177.74 | −0.13% | −0.44% to +0.48% | 1/4 | 361–368 → 361–370 |
| 8 / 16 | 1 | 65.07 → 65.02 | −0.08% | −0.57% to +0.53% | 1/4 | 194–195 → 193–195 |
| 8 / 16 | 4 | 177.83 → 177.79 | −0.02% | −0.21% to +0.28% | 2/4 | 363–370 → 362–367 |
| 8 / 16 | 8 | 264.47 → 263.52 | −0.36% | −0.52% to −0.15% | 0/4 | 441–451 → 443–448 |

The GPU ran at 1,386 MHz in 7,895/7,995 samples. No requests were
retracted on any of the 16 starts.

| Slots / width | Ready s, off → on | Mean request s, off → on | p95 request s, off → on | Peak GPU °C |
|---|---:|---:|---:|---:|
| 4 / 16 | 72.38 → 67.81 | 4.63 → 4.64 | 9.07 → 9.08 | 85.56–89.28 |
| 8 / 16 | 72.12 → 71.78 | 6.03 → 6.05 | 12.11 → 12.17 | 88.00–92.81 |

### Why Tendem kernel gains did not reach clients

Each replay of the eight-slot target graph contained 48
persistent BF16 projections. All 48 ran on a separate stream
and each overlapped exactly one CUTLASS device kernel. We
matched them by timestamps within each graph replay. The
joint span runs from the earlier kernel start to the later
finish. The table sums each metric per replay and averages
over four replays at one and four clients and three at eight.
The final column is the median interval between target starts.
All times are in milliseconds.
[Per-replay kernel intersections and intervals](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tile-profiles.json)

| Clients | BF16, off → on | CUTLASS, off → on | Intersection, off → on | Joint span, off → on | Start interval, off → on |
|---:|---:|---:|---:|---:|---:|
| 1 | 13.787 → 10.044 | 16.125 → 16.274 | 13.706 → 9.966 | 16.206 → 16.352 | 90.409 → 89.620 |
| 4 | 12.821 → 7.643 | 17.303 → 17.207 | 12.753 → 7.574 | 17.370 → 17.276 | 116.544 → 116.365 |
| 8 | 7.729 → 2.203 | 18.574 → 19.344 | 7.648 → 2.012 | 18.654 → 19.535 | 153.097 → 153.399 |

At eight clients, 7.65 of the original 7.73 ms already overlapped
the adjacent CUTLASS kernel. The smaller tiles shortened the
BF16 work by 5.53 ms while the joint span grew by 0.88 ms.
The profiles show how little of the original time was exposed.
They do not establish why the CUTLASS duration changed. On the
draft graph the sum for 21 persistent matmuls changed from
3.195 to 3.142 ms per replay.

### Qwen4 tiles with mixed decoding and slot reuse

On the Qwen4 release at `fea2200` we combined
`AX_DFLASH_MIXED_GREEDY=1` with the deterministic command.
We paired one restart with and one without the smaller tiles
at each width and slot count. Each start also ran the 88
numerical questions before the mixed and turnover clients.
All 704 numerical replies and their verification counts matched
between arms. The times below are for the numerical questions
alone. They describe one pair per configuration.

| Slots / width | Fixed s, off → on | Rate gain | Wins | Refill s, off → on | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 104.50 → 97.42 | +7.27% | 1/1 | 73.91 → 70.52 | +4.80% | 1/1 |
| 4 / 8 | 80.48 → 76.66 | +4.98% | 1/1 | 60.23 → 58.39 | +3.15% | 1/1 |
| 8 / 4 | 74.54 → 70.37 | +5.92% | 1/1 | 53.20 → 51.27 | +3.76% | 1/1 |
| 8 / 8 | 60.28 → 58.18 | +3.61% | 1/1 | 45.12 → 44.48 | +1.45% | 1/1 |

The [mixed client](#greedy-replies-in-a-mixed-batch) checked
24 greedy probes against the serial reference with four types
of sampled peers and two orders. It also ran two greedy-only
controls. Across eight starts all **1,536** mixed and **384**
control replies matched. All eight serial digests matched one
another and the previous comparison on this prompt set.

The [slot reuse client](#qwen4-disconnections-and-live-slot-reuse)
then ran four direct submissions, four early stops and four
disconnects on each start. All 480 replacements returned their
first tokens before the surviving request ended. None changed
the greedy reply, and the counters for running requests, queued
requests and allocated positions returned to zero after each
wave. These are greedy checks with sampled peers. The sampled
text itself can vary with request history.

### First requests with a fresh Triton cache

Each start used its own new `TRITON_CACHE_DIR`. Other caches,
including the filesystem cache and compiled libraries outside
that directory, could already be warm. The client sent the first
24 measured holdout prompts with 32 output tokens each, at one,
eight, eight and one concurrent requests in that order, before the numerical
runs. All four passes used the same prompts, seed 42 and ignored
EOS. This isolates some startup costs from the 128-token rates
above. The servers could still execute their normal startup
warmup.

The table uses three fresh starts per arm on each eight-slot
server. “Ready” is mean time in seconds. The binary counts are
the files matching the persistent matmul kernel in that Triton
cache at readiness and after both 88-question passes.
The next two columns give the range of first-token times in
milliseconds for the very first request and of p95 for the first
eight-client pass. Throughput compares the first and second
eight-client passes, pooled within an arm.
[Cache counts and first-token timings](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)

| Host | Tiles | Ready s | Binaries, ready → end | First request ms | First C8 p95 ms | First → second C8 tok/s |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | Original | 142.89 | 5 → 5 | 302–333 | 1,059–1,130 | 103.84 → 115.96 |
| Qwen4 | Smaller | 146.98 | 19 → 19 | 321–348 | 1,097–1,149 | 104.43 → 117.66 |
| Tendem | Original | 107.86 | 5 → 5 | 137–148 | 439–449 | 116.56 → 193.87 |
| Tendem | Smaller | 110.32 | 12 → 12 | 143–150 | 440–460 | 115.20 → 192.93 |

On Qwen4 at `fea2200`, width eight, the smaller tiles added 14
persistent matmul binaries at startup. The server took an extra
4.09 s to reach readiness on average. In both arms each first
C1 pass compiled three more binaries and each first C8 pass
added seven, all for other kernels. On the second C8 pass,
p95 TTFT dropped to 453–459 ms with the original tiles and
449–452 ms with the smaller tiles. All 576 short replies
matched their corresponding prompts on the first pass.
For low startup latency, preserve a compatible cache and warm
up with the expected concurrency.

On the Tendem experiment at `11b0ccb`, the eight-client rate
rose substantially on the second pass in both arms. No new
persistent matmul binaries appeared after readiness. Each
first eight-client pass did add 15 other GPU binaries to the
Triton cache. The observations cannot attribute all the
difference to compilation. To measure the warm service, include
a pass at the intended concurrency and report first-use results
separately. All 576 short replies across the six starts matched
their corresponding prompts on the first pass.

### Smaller tiles on 192 multilingual questions

We kept normal EOS and a cap of 768 output tokens on the
[unscored multilingual workload](#regenerating-the-multilingual-questions).
There are two restarts per arm at each slot count and draft
width. The second pair reverses the launch order and protocol
order. The times are mean seconds per 192 questions. Percentage
changes measure the rate of completed requests. “Wins” counts
the pairs in which enabling the smaller tiles was faster.
Both arms used the same tokenizer within a model.
[Per-start comparisons and the target controls](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)

#### Qwen4 multilingual replies

With the wheel at `fea2200`, all **3,072/3,072** pairs agreed
on the full output IDs, stop reasons and per-request verification
counts. Each of the 32 passes produced 97,877 tokens with 29
capped replies. All 192 output sequences also matched the earlier
[deterministic target-only reference](#qwen4-with-192-multilingual-questions-and-normal-eos)
at each slot count. There is no grading key for this set.

| Slots / width | Fixed s, off → on | Rate gain | Wins | Refill s, off → on | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 753.75 → 712.47 | +5.79% | 2/2 | 639.52 → 609.94 | +4.85% | 2/2 |
| 4 / 8 | 716.53 → 686.96 | +4.30% | 2/2 | 619.43 → 597.61 | +3.65% | 2/2 |
| 8 / 4 | 521.34 → 503.42 | +3.56% | 2/2 | 448.20 → 434.67 | +3.11% | 2/2 |
| 8 / 8 | 527.23 → 514.80 | +2.41% | 2/2 | 453.93 → 447.38 | +1.46% | 2/2 |

The smaller tiles improved both submission methods in every pair.
With continuous refill, the fastest four-slot setting in this
test used width eight, while the fastest eight-slot setting
used width four. At eight slots, enabling the option at width
four also reduced the p95 of the individual refill requests from
27.93 to 27.08 s across the two passes per arm. That latency
includes the entire reply.

#### Tendem multilingual replies

Each of the eight tree starts at `11b0ccb` used 32 verification
nodes per request. We compared the original and the experimental
BF16 tiles. The replies matched on all **1,536/1,536** paired
comparisons, including every request's verification count.
All 16 passes produced the same 113,200 tokens, with 88 of 192
replies reaching the cap. At eight slots the experiment lost
both pairs under both submission methods.

| Slots / width | Fixed s, off → on | Rate gain | Wins | Refill s, off → on | Rate gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 16 | 717.22 → 717.03 | +0.03% | 1/2 | 558.25 → 558.31 | −0.01% | 1/2 |
| 8 / 16 | 500.97 → 502.04 | −0.21% | 0/2 | 374.95 → 376.53 | −0.42% | 0/2 |

We also ran the target alone at each slot count with deterministic
inference, Triton attention, unchunked prefill, unit KV pages and
4,096 positions per slot. Its four passes agreed on every output
sequence. They produced 115,511 tokens per pass with 95 capped
replies. **Only 3 of the 192 tree outputs matched this reference**
at either slot count. The workload has no grading key.

| Slots | Target alone, fixed s | Target alone, refill s | Original tree, refill s | Refill rate ratio |
|---:|---:|---:|---:|---:|
| 4 | 2,839.20 | 2,302.42 | 558.25 | 4.12× |
| 8 | 1,514.67 | 1,261.31 | 374.95 | 3.36× |

The rate ratios include differences in output length, KV layout,
prefill and generation. They describe time to serve these questions.
They cannot establish equal answer quality.

### Context limits and live slot reuse with smaller tiles

We used separate deterministic servers for this test. Each pair
compared the original and smaller tiles at one slot count and
draft width. On Tendem we used the experimental wheel at
`11b0ccb` with a fixed 32-node tree. Qwen4 used `fea2200`.
Each server ran both the [capacity test](#testing-live-kv-capacity)
and the [stream replacement tests](#qwen4-disconnections-and-live-slot-reuse).
The eight-slot servers ran capacity first and the four-slot
servers ran it last.

The times add the 20 concurrent groups per launch and exclude the
ten serial controls. The next column counts complete replies
matching serial generation across the two launches. “Closed”
counts the streams in 16 full groups per launch that disconnected
after 1, 2, 5 or 8 data events. The maximum wait for idle includes
client polling. It measures a group and gives no acknowledgement
of individual cancellations. The final column counts live replies
and replacements that matched their serial controls in 12 more
waves per launch. Both time columns compare disabled to enabled.
[Capacity, disconnect and reuse results](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-stability.json)

| Host | Slots / draft width | Concurrent s | Capacity matches | Closed | Max wait ms | Live matches |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | 4 / 4 | 54.31 → 53.07 | 160/160 | 128 | 424 → 419 | 96/96 |
| Qwen4 | 4 / 8 | 45.55 → 44.93 | 160/160 | 128 | 428 → 424 | 96/96 |
| Qwen4 | 8 / 4 | 93.39 → 92.01 | 320/320 | 256 | 414 → 424 | 192/192 |
| Qwen4 | 8 / 8 | 83.82 → 83.38 | 320/320 | 256 | 510 → 515 | 192/192 |
| Tendem | 4 / 16 | 123.84 → 124.33 | 160/160 | 128 | 589 → 589 | 96/96 |
| Tendem | 8 / 16 | 230.05 → 230.89 | 320/320 | 256 | 675 → 680 | 192/192 |

All eight Qwen4 starts reached full occupancy in each of the four
required bursts. There were **960/960** matching capacity replies
and **576/576** matching live replies, with no retractions or
unrecovered slots. All 64 probes repeated. In the chat test, each
of the 32 survivors matched its control. All 160 replacements
matched and began streaming while the survivor was active.
The four concurrent capacity timings decreased by 0.44–1.38 s
with the smaller tiles, with just one pair per setting.

Every Tendem server reached full occupancy in all four required
bursts without retraction and returned to its starting scheduler
counters. All 32 probes repeated. In the separate chat test,
all 16 survivors and 80 replacements matched. Each replacement
started generating before its survivor ended. With one pair per
slot count this test establishes no timing benefit for the
smaller Tendem tiles.

### Checking the installed wheels after removing the Tendem option

#### Qwen4 after removing the Tendem option

At each slot count and draft width we made two new starts at
`fea2200`, one with `AX_THOR_BF16_TILES=0` and one with it set
to `1`. At four slots the original tiles ran first. At eight
slots we reversed the order. We kept the same numerical and
streaming protocol as in the
[primary comparison](#qwen4-with-smaller-bf16-tiles).
[Results under `qwen4_tilerelease`](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)

| Slots / width | Fixed s, off → on | Refill s, off → on | One stream tok/s, off → on | Full occupancy tok/s, off → on | Full p95 TTFT ms, off → on |
|---|---:|---:|---:|---:|---:|
| 4 / 4 | 104.59 → 97.48 | 74.11 → 70.60 | 56.47 → 61.12 | 138.28 → 145.66 | 310 → 300 |
| 4 / 8 | 80.60 → 76.50 | 60.34 → 58.26 | 62.83 → 66.74 | 140.39 → 145.57 | 338 → 331 |
| 8 / 4 | 74.28 → 70.28 | 52.95 → 51.31 | 56.51 → 61.28 | 200.12 → 206.21 | 451 → 450 |
| 8 / 8 | 60.51 → 58.17 | 45.18 → 44.50 | 62.53 → 66.93 | 190.77 → 194.14 | 449 → 448 |

Across the four pairs **704/704** numerical replies and **288/288**
streams matched on IDs and verification counts. Each of the eight
starts also matched the corresponding first start of the earlier
wheel on all 248 requests. The 88 numerical answers scored 86
strict with no caps in every pass. The smaller tiles won all
12 streaming comparisons and all eight numerical comparisons.
Use the primary four pairs per setting for the rate estimates.

#### Tendem with the original matmuls

We ran the deterministic launcher with no BF16 override on
both `11b0ccb` and `fea2200`. At eight slots the earlier build
went first. At four slots the order reversed. Both wheels
served the 88 numerical prompts in fixed groups and with
continuous refill. Each also served 72 fixed-length streams
at one client, half occupancy and full occupancy.

Each of the four starts matched the first untiled control
at the same slot count in the primary experiment. There were
**704/704** numerical replies and **864/864** streams with
identical IDs and verification counts. Each numerical pass
scored 84/88 strict and hit the length cap twice. Here the
comparison tests the removal of an inactive code path. A
single pair per slot count cannot resolve small rate changes.
[Results under `tendem_recheck`](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)

| Slots | Fixed s, earlier → later | Refill s, earlier → later | Full occupancy tok/s, earlier → later | p95 TTFT ms, earlier → later |
|---|---:|---:|---:|---:|
| 4 | 159.93 → 159.11 | 109.05 → 108.45 | 176.87 → 178.10 | 365 → 363 |
| 8 | 115.72 → 116.02 | 74.53 → 74.57 | 264.88 → 264.78 | 444 → 446 |

#### Qwen4 with 8,192 tokens and width eight

On the [larger Qwen4 server](#testing-8192-token-requests)
we kept the 8,192-token chunk and 67,584 KV positions across
eight slots. We ran the capacity client first without the
tile override and then with it on a fresh server. Both used
`fea2200`. All **320/320** concurrent replies matched serial
generation. Each of the 30 groups per server, including serial
controls, repeated the earlier reference IDs. Both servers
reached full occupancy and at least 65,536 used KV positions
in the four full-context bursts. The eight streams overlapped
in all eight timed streaming groups per launch. There were
no retractions, and both servers returned to idle.
[Results under `qwen4_tilelong`](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)

Total time for the 20 concurrent groups moved from 314.12 to
313.62 s and p95 TTFT for 64 streamed requests stayed at
15.96 s. The short 24-prompt streaming check on these same
servers moved from 190.71 to 193.99 tok/s with identical
sequences and per-request verification counts. One pair and a
0.16% time difference on long inputs give little evidence of a
long-context speedup.

## When the reply streams overlap

A full KV pool and eight replies streaming at the same time are
different observations. We repeated the
[capacity client](#testing-live-kv-capacity) with per-request
timestamps on the public four- and eight-slot commands. The
eight-slot runs also included the mixed selector at width eight
with greedy-only input. Qwen4 used a 1,792-token context and
Tendem used 4,096 tokens.

The client recorded each request's submission time and the
first and last events carrying output IDs. We took the last
of the start events and the earliest of the final events. A
positive interval between them means every stream had started
and none had sent its last data event. We kept the submission
order, per-request delays and timings separately, since starting
workers in reverse order does not guarantee reverse arrival.

Eight groups used streaming. The other two allowed normal EOS
and used two fixed-group submissions. Within the eight streamed
groups, the 128- and 256-token bursts also had a full-occupancy
check on both the fixed and streamed submissions. The column for
the nominal KV budget counts how often reported usage reached
the number of slots times the per-request context during a sample
at full occupancy. Page rounding and speculative allocations can
affect this number.
[Per-request timing and server samples](../../docs/reports/data/2026-12-17-thor-nvfp4/capacity-streams.json)

The last column compares the same prompt on the same server,
first serially and then during both concurrent passes. The
overlap durations use the two full-length streamed bursts.
The p95 time to first token covers all the streamed inputs,
including the near-limit ones.

| Command | Slots | Overlapping groups | 128 / 256 overlap s | Nominal KV reached | p95 TTFT s | Same as serial |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 throughput | 4 | 8/8 | 0.822 / 1.653 | 4/4 | 1.335 | 64/80 |
| Qwen4 deterministic | 4 | 8/8 | 0.752 / 1.583 | 4/4 | 1.615 | 80/80 |
| Qwen4 throughput | 8 | 8/8 | 1.505 / 3.040 | 4/4 | 2.600 | 131/160 |
| Qwen4 deterministic | 8 | 8/8 | 1.121 / 2.270 | 4/4 | 3.136 | 160/160 |
| Qwen4 mixed | 8 | 8/8 | 1.119 / 2.267 | 4/4 | 3.138 | 160/160 |
| Tendem throughput | 4 | 8/8 | 0.566 / 1.697 | 3/4 | 5.416 | 36/80 |
| Tendem deterministic | 4 | 8/8 | 0.646 / 2.259 | 4/4 | 5.339 | 80/80 |
| Tendem throughput | 8 | 8/8 | 0.697 / 2.430 | 2/4 | 10.563 | 86/160 |
| Tendem deterministic | 8 | 8/8 | 0.932 / 2.789 | 4/4 | 10.588 | 160/160 |
| Tendem mixed | 8 | 8/8 | 1.493 / 3.535 | 4/4 | 10.568 | 160/160 |

All five Qwen4 starts reproduced their short serial control
at the end with no retractions. The throughput command permits
changes in concurrent replies. Across these starts, the presence
of overlapping streams did not guarantee matching outputs.

All five Tendem launches also recovered with no retractions.
The throughput command had three 256-token submissions with
peak sampled occupancy below the nominal number of positions.
The gaps were 256 positions on four slots and 512 on eight.
All three reached the requested number of simultaneous requests
with at least the sum of their input lengths in use. Both streamed
bursts overlapped at each slot count. The deterministic tree
and the mixed chain each reproduced their own serial replies
throughout. Their serial references can differ.

## Testing 8,192-token requests

We kept the deterministic launch settings and increased the context
to 8,192 and the KV budget on both servers. We used eight slots and
64-token pages. Qwen4 had 67,584 KV positions and width eight.
Tendem had 69,632 positions, 16 draft positions and 32 verification
nodes. Qwen4 kept four prefill graph sizes up to 256. Tendem's
two comparison settings added a 2,048-token graph to the original
17 sizes and used prefill chunks of 1,024 or 2,048 tokens.

On Qwen4 the original chunk was 8,192 tokens. With deterministic
FlashInfer prefill, both 1,024-token and both 2,048-token starts
failed before serving a request. SGLang rounded a truncated prefill
down to a multiple of 4,096. With a smaller chunk this would leave
zero tokens to schedule. The scheduler rejected the launch after
loading the weights. We exclude all four from timing. AX now
checks explicit chunk sizes before the load. The additional
comparisons use a 4,096-token chunk at the original split and
1,024, 2,048 and 8,192-token chunks at a 1,024-token split.
The 8,192-token control at both splits isolates the split change.

We tested the earlier configuration check with eight fresh
processes on Thor-01. Each ran the installed `doctor` logic and
the `serve` argument resolver, calling SGLang's `resolve_once()`
and stopping before loading weights. Both accepted the default,
a 1,024-token chunk with explicit Triton prefill, and that chunk
with a 1,024-token FlashInfer split. Both rejected a 2,048-token
chunk at the default split, a 1,024-token chunk with only the
decode backend changed to Triton, and a zero split. Two more
checks rejected the Qwen4 tile option with automatic launch
defaults disabled or the alternative matmul backend selected.
[Preflight checks and context tests](../../docs/reports/data/2026-12-17-thor-nvfp4/context-8192.json)

The [capacity client](#testing-live-kv-capacity) ran the same ten
groups on every start. Each group has eight repeated or truncated
prompts. We compare both concurrent passes to serial generation
and separately compare the group digests across launches. The
first three groups fill 8,192 positions per request with 64, 128
or 256 output tokens, respectively, and ignore EOS. We check
occupancy on the latter two groups, with both fixed and streamed
submissions. We also record it on the 64-token group, where an
early reply can finish before the last prompt enters. The final
two groups mix short and long inputs with staggered arrivals.
[Run times, reply checks and stream events](../../docs/reports/data/2026-12-17-thor-nvfp4/context-8192.json)

With the original Qwen4 settings each launch matched 160/160
concurrent replies to its own serial pass. All ten serial and
20 concurrent group digests on the second start matched the
first serial reference. All 12 full-length submissions reached
eight running requests with the input positions resident. The
20 concurrent groups took 314.30 and 314.17 s, with no request
retractions. The nearest-rank p95 time to first token on streamed
inputs of at least 4,096 tokens was 15.98 s on both starts.
Immediately afterward the short streaming holdout ran at 190.85
and 190.80 tok/s.

### Qwen4 prefill chunks and FlashInfer splits

Each row covers two starts. After the original two controls,
we ran four configurations and repeated them in reverse order.
The table gives the range across starts for the total time of the
20 concurrent groups and the nearest-rank p95 time to first token. Each
launch had 55 streams with at least 4,096 input tokens and only
nine shorter streams. The short p95 is therefore the maximum.
The final column uses a separate set of 24 short streams after
the capacity test.

| Chunk | Split | Replies matching serial | Groups matching first control | Concurrent s | Long p95 s | Short p95 s | Holdout tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 4,096 | 320/320 | 60/60 | 314.17–314.30 | 15.98 | 10.85–10.86 | 190.80–190.85 |
| 4,096 | 4,096 | 320/320 | 60/60 | 323.91–323.94 | 16.60–16.61 | 10.84–10.85 | 190.55–190.61 |
| 1,024 | 1,024 | 320/320 | 60/60 | 324.73–328.74 | 16.66–16.89 | 9.78–9.93 | 190.35–191.29 |
| 2,048 | 1,024 | 320/320 | 60/60 | 328.02–328.62 | 16.86–16.90 | 10.46–10.49 | 190.54–191.19 |
| 8,192 | 1,024 | 320/320 | 60/60 | 314.09–314.19 | 15.97–16.00 | 10.84–10.86 | 190.50–190.82 |

With both settings at 1,024, the median wait for the shorter
inputs fell from 7.69 to 6.27–6.36 s. The median for longer
inputs also fell, from 9.61 to 8.38–8.49 s. But the long-input
p95 increased, and the 20 groups took **3.98% longer** on
average. Changing the split alone moved the total time by
just −0.03%. Keep the original settings for overall completion
time. Consider a smaller chunk and matching split if the first
token on short requests takes priority.

All ten launches recovered, with zero retractions. The first
three groups reached full occupancy with resident input positions
in 60/60 concurrent submissions. All 240 subsequent short replies
matched the first holdout at their respective prompt positions.

### Tendem prefill chunks and graph sizes

Both 1,024-token runs with the extra graph completed the 20
concurrent groups a little sooner than either control. The mean
reduction was 0.37%. Capturing the 18 sizes took 11.02–11.38 s
versus 9.15–9.27 s for the original 17. Larger 2,048-token
chunks increased mean completion time by 4.68% relative to the
original settings and raised p95 time to first token for both
length groups. Keep the 1,024-token chunk and 17 sizes. Each row
uses two starts with the same prompt and timing definitions
as the Qwen4 table.

| Chunk | Graph sizes | Replies matching serial | Groups matching first control | Concurrent s | Long p95 s | Short p95 s | Holdout tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 17 | 320/320 | 60/60 | 498.18–499.11 | 24.18–24.24 | 14.22–14.23 | 264.05–264.31 |
| 1,024 | 18 | 320/320 | 60/60 | 496.63–497.00 | 24.07–24.12 | 14.14–14.20 | 264.16–264.49 |
| 2,048 | 18 | 320/320 | 60/60 | 521.88–522.06 | 25.68 | 15.36 | 264.80 |

All six starts recovered without any request retractions.
All 36 full-length submissions reached eight running requests
with the input positions resident. Subsequent short streams
matched the first holdout on all 432 replies. Each of those
Tendem holdouts used 72 requests.

## Eight-token replies

We repeated the Qwen4 holdout and the 72 Tendem prompts with eight
output tokens, at C1, C4, C4 and C1. Each row has one server start.
The match columns compare both passes with the first pass of the
first row for that model, at the same concurrency. Qwen4 used
FlashInfer draft attention throughout this test. The Qwen4 candidate
rows enabled short-context QSA and stable HC. Tendem used the matched
32-node baseline and the experimental fused build for its three
intermediate rows.

| Configuration | C1 tok/s | C4 tok/s | C4 p95 TTFT, ms | C1 / C4 matches |
|---|---:|---:|---:|---:|
| Qwen4, original stable HC, width 4 | 25.12 | 47.37 | 429–436 | 48 / 48 |
| Width 4 | 25.60 | 48.52 | 390–393 | 48 / 48 |
| Width 6 | 23.97 | 44.71 | 395–399 | 48 / 5 |
| Width 8 | 23.04 | 45.65 | 317–404 | 48 / 8 |
| Width 4 with subset | 25.92 | 48.17 | 382–425 | 48 / 29 |
| Width 6 with subset | 24.64 | 45.21 | 394–408 | 48 / 5 |
| Width 8 with subset | 23.55 | 45.83 | 319–420 | 48 / 7 |
| Original native HC, width 4 | 24.65 | 50.09 | 324–441 | 14 / 7 |
| Tendem, matched 32 nodes | 25.78 | 59.78 | 377–422 | 144 / 144 |
| 32 nodes | 25.54 | 59.62 | 378–423 | 144 / 144 |
| 16 nodes from batch 2 | 25.55 | 60.92 | 368–418 | 144 / 134 |
| 32 nodes, temperature 1.225 | 25.57 | 59.65 | 386–392 | 142 / 138 |
| Original minimal launch | 24.86 | 45.27 | 440–457 | 112 / 108 |

Width 4 with the full vocabulary matched all 96 Qwen4 replies. The
wider blocks spend a larger fraction of this short request on work
that cannot be amortized over later decode steps. On Tendem, the
matched baseline already contains most of the improvement over the
minimal launch. Treat the smaller differences among the tuned rows
as screen results.
[Qwen4 passes](../../docs/reports/data/2026-12-17-thor-nvfp4/qwen4.json)
· [Tendem passes](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem.json)

## Sustained serving

Each server stayed up across repeated passes without an intervening
warmup or a forced garbage collection. The workload used independent
streaming `/generate` requests with a fixed 128-token budget, zero
cached prompt tokens and positive verification counts. Twelve
additional single-client probes generated 64 tokens each before
and after the loop. A background thread sampled memory and GPU
telemetry every ten seconds. The sensor readings describe the
whole host at that instant.

Use [bench_thor_sustained.py](../../benchmarks/sglang/bench_thor_sustained.py)
to repeat this protocol. Pass `--qwen4` with the holdout token IDs
or `--tendem` with the release receipts directory. The script uses the
server's configured slot count. The `--telemetry` option assumes a
local client. Pass `--require-exact` for the additional live repeat
check. All tests compare the 12 serial probes before and after.
[Commands and interpretation](../../benchmarks/sglang/README.md#sustained-streaming-on-thor)

### Qwen4 at four clients with FlashInfer draft attention

Each row is one four-slot server running 40 passes of the 24 holdout
prompts. Both servers used FlashInfer for target and draft attention.
The width-four row used non-atomic HC, short-context QSA and the
draft vocabulary subset. The width-eight deterministic run kept native
HC, native QSA and the full head. Several settings changed together.

| Configuration | Duration, s | Overall tok/s | First / last ten passes tok/s | p95 TTFT range, ms | Matches to first pass | Peak sampled °C |
|---|---:|---:|---:|---:|---:|---:|
| Width 4, subset | 858.6 | 143.125 | 143.05 / 144.11 | 282–345 | 781/936 | 72 |
| Width 8, deterministic | 914.3 | 134.396 | 134.76 / 134.15 | 345–368 | 936/936 | 74 |

Both runs completed 960 requests and 122,880 output tokens. Each
reproduced all 12 serial probes after the loop. Median available
host memory in the first and last quarters was 67,305 and 67,186 MiB
for width four, and 64,941 and 64,925 MiB for width eight.
Each server then completed 400 stress requests with no client errors.
The delay-based cancellation test observed 108/108 and 109/109
aborts respectively. The small mixed-traffic check passed its state
tests on both servers. It reproduced 2/8 and 8/8 greedy replies from
the corresponding serial checks. The separate mixed verification
test above uses more prompts and sampling options.
[Long runs](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)
· [Stress checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Qwen4 with Triton draft attention

For this set we ran the public sustained client on each installed
server. Each pass streamed the 24 holdout requests using `/generate`.
The throughput profiles used the subset, stable HC and short-context
QSA. The deterministic profiles kept the native full head and used
`--require-exact` on the client. All four matched the twelve C1
sentinels. The repeat column compares concurrent passes with the
first pass on **that same server**. The clocks cover the passes only.

| Slots and profile | Passes | Time, s | Overall tok/s | First / last quarter tok/s | p95 TTFT range, ms | Repeats | Peak sampled °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4, throughput, width 6 | 38 | 781.5 | 149.368 | 149.873 / 149.613 | 284–323 | 855/888 | 74 |
| 4, deterministic, width 8 | 38 | 830.6 | 140.546 | 140.557 / 140.536 | 335–338 | 888/888 | 76 |
| 8, throughput, width 4 | 42 | 628.7 | 205.217 | 205.020 / 205.287 | 350–376 | 942/984 | 74 |
| 8, deterministic, width 4 | 42 | 646.9 | 199.448 | 199.559 / 199.485 | 429–460 | 984/984 | 76 |

The four-slot rows used 912 requests each and the eight-slot rows
1,008 each. For the quarter comparisons we used the first and last
nine or ten complete passes respectively. All four ended within
0.2% of their opening rates. Median available host memory in the
last quarter was within 223 MiB of the first in each run. These
observations cover 10–14 minutes per configuration. At eight slots
the deterministic profile traded 2.81% of throughput and a higher
first-token p95 for exact repeats on this workload.
[Passes and telemetry](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

### Sustained Qwen4 shortcut runs

We ran the shipped width choices without inherited tuning flags.
Each server took 42 passes of the 24 holdout prompts at 128 output
tokens. That gave 1,008 requests and 129,024 tokens per server. The
deterministic command used its default width eight and the native
selector. All four servers matched their twelve serial sentinel
replies after the loop.

| Slots and profile | Time s | Overall tok/s | First / last quarter tok/s | p95 TTFT range ms | Matches with pass one | Peak sampled °C |
|---|---:|---:|---:|---:|---:|---:|
| 4 deterministic | 918.9 | 140.418 | 140.364 / 140.466 | 334–339 | 984/984 | 76 |
| 8 deterministic | 676.0 | 190.858 | 190.912 / 190.839 | 437–464 | 984/984 | 75 |
| 4 throughput | 861.0 | 149.846 | 148.739 / 150.136 | 284–339 | 687/984 | 74 |
| 8 throughput | 631.0 | 204.478 | 204.355 / 204.493 | 352–375 | 942/984 | 76 |

Average rates changed by less than 1% from the first quarter to the
last on each server. The largest change in median available system
memory was 24 MiB. Each server then handled 480 stress requests
and confirmed all 133 requested live aborts.

The first four-slot throughput pass was unusual. Its complete digest
never repeated, while another digest appeared in 35 of the 42 passes.
There were four distinct whole-pass digests at four slots and two at
eight. Both deterministic configurations had one each. Stable rates
and successful serial checks alone cannot demonstrate identical
concurrent output.
[All passes and telemetry](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

### Tendem at eight clients

The packaged eight-slot server completed 28 passes of 72 requests
in 939.2 s. Its 258,048 tokens averaged **274.75 tok/s**, with
272.18–275.26 tok/s per pass and p95 TTFT of 386–401 ms. The first
seven passes averaged 274.91 tok/s and the last seven 274.60 tok/s.
The median GPU temperature rose from 76 to 82 °C across those windows
with a maximum sample of 83 °C. Median available system memory was
85,651 and 85,662 MiB respectively.

Of the 1,944 requests after the first pass, 1,857 reproduced the
first output IDs. Six passes changed at least one reply. All 12
single-client probes matched before and after. A subsequent stress
run completed 480 requests with zero client errors, observed 104
abort responses for 107 delayed aborts and returned pool usage to the
pre-test value. These counters distinguish repeatability under changing
batch composition from persistent changes to server state.
[Repeated passes and telemetry](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

With tree temperature 1.225, another eight-slot launch served the
same 258,048 tokens in 915.0 s, averaging **282.01 tok/s**. The first
and last seven passes averaged 282.18 and 281.91. The maximum GPU
temperature sample was 85 °C. Median available host memory in the two
windows was 85,617 and 85,636 MiB. Per-pass p95 TTFT ranged from
385 to 431 ms.

The higher rate came with 1,789/1,944 identical replies and nine
passes with differences against the first pass. All 12 single-client
probes matched. A subsequent 480-request test confirmed all 127 live
aborts with zero client errors and returned pool usage to its initial
value. The 1.225 setting remains an explicit benchmark option.
Compare the paired starts in the
[temperature experiment](#temperature-at-six-and-eight-clients)
to separate that choice from variation between longer runs.

The eight-slot deterministic launcher with unchunked prefill and
32,768 KV positions served 2,016 requests in 973.6 s at **265.04
tok/s**. The first and last seven passes averaged 265.03 and
264.98 tok/s. The per-pass p95 TTFT ranged from 438 to 449 ms.
We observed a maximum GPU temperature of 88 °C and minimum available
system memory of 86,619 MiB. All 1,944 replies after the first pass
and all 12 serial probes repeated exactly. The 480-request stress
run after that confirmed 127 of 127 live aborts without errors.
[Per-pass rates and telemetry](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

### Sustained Tendem runs with the final commands

Each of four new servers ran 28 passes of the same 72 prompts,
for 258,048 output tokens per server. The deterministic command
used 17 prefill sizes and a fixed tree. Throughput used 4,160 KV
positions per slot. Only the eight-slot throughput command changed
tree size by batch. The first and last rates use seven passes each.
The memory columns give median available host memory in the same
two windows.

| Slots and launch | Seconds | tok/s | First / last tok/s | Per-pass p95 TTFT ms | Equal to pass one | First / last MiB | Peak sampled GPU °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4, deterministic | 1,459.0 | 176.87 | 176.98 / 176.78 | 363.52–372.06 | 1,944/1,944 | 89,126 / 89,294 | 85 |
| 4, throughput | 1,457.1 | 177.10 | 177.10 / 177.12 | 365.05–370.25 | 1,944/1,944 | 88,375 / 88,416 | 85 |
| 8, deterministic | 974.7 | 264.75 | 264.72 / 264.83 | 438.70–450.08 | 1,944/1,944 | 86,284 / 86,416 | 91 |
| 8, throughput | 943.6 | 273.47 | 273.37 / 273.51 | 387.15–409.33 | 1,880/1,944 | 85,536 / 85,528 | 88 |

The four-slot rates were within 0.2% of each other. The eight-slot
throughput command gained 3.3% over deterministic. In four passes
the same 16 prompts differed from pass one. Those passes took
1,596 verifications and the others took 1,583. These counts alone
do not identify the cause. Repeating one arrival pattern also
does not establish [agreement with C1](#tendem-throughput-with-the-enlarged-kv-pool).

All 48 single-client probes matched after the loops. The servers
reported zero retractions. Each subsequent 480-request stress test
confirmed all 127 live aborts without client errors.
[Results under `tpfFinalRun`](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)
· [Stress checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Sustained Tendem generation with the mixed command

The [mixed command](#tendem-with-a-fixed-chain) also served 28
passes of the same 72 greedy streams per slot count. No sampled
requests ran during these passes. This measures the width-eight
chain when the mixed selector has no work. Its serial reference
differs from the tree's.

| Slots | Seconds | tok/s | First / last seven passes tok/s | Per-pass p95 TTFT ms | Equal to pass one | First / last available MiB | Peak sampled GPU °C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,825.3 | 141.37 | 141.43 / 141.34 | 344.24–348.77 | 1,944/1,944 | 90,310 / 90,419 | 87 |
| 8 | 1,154.8 | 223.45 | 223.49 / 223.39 | 381.40–390.81 | 1,944/1,944 | 88,456 / 88,622 | 84 |

Each server produced 258,048 tokens with 4.382 tokens per
request verification. Both reproduced all 12 serial checks.
The separate 480-request stress tests observed all 127 selected
aborts on each server. Both subsequent mixed checks passed.
[Pass and telemetry records](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)
· [Stress checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Over one million tokens per Tendem command

One more eight-slot server per profile ran 112 passes with
the 72 prompts and 128 greedy tokens per request. Each command
served **1,032,192 output tokens**. All three used the same
wheel at `fea2200` and the client at `1823041`. The latter saves
verification counts in prompt order. No sampled peers entered
these loops, including the one on the mixed server. The two
deterministic commands ran with `--require-exact`. That flag
checks IDs. We compared the counts separately.

The table reports pooled rates and the first and last 28 passes.
The TTFT column gives the largest per-pass p95. The match column
requires both the complete sequence and the verification count
to agree with pass one **on that server**. Temperature ranges
come from samples about ten seconds apart.
[Results for `tPeakdet`, `tPeakmix` and `tPeakfast`](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

| Profile | Minutes | tok/s | First → last tok/s | Max p95 TTFT ms | Both match | GPU °C |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic tree | 64.98 | 264.75 | 264.72 → 264.78 | 451 | 7,992/7,992 | 80–94 |
| Mixed chain | 76.99 | 223.46 | 223.43 → 223.45 | 385 | 7,992/7,992 | 77–90 |
| Throughput tree | 62.71 | 274.31 | 274.16 → 274.30 | 410 | 7,785/7,992 | 77–89 |

The deterministic tree took 1,394 verifications per pass and
the mixed chain took 2,103. Both reproduced every greedy reply.
The throughput tree had 14 passes with changes. In **66 of 207**
changed replies the verification count stayed the same. This
is why the client records both signals. The following groups
share a digest of the ordered output sequences. They include
pass one.

| Passes | Replies changed per pass | Verification counts changed per pass | Total verifications per pass | Pooled tok/s |
|---:|---:|---:|---:|---:|
| 98 | 0 | 0 | 1,583 | 274.39 |
| 9 | 16 | 10 | 1,596 | 274.47 |
| 4 | 11 | 9 | 1,592 | 271.53 |
| 1 | 19 | 15 | 1,579 | 276.73 |

No requests were retracted and all 36 serial probes matched.
Median sampled GPU utilization was 98% for each run. From the
first quarter to the last, median available host memory fell
by 144, 60 and 98.5 MiB respectively. The measurement includes
reclaimable cache. A single run per profile cannot establish
a memory trend.

Each server then ran 480 stress requests with 12 workers.
All **381/381** selected aborts were observed. Scheduler usage
returned to its starting values. All 12 reference replies on each
server matched in two passes before stress and one after. The subsequent short mixed tests
had no errors and matched the greedy reference 24/24 times.
For larger mixed batches see the
[sampled-peer test](#tendem-with-sampled-peers).

### Sustained Qwen4 runs with smaller BF16 tiles

We repeated the deterministic width-four and width-eight
comparisons on eight servers with the runtime at `fea2200` and
the sustained client at `1823041`. Each pass used the same
24 prompts at full occupancy. Each four-slot start served 32
passes and each eight-slot start served 48. The total was
**983,040 output tokens in 95.62 minutes** of timed streaming.
At both slot counts, the enabled server ran first for width
eight and the control ran first for width four. This gives one pair per setting.
The [earlier four-pair study](#qwen4-with-smaller-bf16-tiles)
measured shorter runs across restarts.

The second column compares pooled tok/s with the original
tiles and with `AX_THOR_BF16_TILES=1`. The next two rate
columns compare the first and last quarters **within** each
run. The last column counts comparisons between the two
servers at matching pass and prompt positions. Each match
requires the same output IDs and request verification count.

| Slots / width | Off → on tok/s | Change | Off, first → last tok/s | On, first → last tok/s | Both match |
|---|---:|---:|---:|---:|---:|
| 4 / 4 | 139.13 → 145.56 | +4.62% | 139.11 → 139.12 | 145.58 → 145.52 | 768/768 |
| 4 / 8 | 140.34 → 145.51 | +3.68% | 140.52 → 140.27 | 145.50 → 145.48 | 768/768 |
| 8 / 4 | 200.76 → 206.44 | +2.83% | 200.71 → 200.73 | 206.31 → 206.71 | 1,152/1,152 |
| 8 / 8 | 191.29 → 194.21 | +1.53% | 191.18 → 191.25 | 194.27 → 194.18 | 1,152/1,152 |

All 320 passes returned the same ordered digest of the 24
replies. Every width-four pass took 1,106 request verifications,
every width-eight pass 876. The per-prompt counts were constant
at each width. All **7,488/7,488** comparisons to each server's
own first pass matched on both measures. The 96 serial checks
also passed. Median sampled GPU utilization was 98% on every
run. Peak sampled temperatures ranged from 68 to 76 °C.
The largest drop in median available host memory from the
first quarter to the last was 30 MiB.

At eight slots and width four, the median of the per-pass p95
times to first token moved from 447.55 to 445.62 ms. The
enabled server exceeded the largest control p95 of 457.43 ms
on passes 2, 19 and 35, at 458.68, 488.34 and 489.02 ms.
The original client retained only the percentiles. With
24 requests, two slow calls can move that p95. We repeated
this comparison with individual timestamps.

After each loop we used 12 workers to send 480 stress requests,
then four rounds of mixed requests. The servers confirmed
**1,064/1,064** first-chunk aborts. The usage counters returned
to their initial values. No requests were retracted. All 64
greedy replies in the short mixed checks matched their isolated
references. The larger [mixed-batch experiment](#greedy-replies-in-a-mixed-batch)
found cases these checks miss.
[Passes and verification counts under `qPeak`](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)
· [Stress checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### First-token latency at eight clients

To investigate the two passes over 488 ms, we repeated width
four in off, on, on, off order on the same Thor. Each of four
fresh starts ran 48 passes of 24 requests, with telemetry and
`--require-exact`. The client at `43836ed` records worker start
times, first-token and completion times, and the size of the
first nonempty token chunk in prompt order. All 4,608 streams
started with one token. Every output digest and every request
verification count agreed with the original control. No requests
were retracted.

TTFT and wall percentiles pool the 1,152 individual requests
per start. The next-to-last column counts **passes** whose p95
exceeded the initial control maximum of 457.43 ms. The previous
column counts **individual requests** over 470 ms.
[Decision rules](../../docs/decisions/2026-12-17-thor-nvfp4.md#rechecking-first-token-latency-at-eight-clients)
· [Per-request data under `qTileTail`](../../docs/reports/data/2026-12-17-thor-nvfp4/sustained.json)

| Start / tiles | tok/s | TTFT p50 ms | p95 ms | p99 ms | Max ms | Calls >470 ms | Passes >457.43 ms | Wall p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / off | 199.96 | 293.28 | 451.95 | 459.53 | 461.41 | 0 | 3 | 6.33 |
| 1 / on | 206.52 | 284.20 | 450.64 | 455.90 | 461.51 | 0 | 1 | 6.14 |
| 2 / on | 206.30 | 283.59 | 455.17 | 458.09 | 469.95 | 0 | 3 | 6.15 |
| 3 / off | 199.84 | 291.44 | 452.99 | 459.37 | 472.26 | 4 | 6 | 6.34 |

With the smaller tiles, throughput rose 3.28% and 3.23% in
the two adjacent pairs. The p95 completion time fell about
190 ms in each. The TTFT p95 changed by **−1.31 ms and +2.18 ms**
and p99 by −3.63 and −1.28 ms, using unrounded observations.
Taking each prompt's median across 48 passes, then the median
of the 24 changes, gave −5.57 ms and −4.30 ms. All prompt
medians fell in the first pair. In the second pair, positions
12 and 13 increased by 8.65 and 8.74 ms. Positions start at
zero within the 24 measured prompts.

The longest waits were concentrated in the first eight calls.
Across all four starts, no refill waited more than 354 ms for
the first token. We also read the scheduler's prefill batches,
checking the 1,616 input tokens of the first eight requests
and the 3,232 tokens of the remaining 16 on every pass. All
four calls above 470 ms came from positions 4–7 on pass 11
of the last start. On pass 11 of **both** starts in this pair,
the scheduler admitted four requests with 336 tokens, then
four with 1,280. The p95 was 469.68 ms on and 471.88 ms off.
In 139 of the 192 passes the initial split was one request
with 32 tokens, then seven with 1,584.

The earlier p95s of 488.34 and 489.02 ms occurred with
different splits, 32 + 1,584 and 272 + 1,344. These observations
do not identify a single cause. None of the predeclared risk
criteria triggered in the repeat. With just two new starts per
setting, we would use this option for its measured throughput
gain and check the latency distribution on the intended traffic.

## Numerical checks

We used the 64 GSM8K and 24 Python output-tracing questions in the
[existing Thor evaluation](../sglang_v1_tree_quality_thor_2026-12-14/REPORT.md),
in their original order. No generated code ran. We used the same
request for a final line with `####` and a numeric answer, rendered
with the target's chat template and thinking disabled. Each request
group contained four or eight prompts in a single `/generate` call.
Greedy generation used normal EOS stopping and seed 42. These runs do not
contribute to the throughput results.

The numeric parser checks the last marked number, then an answer
label or a final standalone number if the marker is missing. Strict
scoring requires exactly one marker and the correct number on the
last line. A cap hit and a correct parsed answer are independent.
These are repeated observations on the same 88 questions. The set
is too small to establish general model quality.

The initial limit of 384 tokens cut off all 24 Python traces on the
Tendem 32-node control, plus seven GSM8K responses. We therefore
repeated all 88 questions on the main configurations at 1,536 tokens.
This leaves room for the longest rendered prompt on the 1,792-token
Qwen4 server. We keep the two budgets separate. Output agreement
compares the entire ID sequence, including any reasoning text.
[384-token results](../../docs/reports/data/2026-12-17-thor-nvfp4/answers.json)
· [1,536-token results](../../docs/reports/data/2026-12-17-thor-nvfp4/answers-extended.json)

### At 384 tokens

The first row for each model defines the output reference. All groups
had four prompts. The settings are the same as the eight-token screen.
The first and second scores count correct numeric and strict answers
respectively. Each column counts out of 88.

| Configuration | Numeric / strict | Limit hits | Same IDs as reference |
|---|---:|---:|---:|
| Qwen4, original stable HC, width 4 | 85 / 84 | 2 | 88 |
| Width 4 | 85 / 84 | 2 | 88 |
| Width 6 | 84 / 83 | 2 | 26 |
| Width 8 | 84 / 84 | 2 | 25 |
| Width 4 with subset | 85 / 84 | 2 | 87 |
| Width 6 with subset | 84 / 83 | 2 | 26 |
| Width 8 with subset | 84 / 83 | 2 | 25 |
| Original native HC, width 4 | 83 / 82 | 2 | 22 |
| Tendem, matched 32 nodes | 56 / 56 | 31 | 88 |
| 32 nodes with fused build | 56 / 56 | 31 | 88 |
| 16 nodes from batch 2 | 57 / 57 | 29 | 18 |
| 32 nodes, temperature 1.225 | 57 / 57 | 31 | 12 |
| Original minimal launch | 59 / 59 | 28 | 5 |

The Qwen4 width-six and width-eight runs each gained one answer and
lost two compared with width four. Changing the draft vocabulary
at the same width left the numeric score unchanged in this sample.
The truncated Tendem results are heavily affected by the token budget.

### At 1,536 tokens

The Qwen4 head comparison used the throughput configuration with a
Triton drafter, stable HC, short-context QSA and prefill graphs up
to 256. The server slot count matched the request group size for
these runs. Every score below uses the same 88 prompts. Full and
subset refer to the draft head. The target retains its full head.

| Group | Width | GSM8K / 64 | Python / 24 | Numeric / 88 | Strict full / subset | Limit hits full / subset | Same IDs across heads |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 62 | 24 | 86 | 85 / 85 | 1 / 1 | 87/88 |
| 4 | 6 | 63 | 23 | 86 | 84 / 85 | 0 / 0 | 84/88 |
| 4 | 8 | 62 | 23 | 85 | 84 / 85 | 1 / 1 | 85/88 |
| 8 | 4 | 63 | 24 | 87 | 87 / 87 | 0 / 0 | 88/88 |

Neither head changed which questions passed the numeric check in
any of these four comparisons. Switching from width four to six
at group size four gained one math answer and lost one tracing
answer. The group-of-eight test also changed the slot count,
token budget and admission policy. Its higher score does not
establish a quality advantage from batching. At width eight with
eight slots, the subset also scored 87/88 on both metrics.

For comparison, the four-slot Qwen4 reference with FlashInfer draft
attention, stable HC, native QSA and width four scored 86/88 numeric
and 85/88 strict. With FlashInfer draft attention and the subset,
widths four, six and eight scored 86, 85 and 85 numeric respectively.
Six deterministic runs produced the same 88 sequences and scored
86 on both metrics, with zero cap hits. The two misses on each run
were `math-0406` and `math-0119`. With four slots we tested FlashInfer
draft attention at widths four and eight, and Triton at widths six
and eight. With eight slots we tested Triton at widths four and eight.

| Tendem setup | Group | Numeric / strict | Limit hits | Same IDs as four-slot 32-node control |
|---|---:|---:|---:|---:|
| Original minimal launch | 4 | 85 / 85 | 2 | 5/88 |
| Original 32-node control | 4 | 84 / 84 | 2 | 88/88 |
| Throughput launcher | 4 | 84 / 84 | 2 | 88/88 |
| Throughput launcher at 1.225 | 4 | 85 / 85 | 1 | 12/88 |
| Original minimal launch | 8 | 84 / 84 | 2 | 7/88 |
| Throughput launcher | 8 | 84 / 84 | 2 | 14/88 |
| Throughput launcher at 1.225 | 8 | 84 / 84 | 2 | 14/88 |

Every Tendem configuration in the table answered all 24 tracing
questions correctly at this budget. The throughput launcher missed
one math item solved by the four-slot minimal launch. At eight slots
the minimal and throughput configurations exchanged one math success
and one failure. A shared numeric total can conceal changes to both
the content and the set of mistakes.
[Per-run scores, misses, lengths and digests](../../docs/reports/data/2026-12-17-thor-nvfp4/answers-extended.json)


### Target-only answers

On Thor-01, the two target-only runs and all six deterministic
DFlash2 configurations produced the same 88 complete token sequences
at a cap of 1,536. This includes groups of four and eight. Both
strict and permissive scores were 62/64 for GSM8K and 24/24 for
Python tracing. All finished within the cap. The two misses were
`math-0406` and `math-0119`. With the eight-slot throughput settings
at width four, 12/88 complete sequences and 87/88 parsed answers
matched the target alone. That launch scored 87/88. One additional
correct result on this sample does not establish a quality gain.

On Thor-02, the target alone reproduced all 88 sequences when the
group and slot counts went from four to eight. It scored 61/64 on
GSM8K and 24/24 on Python tracing. At each group size the throughput
launcher agreed with 86 of the 88 parsed numbers, but only 6/88
complete output sequences at four and 3/88 at eight. It scored
60/64 and 24/24 respectively.

The one-answer difference came from `math-1119`. All four runs
reached the 1,536-token cap on that prompt. The target-only output
contained a labeled answer that the numeric parser accepted, without
the required final line. Both throughput runs ended without a
parseable answer. The stricter score was 84/88 for all four runs,
with the same four misses. The two deterministic unchunked Tendem
launches also scored 84/88, matched one another on 88/88 sequences
and matched target-only on 12/88 complete sequences and 86/88
parsed numbers. This distinction matters when budgeting output
length or using a programmatic parser.
[Per-configuration comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/answers-extended.json)


## Time to finish 88 questions

The preceding scores use untimed evaluations. Here we time complete
passes over the same 88 prompts. Generation stops at EOS or 1,536
output tokens, with no prefix cache. Each host tests the deterministic
target alone, deterministic speculation, the throughput profile and
then those three launches in reverse. We alternate the order of the two
submission patterns on successive cold starts. All requests are greedy.

* **Fixed groups** send a list of four or eight prompts to `/generate`
  in a single non-streaming POST and wait for the last reply before
  sending the next group. RPC latency measures an entire group.
* **Refill** uses one non-streaming request per question and four or
  eight workers. Each worker submits the next question when its previous
  one finishes. RPC latency measures a single question here.

Each pattern gets a 64-token warmup on its first group and an idle
check outside the timer. The total time includes requesting, reading,
hashing and scoring. Seconds are the mean of two complete passes.
Rates pool both passes, and per-question p95 pools the 176 refill
requests using nearest rank. Compare requests per minute together with
the output lengths and exact matches. A shorter answer can finish sooner
without a faster decoder.

The [public client](../../benchmarks/sglang/README.md#normal-eos-and-numerical-answers-on-thor)
uses the same rendering and timing protocol as the initial Qwen4
runs. The local input file from the December 14 evaluation has
SHA-256 `c2a8084f31d67c24fcf0ce7f1b4176160e70a3d9f129333af838a4206722fda0`.
The tokenizer depends on the target. We check the input-ID digest
against the earlier evaluation separately on each host.

### Qwen4 with normal EOS

The deterministic DFlash2 servers use Triton draft attention, full
vocabulary, the optional mixed selector and width eight at four slots
or four at eight. All-greedy batches take the native path. The throughput
settings use widths six and four respectively.

| Slots and launch | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s | Refill IDs equal to target | Refill strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4, target alone | 233.18 | 144.49 | 36.54 | 91.25 | 15.28 | 176/176 | 172/176 |
| 4, deterministic DFlash2 | 80.57 | 60.32 | 87.54 | 218.59 | 5.93 | 176/176 | 172/176 |
| 4, throughput | 72.96 | 59.73 | 88.40 | 213.45 | 5.62 | 28/176 | 170/176 |
| 8, target alone | 157.84 | 93.06 | 56.74 | 141.68 | 18.51 | 176/176 | 172/176 |
| 8, deterministic DFlash2 | 74.27 | 53.00 | 99.62 | 248.76 | 10.23 | 176/176 | 172/176 |
| 8, throughput | 51.17 | 46.30 | 114.04 | 264.23 | 9.11 | 30/176 | 174/176 |

All 704 deterministic DFlash2 replies across the two slot counts,
submission patterns and starts matched the target alone token for
token. Both generated 13,185 tokens per pass and missed the same
two questions. This gives a **2.40×** rate at four slots and
**1.76×** at eight with refill, relative to the respective target
alone. Four slots have lower individual p95 despite taking longer to
process the set.

The eight-slot throughput run completed the refill set 6.70 s
sooner than width-four deterministic speculation. It generated 12,234 tokens
per pass. At four slots the roughly 0.6 s mean difference is smaller
than the 2.91 s spread between throughput runs. With fixed groups
the throughput launches matched the target on 32/176 and 24/176
sequences at four and eight slots. None of these 12 launches hit the output cap.
[Timings, output lengths, score counts and digests](../../docs/reports/data/2026-12-17-thor-nvfp4/ordinary-latency.json)

### Deterministic draft width with normal EOS

We kept Triton draft attention, the full vocabulary and deterministic
inference. The mixed selector was off. All requests were greedy. Each
slot count ran widths 8, 4, 6, 6, 4 and 8, then 5, 7, 7 and 5 on fresh
servers. We reversed the submission order on the second start at
each width. We used the
same prompt IDs, cap, scoring and timing boundaries as above.

| Slots | Width | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 104.16 | 73.83 | 71.52 | 178.58 | 7.23 |
| 4 | 5 | 93.39 | 67.81 | 77.87 | 194.44 | 6.87 |
| 4 | 6 | 87.48 | 63.91 | 82.61 | 206.29 | 6.42 |
| 4 | 7 | 82.55 | 61.28 | 86.16 | 215.16 | 6.13 |
| 4 | 8 | 80.27 | 60.29 | 87.58 | 218.69 | 5.93 |
| 8 | 4 | 74.24 | 52.91 | 99.79 | 249.18 | 10.22 |
| 8 | 5 | 67.87 | 49.49 | 106.69 | 266.43 | 9.53 |
| 8 | 6 | 63.91 | 47.09 | 112.12 | 279.99 | 9.09 |
| 8 | 7 | 61.15 | 45.37 | 116.37 | 290.59 | 8.66 |
| 8 | 8 | 60.37 | 45.16 | 116.91 | 291.94 | 8.48 |

All 3,520 responses matched the deterministic target alone. Each
pass had 86 strict successes, zero caps and 13,185 output tokens.
Increasing the width from four to eight reduced verification rounds
from 3,727 through 3,161, 2,799 and 2,530 to 2,362 per pass. At eight
slots, width seven finished within 0.5% of width eight with refill.
The two width-eight
refill runs took 45.189 and 45.138 s, compared with 52.868 and
52.957 s at width four. That gives 17.2% more questions per minute
at the same answer lengths. Width eight achieved **2.40×** the
target-only refill rate at four slots and **2.06×** at eight.
The target-only timing comes from the earlier paired launches.

For this reason the deterministic shortcut retains width eight.
The [short streaming benchmark](#eight-slot-deterministic-inference)
favors width four at C8. Keep the slot count fixed and time both
widths with the application's stopping rule.
[Timings and verification counts](../../docs/reports/data/2026-12-17-thor-nvfp4/ordinary-latency.json)

### Throughput draft width with normal EOS

We used the throughput settings and changed just the draft width.
Each slot count ran 4, 5, 6, 6, 5, 4, followed by 8, 7, 7, 8.
Each launch confirmed the non-atomic HC, short-context QSA, 148,736-row
draft option, Triton draft attention and four prefill graphs. As in the
deterministic comparison, every width ran with both submission orders.

All 20 pairs of passes at the same slot count, width and submission
pattern produced the same output IDs across the two starts. The last
three columns therefore show **one** 88-question refill pass. Submission
pattern and width can both affect the result. For example, at four slots
and width seven the strict score was 83/88 for fixed groups and 87/88
for refill.

| Slots | Width | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s | Refill tokens | Equal to target | Strict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 88.12 | 72.84 | 72.49 | 182.56 | 6.39 | 13,297 | 14/88 | 84/88 |
| 4 | 5 | 76.13 | 56.03 | 94.23 | 216.08 | 5.71 | 12,107 | 12/88 | 85/88 |
| 4 | 6 | 73.06 | 61.26 | 86.19 | 209.69 | 5.62 | 12,846 | 14/88 | 85/88 |
| 4 | 7 | 68.46 | 51.27 | 102.98 | 231.61 | 5.12 | 11,875 | 15/88 | 87/88 |
| 4 | 8 | 73.44 | 50.00 | 105.59 | 237.29 | 5.07 | 11,865 | 14/88 | 85/88 |
| 8 | 4 | 50.99 | 46.14 | 114.43 | 265.15 | 9.06 | 12,234 | 15/88 | 87/88 |
| 8 | 5 | 45.15 | 40.29 | 131.04 | 291.40 | 7.85 | 11,741 | 12/88 | 85/88 |
| 8 | 6 | 43.60 | 48.80 | 108.19 | 258.04 | 8.82 | 12,593 | 11/88 | 84/88 |
| 8 | 7 | 55.49 | 44.32 | 119.13 | 277.68 | 8.22 | 12,307 | 11/88 | 86/88 |
| 8 | 8 | 41.99 | 37.45 | 141.00 | 309.97 | 8.51 | 11,607 | 11/88 | 87/88 |

With eight clients refilling, width eight completed **23.2% more
questions per minute** than width four. It generated 5.1% fewer tokens
and raised the output rate by 16.9%. Both missed only `math-0119`,
but just 11/88 complete width-eight replies matched the deterministic
target alone. The two width-eight runs took 37.466 and 37.425 seconds.
Width five had the lowest refill p95 at eight clients.

At four slots, width eight completed 22.5% more questions per minute
than width six with refill. Width seven led with fixed groups. The
same question, `math-0119`, reached the 1,536-token limit in eight
of the 3,520 responses. This happened on both starts for four slots
at width four with either submission pattern, for four slots at
width eight with fixed groups, and for eight slots at width seven
with fixed groups.

For a workload like this one, try
`bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8 --width 8`.
The [short streaming results](#choosing-a-width-for-the-throughput-shortcut)
are the reason to keep the existing width when the argument is omitted.
An 88-question sample with short numerical answers gives little evidence
about general quality.
[Per-start results and score counts](../../docs/reports/data/2026-12-17-thor-nvfp4/ordinary-latency.json)

### Running the Qwen4 width argument

We reran the public shell command on the installed wheel, first at
the default, twice with `--width 8` and again at the default. The
second explicit launch inherited conflicting sweep settings for
draft attention, slot count, prefill, QSA, HC and draft vocabulary.
Both launches resolved to the same width-eight server and output
digests for the complete questions. The four-slot command without
arguments and the eight-slot shortcut still selected six and four.

After each 88-question timing, the same server streamed the 24-prompt
holdout at 128 output tokens, reversing the order of C1 and full
load on the second start. The p95 column gives the two **full-load
streaming** measurements. The strict counts combine both refill
passes. The last column compares the two refill starts to one another.

| Slots | Width | Fixed s | Refill s | Refill tok/s | Stream C1 / full tok/s | Stream p95 TTFT ms | Refill strict | Same IDs on restart |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Default 6 | 72.98 | 61.32 | 209.48 | 77.95 / 150.06 | 299, 339 | 170/176 | 88/88 |
| 4 | Explicit 8 | 73.30 | 49.81 | 238.21 | 78.29 / 140.54 | 304, 321 | 170/176 | 88/88 |
| 8 | Default 4 | 51.05 | 46.73 | 262.44 | 71.16 / 204.84 | 370, 384 | 171/176 | 52/88 |
| 8 | Explicit 8 | 41.95 | 37.32 | 311.00 | 78.33 / 193.41 | 429, 424 | 174/176 | 88/88 |

At eight slots width eight processed 25.2% more questions per
minute with refill, but the full-load short streams lost 5.6%
throughput. The width-eight refill times were 37.279 and 37.364 s.
The two default eight-slot refill passes scored 84/88 and 87/88.
The latter reproduced the earlier sweep's output. Both explicit
eight-slot refill runs matched the earlier width-eight sweep and
therefore only 11/88 target-only sequences. All fixed groups matched
their corresponding sweep output. On the short full-load streams,
the four-slot width-eight run matched 11/24 on restart. The other
three configurations each matched 24/24.

With explicit width eight, both slot counts also completed 240 stress
requests and confirmed 68 live aborts **each**. Two more launches
ran the ten context tests. They filled all eight exact-limit bursts
between them, with zero retractions and successful sentinel and stop
checks. Concurrent groups took 39.46 s at four slots and 73.61 s
at eight, with 64/80 and 135/160 replies equal to serial generation.
[Command arguments, holdout checks, context tests and refill timings](../../docs/reports/data/2026-12-17-thor-nvfp4/width-command.json)

### Tendem with normal EOS

The target-only control ran with deterministic inference, Triton
attention, unchunked prefill, 32-bit Mamba state and 4,096 KV
positions per slot. The deterministic tree here used **13 prefill
sizes**, 64-token pages and 1,024-token chunks. The throughput
command used one-token pages and 512-token chunks. The eight-slot
servers all reported a minimum free slot delay of one. The
[server settings and output digests](../../docs/reports/data/2026-12-17-thor-nvfp4/ordinary-latency.json)
identify both starts. As on Qwen4 the two submission orders and
three configurations were reversed halfway through.

| Slots and launch | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s | Refill IDs equal to target | Refill strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4, target alone | 990.12 | 593.23 | 8.90 | 49.01 | 54.03 | 176/176 | 168/176 |
| 4, deterministic tree | 159.51 | 108.74 | 48.56 | 278.30 | 9.08 | 24/176 | 168/176 |
| 4, throughput | 153.13 | 111.04 | 47.55 | 280.10 | 9.05 | 14/176 | 166/176 |
| 8, target alone | 630.59 | 337.70 | 15.63 | 86.10 | 57.82 | 176/176 | 168/176 |
| 8, deterministic tree | 115.71 | 74.56 | 70.82 | 405.87 | 12.10 | 24/176 | 168/176 |
| 8, throughput | 100.25 | 67.49 | 78.23 | 436.26 | 10.42 | 8/176 | 170/176 |

The deterministic tree completed the refill pass **5.46×** as
fast as the target alone at four slots and **4.53×** at eight.
It produced 30,261 tokens per pass compared with the target's
29,077. The gains compare whole serving configurations. Every
one of the 704 deterministic tree outputs across starts, protocols
and slot counts matched the corresponding earlier unchunked tree
reply. Only 12 of the 88 full sequences per pass matched the target
alone despite the same strict score.

The target hit the cap on `math-1119` every pass. The deterministic
tree also hit it on `math-0119`. Throughput runs hit the cap twice
per pass. With eight slots the throughput command finished the refill
set in 67.49 s, averaging 29,444.5 tokens and 85 strict successes.
The two starts agreed on 79/88 refill sequences. With four slots
that configuration generated 31,104 tokens per pass. Its slightly
higher token rate than the deterministic tree still yielded fewer
questions per minute. These scores use a single question set and
the [same 1,536-token cap](#at-1536-tokens) as the earlier tests.

### Tendem with 17 prefill sizes and normal EOS

We repeated both protocols with the current
[`deterministic` launcher](#repeating-the-holdout-with-the-17-prefill-sizes)
at eight, four, four and eight slots. The last column compares the
refill times to the earlier target-only control at the same slot count.

| Slots | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s | Refill speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 159.20 | 108.58 | 48.63 | 278.71 | 9.07 | 5.46× |
| 8 | 115.96 | 74.57 | 70.81 | 405.80 | 12.11 | 4.53× |

All 704 outputs matched both the 13-size and unchunked tree runs.
Each pass again scored 84/88 strict, with two capped outputs and
only 12/88 sequences identical to the target alone. The extra sizes
made less than 0.2% difference to these refill times. Their benefit
is [first-token latency with short prefill fragments](#prefill-graphs-for-short-final-chunks).
[Timing, settings and sequence comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-complete.json)

### Tendem with the mixed command and normal EOS

We repeated the same greedy test on the width-eight DFlash2 chain
used by [the mixed command](#tendem-with-a-fixed-chain). Each
launch ran both arrival patterns. The slot order was eight, four,
four, eight, and the second launch per slot count reversed the
order of the two arrival patterns. No sampled requests ran during
these timings. The speedup compares continuous refill with the
earlier target-only control.

| Slots | Fixed s | Refill s | Refill questions/min | Refill tok/s | Refill p95 s | Refill speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 236.21 | 150.72 | 35.03 | 200.46 | 13.12 | 3.94× |
| 8 | 167.77 | 96.99 | 54.44 | 311.53 | 16.61 | 3.48× |

Each of the eight passes produced the same 88 sequences with
30,214 output tokens. Each scored 84/88 strict and reached the
cap twice. Only 16/88 complete sequences matched the deterministic
tree and 8/88 matched the target alone. For greedy traffic the
17-size tree finished earlier, by 42.14 s at four clients and
22.42 s at eight with continuous refill. Choose the mixed command
when [greedy consistency with sampling](#comparing-the-installed-chain-with-and-without-the-selector)
is worth the slower greedy rate and the change of reference.

The four launches also ran the ten [capacity tests](#testing-live-kv-capacity)
at 4,096 positions per request and 4,608 per slot. All 480
concurrent outputs matched their own serial controls. All 16
required bursts met the scheduler occupancy check, and no requests
were retracted. The mean elapsed time for the 20 concurrent groups
was 138.45 s at four slots and 246.32 s at eight.
[Answers and capacity checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-mixed-answers.json)

### Repeating complete answers after cancellations and mixed traffic

The [answer client and comparison tool](../../benchmarks/sglang/README.md#normal-eos-and-numerical-answers-on-thor)
at `6d81a70` use independent digests for the rendered prompt IDs
and the ordered numerical answers. On each server we timed both
submission modes on the 88 questions, sent 480 stress requests
and ran four rounds of mixed requests. Then we repeated both
numerical passes **without restarting the server**, reversing
the submission order. The stress client used 12 workers, seed
42 and a 25% chance of aborting after the first chunk. It
checked 12 serial references twice before stress and once
afterwards.

We used three independent checks. The first compares every
visible ID sequence, length, stop reason and omitted-stop flag.
The other two require equal verification counts for each
request and no lost credit on either grading rule. A changed
answer key fails validation. The command also reports fixed
versus refill differences within a start. When comparing
older runs without answer key digests, omit `--no-score-loss`.
For a target-only control omit `--require-counts`.

```bash
python benchmarks/sglang/compare_thor_answers.py "$WORK/before.json" "$WORK/after.json" \
  --require-exact --require-counts --no-score-loss
```

Each arrow compares wall seconds before and after the intervening
load. A single comparison per command is a repeatability check.
It cannot measure a causal effect on performance.
[Verified pairs under `after_stress`](../../docs/reports/data/2026-12-17-thor-nvfp4/paired-answers.json)

#### Tendem complete answers after load

| Slots | Profile | Fixed s | Refill s | Matching pairs | Aborts seen |
|---:|---|---:|---:|---:|---:|
| 4 | Deterministic tree | 159.01 → 159.04 | 108.76 → 108.69 | 176/176 | 127/127 |
| 4 | Mixed chain | 235.72 → 235.67 | 150.12 → 150.11 | 176/176 | 127/127 |
| 8 | Deterministic tree | 115.92 → 116.00 | 74.50 → 74.55 | 176/176 | 127/127 |
| 8 | Mixed chain | 167.40 → 167.39 | 97.00 → 96.94 | 176/176 | 127/127 |

Both submission methods matched within each start. The two tree
servers agreed with each other on every ID and count. Each tree
pass returned 30,261 tokens in 2,997 verifications. Both mixed
servers also agreed, with 30,214 tokens and 5,005 verifications.
Every pass scored 84/88 strict. In each comparison to the earlier
target-only answers at the same slot count, the tree matched
12/88 complete sequences and the mixed chain matched 8/88.
All 32 short greedy replies in the intervening mixed checks
agreed with their isolated controls.
These short checks do not cover the [larger sampled-peer
workload](#tendem-with-sampled-peers). Neither profile logged
a retraction or failed to restore the original usage counters.

#### Qwen4 complete answers after load

Both optional features were active on these deterministic
servers. We set `AX_THOR_BF16_TILES=1` and
`AX_DFLASH_MIXED_GREEDY=1`, and verified the worker logged
the BF16 launch and the mixed selector at the expected width.

| Slots | Width | Fixed s | Refill s | Matching pairs | Aborts seen |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 97.61 → 97.58 | 70.60 → 70.58 | 176/176 | 133/133 |
| 4 | 8 | 76.51 → 76.75 | 58.31 → 58.35 | 176/176 | 133/133 |
| 8 | 4 | 70.54 → 70.50 | 51.47 → 51.45 | 176/176 | 133/133 |
| 8 | 8 | 58.09 → 58.11 | 44.49 → 44.45 | 176/176 | 133/133 |

Each of the 16 passes returned the same 13,185 tokens and
scored 86/88 strict. All 88 sequences matched the earlier
target-only server at the same slot count. No answer reached
the 1,536-token limit. Each width-four pass took 3,727 request
verifications and each width-eight pass took 2,362. Within
a width, all per-prompt counts agreed across slot counts,
submission methods and stress conditions. All 32 greedy
responses in the mixed checks matched their isolated controls.
There were no retractions and the original usage counters
were restored on every server.

Across the two hosts, all **1,408** before-and-after pairs
matched on IDs, length, stopping behavior, verification count
and both grades. All **1,040** requested aborts were confirmed
during these eight starts. This comparison tests state reuse
within a launch. The much lower Tendem agreement with the
target alone is a separate constraint.

## Qwen4 with 192 multilingual questions and normal EOS

We repeated the [longer and multilingual workload](#transfer-to-longer-and-multilingual-questions)
with normal stopping and a 768-token output cap. It includes code,
statistics and writing tasks in English, Chinese, Spanish and Japanese.
Each of 24 server starts ran one fixed and one refill pass. The
second set of 12 starts reversed the order of the servers and
the two protocols on each. All used seed 42, the 1,792-token
context and 2,048 KV positions per slot.

The number after each profile is its draft width. Times are mean
seconds per 192 questions. All columns after the two times refer
to the refill passes. Caps and target matches count the 384 outputs
across two starts. The last column compares the 192 pairs across
those starts. A target match means the complete returned ID sequence
agreed with the first target-only control.

| Slots and launch | Fixed s | Refill s | Questions/min | tok/s | p95 s | Caps | Target matches | Restart matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4, target alone | 1,338.09 | 1,060.04 | 10.87 | 92.33 | 32.98 | 58 | 384 | 192 |
| 4, deterministic 8 | 716.70 | 620.13 | 18.58 | 157.83 | 20.93 | 58 | 384 | 192 |
| 4, deterministic 6 | 706.59 | 607.96 | 18.95 | 160.99 | 19.83 | 58 | 384 | 192 |
| 4, throughput 6 | 621.92 | 553.48 | 20.81 | 180.53 | 18.29 | 90 | 0 | 192 |
| 4, throughput 5 | 632.49 | 554.47 | 20.78 | 179.03 | 17.92 | 84 | 0 | 11 |
| 4, throughput 8 | 637.43 | 564.24 | 20.42 | 176.83 | 19.05 | 88 | 0 | 182 |
| 8, target alone | 848.48 | 660.55 | 17.44 | 148.18 | 40.93 | 58 | 384 | 192 |
| 8, deterministic 8 | 527.74 | 453.00 | 25.43 | 216.06 | 30.02 | 58 | 384 | 192 |
| 8, deterministic 4 | 521.65 | 447.23 | 25.76 | 218.85 | 27.88 | 58 | 384 | 192 |
| 8, throughput 4 | 469.86 | 415.33 | 27.74 | 238.44 | 26.62 | 80 | 0 | 192 |
| 8, throughput 5 | 468.98 | 403.01 | 28.58 | 244.86 | 25.64 | 72 | 0 | 192 |
| 8, throughput 8 | 483.39 | 429.89 | 26.80 | 232.30 | 28.32 | 82 | 0 | 192 |

The default deterministic width eight sped up the refill pass by
**1.71× at four slots and 1.46× at eight** over the target alone.
All 3,072 deterministic DFlash2 outputs matched the target across
widths, protocols and restarts. Each pass produced 97,877 tokens,
including 29 replies that reached the cap.

The throughput profile generated different sequences on all 4,608
comparisons to the target and reached the cap more often. Fixed
groups reproduced all 192 outputs at each setting. With refill at
four slots and width five, only 11 repeated. All 24 starts had
zero retractions. These questions have no grading key. A difference
in token IDs does not measure answer correctness.

With eight slots, throughput width five took 3.0% less refill time
than width four here. Width eight won the [separate numerical
test](#running-the-qwen4-width-argument) but was slower on these
prompts. Try `thor-throughput 8 --width 5` with representative
inputs and check the outputs before changing the streaming default.
[Regenerate the prompts](#regenerating-the-multilingual-questions)
· [Per-start timings, caps and counts](../../docs/reports/data/2026-12-17-thor-nvfp4/open-questions.json)

## Cancellation and state reuse
The original stress client chooses a token budget of 1, 2, 7, 16, 64,
256 or 512 and sends cancellations after a random delay. A short
request can finish while a cancellation is in flight. In one
eight-slot Tendem run with `AX_CHECK=1`, 37 cancellations were sent
and 36 responses ended with `abort`. This run alone cannot establish
what happened to the other cancellation.

We added a second check. For every request selected for cancellation,
the client asks for 512 tokens with EOS ignored, waits for a nonempty
token chunk, sends an abort by request ID and drains the stream. It
requires cumulative IDs, the abort finish reason and the stream end
marker. Other requests retain their random budgets. Both tests used
12 workers and seed 42. The live check used an abort probability
of 0.7.

| Installed plugin | Requests | Live aborts sent / confirmed | Errors | Pre-stress repeat | Post-stress repeat |
|---|---:|---|---:|---:|---:|
| Qwen4, four slots, width 4, stable HC, short QSA and reduced vocabulary | 240 | 178 / 178 | 0 | 12/12 | 12/12 |
| Tendem, eight slots, automatic node table, fused search, `AX_CHECK=1` | 240 | 167 / 167 | 0 | 12/12 | 12/12 |

Each reference used 64 tokens per prompt with a single active request.
Both servers returned to the same idle measurements for running requests,
KV and recurrent state. The Tendem diagnostic reads the exact prefix
back and checks every row against the CPU reservation, then compares
the device mask with the reference. That synchronization is disabled
for throughput tests. The random-delay run also exercised 28 prompts
from one to 4,016 input tokens and mixed requests.
[Stress client instructions](../../benchmarks/sglang/README.md#cancellation-during-streaming)
· [Checks, counts and output hashes](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Cancellation totals across the experiments

The table includes all recorded stress checks on both hosts,
across development builds and controls. The two high-cancellation
runs above used a probability of 0.7. The other runs used 0.25.
In every run the server returned to the initial idle state. The
last two columns compare an immediate repeat and a post-load
repeat to the first serial reply. We count each full sequence.

| Server | Abort after | Runs | Requests | Aborts sent / confirmed | Pre-load matches | Post-load matches |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 with AX | First chunk | 45 | 15,400 | 4,403 / 4,403 | 540/540 | 540/540 |
| Qwen4 with AX | Delay | 8 | 1,960 | 555 / 555 | 96/96 | 96/96 |
| Tendem with AX | First chunk | 115 | 26,640 | 7,275 / 7,275 | 1,380/1,380 | 1,380/1,380 |
| Tendem with AX | Delay | 8 | 2,200 | 536 / 529 | 96/96 | 96/96 |
| Qwen4 without AX | First chunk | 8 | 1,920 | 544 / 544 | 51/96 | 53/96 |

The first-chunk check observed every requested abort. Some
[unmodified Qwen4 controls](#qwen4-without-the-plugin) failed
the reference check before any cancellations. Their post-load
differences cannot establish damage from cancellation. A delayed
abort can race normal completion. The delay runs have no requirement
that each abort actually interrupt a generation. Compare the sent
and confirmed counts before using them as evidence of cancellation.
[Per-run checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Qwen4 disconnections and live slot reuse

The HTTP disconnect test closed a full set of chat streams after
1, 2, 5 or 8 events. We repeated this cycle four times per launch.
The client polled for idle state. Close-to-idle time includes polling
and has no server-side acknowledgement of each disconnect. All 48
waves returned to zero running requests, waiting requests and used
KV tokens. The eight serial probes on each server still matched.

| Triton draft at width 4 | Chat streams closed | Longest observed wait for idle | Control streams completed |
|---|---:|---:|---:|
| Eight slots, throughput | 128 | 424 ms | 16 |
| Eight slots, deterministic | 128 | 426 ms | 16 |
| Four slots, deterministic | 64 | 427 ms | 8 |

A separate client kept one 512-token request in flight while filling
the other slots. In **direct** waves it immediately submitted
64-token replacements. In **short** waves it first let a set of chats
finish. In **drop** waves it first disconnected those chats. For the
last two cases the client checked that every slot was in use before
releasing the chats. All replacements emitted a token before the long
reply ended. We checked each live output against its own C1 IDs,
including the entire 512-token survivor. Each column covers four waves.

| Server | Direct | Short | Drop | C1 repeat after all waves |
|---|---:|---:|---:|---:|
| Eight slots, throughput | 0/32 | 0/32 | 0/32 | 8/8 |
| Eight slots, deterministic | 32/32 | 32/32 | 32/32 | 8/8 |
| Four slots, deterministic | 16/16 | 16/16 | 16/16 | 4/4 |

The throughput server already changed every live reply in the direct
control. Differences from C1 alone cannot identify a disconnect bug.
Idle token counts measure reclamation visible through `/v1/loads`.
They cannot establish the contents of recurrent state.
[Client and options](../../benchmarks/sglang/check_stream_reuse.py)
· [Per-wave outcomes](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

With two more pairs of deterministic eight-slot servers, we used
sampled chat peers and greedy survivors at draft widths four and
eight. We tested the mixed selector off and on at each width. All
384 measured greedy replies, including 48 long survivors, matched
their C1 outputs even in the controls. The live replacement test
did not reproduce the tied-logit problem exposed by the
[fixed companion groups](#mixed-verification-on-the-installed-server).

### Tendem disconnections and live slot reuse

The same two protocols on Thor-02 used 4,096 KV positions per
slot. The deterministic launches used unchunked prefill. The
throughput disconnection and live replacement runs used separate
servers. The live columns count all complete replies against C1,
including the long survivors.

| Profile | Closed streams | Maximum time to idle | Direct | Short | Drop |
|---|---:|---:|---:|---:|---:|
| Eight slots, throughput | 128 | 590 ms | 4/32 | 7/32 | 3/32 |
| Eight slots, deterministic | 128 | 675 ms | 32/32 | 32/32 | 32/32 |
| Four slots, deterministic | 64 | 588 ms | 16/16 | 16/16 | 16/16 |

Each disconnection run repeated 8/8 serial probes. All replacements
returned their first token while the survivor was still live. The
survivor on the throughput server differed from C1 in all 12 waves,
including the four with immediate replacements. Every server returned
to its initial scheduler counters and repeated all serial replies
after the waves.
[Wave timings and checks](../../docs/reports/data/2026-12-17-thor-nvfp4/checks.json)

### Tendem with sampled peers

The `deterministic` tree repeated greedy-only traffic. **A sampled
request in the same batch changed greedy outputs.** The batched tree
policy requires all requests to be greedy. With even one sampled
peer, the whole batch takes the DFlash chain instead. After the
peer leaves, the remaining greedy requests can switch back to
a tree. Requests for grammars, custom logit processing or log
probabilities can also change the route.

We restarted with eight, four, four and eight slots and the 17
prefill sizes. For fixed batches we measured three greedy requests
per companion and reversed the submission order within each batch
on the second pass. Each cell compares 24 greedy replies of 128
tokens across both orders and both starts with the same server's
C1 reference. The sampled companions used temperature 0.8. Only
the fourth companion type stopped after four tokens.

| Slots | Greedy | Top-k 20, top-p 0.9 | Full distribution | Top-k 20, top-p 0.9 for 4 tokens | Top-k 2 |
|---:|---:|---:|---:|---:|---:|
| 4 | 96/96 | 5/96 | 5/96 | 12/96 | 5/96 |
| 8 | 96/96 | 8/96 | 7/96 | 12/96 | 8/96 |

All four starts used the same serial output digest. Exactly 62 of
768 greedy replies with sampled companions matched C1. This test
does not compare the quality of the sampled text.

We also repeated the live replacement test with sampled chat
streams, alternating which test ran first across restarts. All 16
long, greedy requests with direct greedy replacements matched C1.
None of the 32 that shared a batch with short or disconnected
sampled streams did. All 240 replacements overlapped the long
request and matched C1. Each server returned to zero running and
waiting requests, zero used tokens and the original serial outputs.
The exact-match check correctly failed on all four servers.
The effect occurred even when sampled peers finished normally.
[Fixed and live comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-sampled-peers.json)

### Tendem with a fixed chain

To keep a greedy request on a single verifier as sampled peers
join or leave, use the experimental `mixed` profile. It selects
the native SGLang 1.0.0 DFlash2 chain at width eight, with GDN
replay and deterministic Triton attention. In a mixed batch it
lets the original sampling selector finish, then uses the same
argmax rule as the all-greedy chain for the greedy rows. A fresh
C1 reference is necessary. Only **2/24** of the chain's serial
replies matched the tree, and only **2/24** matched the target
alone. The same tree and target comparison also gave 2/24.

#### Separating route changes from greedy ties

We first used a diagnostic worker on Thor-02 to force a chain
or change the selector independently. All runs used eight slots
and the same 24 measured prompts as the previous section. We
tracked distinct combinations of batch size, route and greedy
flags. The forced chain recorded no tree route in any of 17
combinations. The ordinary policy used the tree in eight of 17.
The table counts **complete greedy outputs matching each
server's own C1** over both orders. The last column counts the
long requests with a short or disconnected sampled peer.

| Worker | Greedy companion /48 | Top-k 20 /48 | Full /48 | Early /48 | Top-k 2 /48 | All sampled companions /192 | Live /8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target alone | 48 | 48 | 48 | 48 | 48 | 192 | — |
| Tree worker forced to chain | 48 | 46 | 28 | 48 | 45 | 167 | 8 |
| Same, with greedy tie rule | 48 | 48 | 48 | 48 | 48 | 192 | 8 |
| Ordinary tree policy with greedy tie rule | 48 | 4 | 4 | 6 | 4 | 18 | 0 |
| Native replay chain | 48 | 46 | 28 | 48 | 45 | 167 | 8 |
| Native replay chain with greedy tie rule | 48 | 48 | 48 | 48 | 48 | 192 | 8 |

A short live test alone would have missed the **25** changed
replies with the original chain selector. The longest-lived
greedy request in each live wave returned the same result on
both chain settings. The fixed batches exercised other prompts
and different mixes of sampled rows.

Both native controls initially failed to load. The draft QKV
weights had shape (1024, 2560) and the layer expected (1024, 5120).
The standalone replay loader now applies the Tendem draft
quantization configuration per model before it builds those
layers. The two native rows above are fresh starts after that
change. Their serial digests match those of the forced chain.
[Diagnostic controls](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-mix-controls.json)

#### Comparing the installed chain with and without the selector

The public `mixed` command enables the selector. For the control,
use the AX CLI directly with identical server settings and omit
`AX_DFLASH_MIXED_GREEDY`. Check the resolved fields, the launch
note and the first-call marker. The HTTP server settings alone
identify the chain and cannot confirm a mixed selector call.
Every comparison starts a fresh process. The timing includes
all generated tokens, including those from sampled companions.
Only the greedy rows enter the comparison against serial outputs.
[Installed chain checks](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-mixed-release.json)

We ran two starts per setting at each slot count. Each start
submitted a 24-prompt audit in both orders, with three long greedy
requests per companion. The first five result columns count exact
greedy replies out of 96 each. The final two columns cover only
the four sampled companion settings. The early companion stops
after four tokens.

| Slots | Selector | Greedy | Top-k 20 | Unrestricted | Early | Top-k 2 | Greedy matches with sampled peers | Mixed tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Off | 96 | 64 | 62 | 96 | 68 | 290/384 | 106.88 |
| 4 | On | 96 | 96 | 96 | 96 | 96 | 384/384 | 103.96 |
| 8 | Off | 96 | 90 | 52 | 96 | 89 | 327/384 | 175.64 |
| 8 | On | 96 | 96 | 96 | 96 | 96 | 384/384 | 173.93 |

With the selector enabled, **768/768** greedy sequences matched
the serial reference, up from 617/768. Both four-slot controls
and both eight-slot controls failed that check. The mixed rate
fell 2.73% at four slots and 0.98% at eight. The p95 time for an
entire mixed group changed from 6.30 to 6.58 s and from 6.92 to
7.11 s respectively. Tokens per request verification changed
from 4.288 to 4.218 and from 4.264 to 4.234. The runs had different
generated tokens and verification counts, so these rate differences
cannot isolate the cost of the extra argmax.

For greedy-only traffic, we used a separate 72-prompt set and 128
output tokens. Each row combines two passes at each client count.
The middle count is two clients at four slots and four clients at
eight slots.

| Slots | Selector | Streaming C1 / half / full tok/s | Fixed groups C1 / half / full tok/s |
|---:|---|---:|---:|
| 4 | Off | 46.70 / 82.79 / 142.12 | 46.70 / 74.52 / 116.76 |
| 4 | On | 46.61 / 82.65 / 141.51 | 46.65 / 74.42 / 116.37 |
| 8 | Off | 46.46 / 141.43 / 223.04 | 46.50 / 116.19 / 193.76 |
| 8 | On | 46.60 / 141.67 / 223.29 | 46.66 / 116.45 / 193.75 |

All 48 passes reproduced the same 72 greedy replies, including
the serial controls. On each pass, only **4/72** matched the
deterministic tree and **6/72** matched the target alone. Switching
a service to this chain changes its baseline even when it serves
only greedy requests.

All 96 live waves preserved the long request's reply. The 480
short, disconnected or directly cancelled peers finished or left
before their long request ended. The separate 240-request stress
runs observed all 512 intended aborts across the eight launches.
There were no retractions. The sampled-only checks **after** the
audit agreed across selector settings on 0/72 sequences in three
pairs and on 72/72 in the other eight-slot pair. We tested that
dependence on preceding traffic with
[fresh servers](#seeded-sampling-and-server-history).

We also repeated the four Tendem chain launches with the client's
server-log check enabled. At each slot count it confirmed the
declared selector, the width-eight worker message on enabled runs,
an idle server before and after, and zero retractions. Both
enabled launches passed at **192/192** mixed greedy replies per
launch. Both disabled controls failed as expected, with 146/192
matches at four slots and 167/192 at eight. All 40 ordered pass
digests and 288 sampled-only control digests matched the earlier
run with the same settings and preceding traffic.
[Checks against the server logs](../../docs/reports/data/2026-12-17-thor-nvfp4/tendem-mixed-logs.json)

### Long prompts, log probabilities and JSON companions

For these checks, we interleaved 12 unmodified prompts with 12
prompts extended by repeating their own token IDs. The repeating
prompts straddle boundaries at 512, 1,024 and 1,536 on Qwen4,
and 1,024, 2,048 and 3,072 on Tendem. The last three were two,
one and zero positions short of filling the context after a
64-token reply. The longest inputs were 1,728 and 4,032 tokens.
All 24 greedy requests first ran alone, then in groups of three
per companion with both submission orders, then alone again.

The seven companion cases were unconstrained sampling, greedy or
sampled requests with two log probabilities per token, and greedy
or sampled requests with a JSON schema under two types of prompts.
The first JSON prompt used the synthetic repeated IDs from the
fixed audit. The second used the model's chat template and asked
for a specific choice. Both used the same one-field object schema.
For log probabilities the client checked the returned IDs and
one finite score and two alternatives per token. Separate JSON
checks required a parseable object with exactly the requested key
and one of the two allowed string values. The sampled settings
were temperature 0.8, top-k 20 and top-p 0.9.

The first eight-slot Qwen4 attempt stopped at a JSON parse error
on the synthetic prompt. Repeating the same sequence with finish
reason logging showed a **length** finish. Of 191 bytes, 190
were whitespace. The only non-whitespace byte was the opening
brace. At the 64-token cap this was an incomplete object and
failed the format check. On this start **336/336** primary greedy
replies still matched C1 and all 32 JSON replies using actual chat
instructions parsed successfully. We counted the format failure
separately from greedy identity.
[Per-case checks and finish reasons](../../docs/reports/data/2026-12-17-thor-nvfp4/mixed-protocols.json)

On Thor-01 the four combinations of four or eight slots with
width four or eight each matched **336/336** greedy replies,
including 168/168 for long prompts. The final serial passes
reproduced all 96 initial replies. Of 256 JSON companions,
254 finished with a valid object. The second length finish
occurred under the same synthetic sampling conditions at eight
slots with width four. All **128/128** chat companions passed.
There were no retractions.

On Thor-02 the mixed Tendem chain reproduced **672/672** greedy
replies across the same two slot counts. That includes 336/336
long prompts. The final serial passes matched all 48 initial
replies. No requests were retracted. All 64 JSON companions passed
at eight slots. At four slots, 63/64 passed. The remaining sampled
synthetic companion used its 64 tokens for 403 bytes, including
402 whitespace bytes, and stopped on length. All 64 chat replies
across the two launches passed.

### Completion of constrained JSON

We repeated the seven cases on the eight-slot, width-eight
mixed command at each host and on the four-slot Tendem chain.
For each configuration the first launch used XGrammar's default
whitespace handling. We ran the next two launches with
`--constrained-json-disable-any-whitespace` and the last one with
the default again. Only diagnostic launches passed the extra flag.
Check `constrained_json_disable_any_whitespace` in the running
server settings. A grammar change can alter both the IDs of a
correct answer and the number of steps to finish it.

After each replay the client sent 24 distinct chat instructions
with the thinking mode disabled, using the checkpoint template.
Each asked for one field named `choice` and its value, either
`A` or `B`, with equal counts. The JSON schema required this
string field, allowed both values and forbade extra properties.
We counted a reply as valid only if it parsed, matched the schema
and finished with a stop. We checked the requested letter
separately. The streaming `/generate` client measured elapsed
time from submission to the finish event of each request, including
time in the queue.

At eight slots each chat prompt ran once alone and twice in
groups of six greedy JSON requests with two sampled peers, in both orders,
at a 64-token limit. We then paired **two sampled JSON** requests
with six unconstrained 64-token greedy requests. In these groups
the JSON limit was 256. We ran 24 such groups on actual
instructions and 24 on synthetic prompts, reversing the order of
the two tests on the return leg. The synthetic prompts have no
requested letter. All sampling used temperature 0.8, top-k 20
and top-p 0.9. We measure valid completions and elapsed time
because extra whitespace can inflate output tokens per second.
[Format checks, timing and verification counts](../../docs/reports/data/2026-12-17-thor-nvfp4/json-format.json)

At four slots on Tendem the groups used three greedy and one
sampled request, with 48 groups for each 256-token test. The
total number of prompts of each type stayed the same.

The first column of counts is the 64-token replay, including both
greedy and sampled schema requests. The second compares greedy chat
JSON to C1 on the same server. The last two count columns and
p95 times cover the 256-token sampled JSON groups.

| Host and whitespace rule | Replay valid | Greedy same | Chat correct | Synthetic valid | Chat p95 ms | Synthetic p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 default | 126/128 | 96/96 | 96/96 | 93/96 | 688 | 2,131 |
| Qwen4 restricted | 128/128 | 96/96 | 96/96 | 96/96 | 687 | 1,651 |
| Tendem, 8 slots, default | 128/128 | 96/96 | 96/96 | 96/96 | 575 | 1,562 |
| Tendem, 8 slots, restricted | 128/128 | 96/96 | 96/96 | 96/96 | 573 | 1,432 |
| Tendem, 4 slots, default | 126/128 | 96/96 | 96/96 | 96/96 | 465 | 1,291 |
| Tendem, 4 slots, restricted | 128/128 | 96/96 | 96/96 | 96/96 | 459 | 1,184 |

Qwen4's four replays preserved all 1,344 primary greedy
replies. All 1,152 unconstrained greedy companions in the
256-token tests matched the serial reference. The default
produced three length finishes on the synthetic prompt at 256,
all on the second default start. These three replies contained
251, 507 and 769 whitespace characters. The two tests at 64
and 256 used different batch compositions and sampling histories.
A higher limit on its own did not prevent truncation here.

The restricted grammar still allowed one space in each sampled
chat object. It reduced the total generated tokens on 96 such
requests from 758 to 692. Both settings gave the requested value
every time. The p95 difference was just 1 ms on these prompts.
We kept the launcher defaults and would test this option separately
for workloads that have problems finishing constrained output.

The eight-slot Tendem chain preserved all 1,344 primary greedy
replies in the replay and 1,152/1,152 unconstrained greedy replies
in the 256-token tests. Both grammars finished every sampled
object. Restricting whitespace reduced the token count from
829 to 704 for the chat instructions and from 1,347 to 983 for the
synthetic inputs. The p95 completion time changed by only 2 ms
on the instructions. It fell by 130 ms on the synthetic prompts.

The four-slot chain also matched all 1,344 primary greedy replies
and 1,152/1,152 unconstrained greedy companions. At the 64-token
limit, two sampled objects with default whitespace ran out of
tokens. Each had 63 whitespace characters. With restricted
whitespace the replay finished all 128 objects. Both settings
completed all the 256-token tests. As on eight slots, the impact
on chat p95 was small (6 ms), even though the restricted grammar
reduced the token count from 827 to 704. When a task requires
short JSON, validate the stop reason and the schema as well as
the requested value.

### Seeded sampling and server history

A request seed and a server seed do not uniquely determine the
sampled sequence in these tests. Both installed DFlash2 selectors
call SGLang's `accept_sampling`. Its verification path draws
uniform values with `torch.rand`. A change in verification rounds
or batch composition can move later requests to a different point
in the generator's sequence. The paired GPU check starts from the
same generator state each time. A later HTTP request may not.

We tested three sampled-only passes of 24 prompts with temperature
0.8 and per-request seeds 50 through 73. The settings were top-k
20 with top-p 0.9, unrestricted sampling and top-k two. Each
request ran for 128 tokens. The `fresh` client sent those 72
requests twice on a newly started server with no intervening
greedy or mixed batches. The `primed` client first sent one extra
top-k 20 batch at full occupancy. The server warmup was the same
on all launches.

On Thor-01 we first checked the eight-slot client against a
separate driver, using the same server configuration and request
order after restart. Both runs agreed on **144/144** corresponding
sequences. Within the same process, the first pass and the
immediate repeat agreed on **72/72** first tokens, 11 first-four
prefixes, two first-16 prefixes and only one complete sequence.
[Prefix and sequence comparisons](../../docs/reports/data/2026-12-17-thor-nvfp4/seeded-sampling.json)

For each host and slot count we used six processes at width eight.
The first four used a fresh history with the selector on, off,
off and on. The final two were primed, first with the selector
on and then off. We compared like positions in the two 72-request
passes. The table counts complete 128-token matches. The last two
columns change the preceding traffic while keeping the selector
setting fixed.

| Server | Selector on vs off | Same setting after restart | Extra priming batch | Immediate repeat |
|---|---:|---:|---:|---:|
| Qwen4, 4 slots | 432/432 | 288/288 | 2/288 | 6/432 |
| Qwen4, 8 slots | 432/432 | 288/288 | 2/288 | 6/432 |
| Tendem, 4 slots | 432/432 | 288/288 | 2/288 | 4/432 |
| Tendem, 8 slots | 432/432 | 288/288 | 4/288 | 4/432 |

The pure-sampling runs emitted no first mixed-call markers. With
matched history, the selector comparisons agreed on **1,728/1,728**
outputs, and both sides used identical total verification counts.
Changing the history by one batch retained every first token but
only 528/1,152 four-token prefixes, 212/1,152 16-token prefixes
and 10/1,152 complete replies. On immediate repeat, the first
token always matched while only 20/1,728 complete replies did.
These comparisons reuse requests across columns. They do not
provide independent estimates of the probability of repetition.

Each rate below pools 432 requests per side, including the two
passes on the primed launch and excluding the priming batch itself.
The elapsed times cover each 24-request setting. The observed
differences were at most 0.10% in either direction.

| Server | Verification count per side | Selector off tok/s | Selector on tok/s |
|---|---:|---:|---:|
| Qwen4, 4 slots | 18,686 | 114.51 | 114.44 |
| Qwen4, 8 slots | 18,444 | 164.32 | 164.19 |
| Tendem, 4 slots | 12,910 | 114.93 | 115.04 |
| Tendem, 8 slots | 12,646 | 190.12 | 190.07 |

This isolates sampled-only traffic. Different greedy acceptance in
a mixed batch can still change the order and number of random draws.
Reproducing a request seed alone is insufficient for these servers.

## Reproducing the tests

Use a local checkout, its installed AX plugin and the corresponding
ARM64 runtime from the table above. The two recipes use separate
hosts. Run the server in one shell and the client in another. The
commands use the benchmark launchers' loopback ports.

### Qwen4 on Thor-01

Set `TARGET` and `DRAFT` to the local RadixArk Qwen4 target and DFlash2
directories. The launcher opts into the unqualified day-0 SGLang build
for this process. The standard SGLang 1.0.0 image in the
[v1 refresh](../thor_v1_refresh/REPORT.md) could not load this checkpoint.

```bash
export TARGET DRAFT
export QWEN4_BENCH_PROFILE=thor AX_QWEN4_STABLE_HC=1 AX_QSA_SHORT_CONTEXT=1
export QWEN4_TUNE_WIDTH=4 QWEN4_TUNE_PREFILL=bounded
bash benchmarks/sglang/run_qwen4_5090.sh ax-tune
```

This gives four slots, 8,192 KV tokens, BF16 target and draft KV, a
1,792-token context, static memory fraction 0.60, full decode graphs
and breakable prefill graphs at 32, 64, 128 and 256 tokens. Change
`QWEN4_TUNE_WIDTH` before restarting to repeat the width sweep.
The Thor tuning launcher accepts integers 2 through 8.
To try the faster draft attention path, keep the settings above and
restart with the first command below. The second adds the experimental
BF16 subset. Run one server at a time.

```bash
QWEN4_TUNE_DRAFT_ATTENTION=triton bash benchmarks/sglang/run_qwen4_5090.sh ax-tune
QWEN4_TUNE_DRAFT_ATTENTION=triton AX_DFLASH_DRAFT_VOCAB=1 \
  bash benchmarks/sglang/run_qwen4_5090.sh ax-tune
```

```bash
python benchmarks/sglang/qwen4_optuna_prompts.py "$TARGET" "$WORK/prompts"
QWEN4_BENCH_PROFILE=thor bash benchmarks/sglang/run_qwen4_5090.sh bench \
  "$WORK/prompts/screen.json" "$WORK/qwen4-screen.json"
python benchmarks/sglang/bench_qwen4_dflash2.py \
  "$WORK/prompts/holdout.json" "$WORK/qwen4-holdout.json" \
  --url http://127.0.0.1:31857/v1/completions --model qwen \
  --stream-token-ids --seed 42 --max-tokens 128 --concurrency 1 2 4
```

Use a writable scratch directory for `WORK`. Generate the prompt files
once. Reverse the concurrency order on the paired restart. For eight
slots, set `QWEN4_TUNE_SLOTS=8` in both shells before running `ax-tune`
and `bench`. This sets a 16,384-token budget and immediate admission on
the server. The client adds C8 to its concurrency sweep.
For the eight-slot prefill study, replace `bounded` with `1024`
or `2048` in `QWEN4_TUNE_PREFILL`. Both extend the list of graph
sizes by powers of two, starting at 32 tokens per batch.

For deterministic inference on the day-0 build, leave the vocabulary
option off. The launcher clears inherited HC, short-context QSA,
stable Top-K and draft attention overrides.

```bash
export TARGET DRAFT
export QWEN4_TUNE_WIDTH=8
bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic
```

The shortcut defaults to width eight and four slots. Use
`QWEN4_TUNE_WIDTH=4` or `6` to change the width. Triton is the default
draft backend. Use `thor-deterministic auto` for the automatic control.
Append `8` after the backend for eight slots. The deterministic server
ignores inherited `QWEN4_TUNE_SLOTS` and `QWEN4_TUNE_PREFILL` values.
The `bench` and `bench-restart` clients use the environment. Set both
`QWEN4_BENCH_PROFILE=thor` and `QWEN4_TUNE_SLOTS=8` in the client
shell to include C8. For the automatic backend and eight slots use
`thor-deterministic auto 8` on the server.
The following manual width-four command uses automatic draft attention and lets AX
select the MoE, attention, batch-invariant matrix multiplication and
draft KV implementations.

```bash
SGLANG_PLUGINS=ax-engine AX_ALLOW_UNTESTED_SGLANG=1 \
AX_QSA_SHORT_CONTEXT=0 AX_QWEN4_STABLE_HC=0 \
python -m ax_engine_sglang.cli serve --model-path "$TARGET" \
  --host 127.0.0.1 --port 31857 --served-model-name qwen --tp-size 1 \
  --trust-remote-code --random-seed 42 \
  --disable-radix-cache --disable-flashinfer-autotune \
  --max-running-requests 4 --cuda-graph-max-bs-decode 4 \
  --context-length 1792 --max-total-tokens 8192 --mem-fraction-static 0.60 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" \
  --speculative-dflash-block-size 4 --speculative-use-block-verification \
  --kv-cache-dtype bf16 --cuda-graph-backend-prefill breakable \
  --cuda-graph-bs-prefill 32 64 128 256 --enable-deterministic-inference
```

To measure the two draft projections with server restarts, stop the
server first. Use a new output directory. The A/B client selects the
24 timed prompts and warms each concurrency with a 32-token generation
on the first one, two or four prompts. The four fallback prompts add
an excluded token in the last 64 IDs.

```bash
python - "$WORK" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
timed = json.loads((root / "prompts/holdout.json").read_text())[8:]
assert len(timed) == 24
(root / "timed.json").write_text(json.dumps(timed))
fallback = [ids + [170000 + i, 198] for i, ids in enumerate(timed[:4])]
(root / "fallback.json").write_text(json.dumps(fallback))
PY
python benchmarks/sglang/ab_dflash_draft_vocab.py \
  --target "$TARGET" --draft "$DRAFT" --thor-qwen4-width 4 \
  --input-ids "$WORK/timed.json" --fallback-ids "$WORK/fallback.json" \
  --check-sampling --concurrency 1 2 4 --output-tokens 128 \
  --out "$WORK/ab-width4"
```

Add `--thor-draft-attention triton` to this A/B command to use Triton
on both sides. For eight slots add `--thor-qwen4-slots 8` and
replace the concurrency list with `--concurrency 1 4 8`.
Change the output directory as well. Use
`--arrival-mode batch` to test one group at a time.

### Mixed Qwen4 verification

Use the pinned day-0 server with an installed plugin. Run the selector
test in its own process on an idle GPU. It loads the worker methods
without loading weights. The HTTP checks below require the server.

```bash
SGLANG_PLUGINS=benchmark-no-plugins \
  python ax-engine-sglang/tests/gpu_dflash_mixed.py --seeds 2000 \
  --output "$WORK/selector.json"

AX_DFLASH_DRAFT_VOCAB=0 AX_DFLASH_MIXED_GREEDY=1 QWEN4_TUNE_WIDTH=4 \
  bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8
```

Check for the launch note about greedy argmax tie order. From a second
shell, run the following against the dedicated server. Set `--slots 4`
when launching with four slots. The width can be 4 or 8 for the
mixed selector. On a separate start with the flag set to zero, use
new output paths and retain failed comparisons as negative controls.

```bash
python benchmarks/sglang/check_qwen4_mixed.py \
  "$WORK/prompts/holdout.json" "$WORK/mixed.json" --slots 8
python benchmarks/sglang/check_stream_reuse.py \
  "$WORK/prompts/holdout.json" "$WORK/turnover.json" \
  --base-url http://127.0.0.1:31857 --require-exact --sampled-peers
```

The mixed check evaluates the greedy replies only. The turnover test
closes the HTTP connections after two nonempty chat deltas and tests
state reuse under load. A disconnect gives the client no server-side
finish reason. The separate stress client observes abort responses.

For a sampled-only control, start at width eight with no other
client traffic and run the following command first. Use a fresh
output file each time. Restart before changing `fresh` to
`primed` or changing the selector flag.

```bash
python benchmarks/sglang/check_qwen4_mixed.py "$WORK/prompts/holdout.json" \
  "$WORK/qwen4-seeded.json" --slots 8 --sampled-only fresh
```

### Tendem on Thor-02

Use the local `TARGET` and `DRAFT` directories for Qwen3.8-27B NVFP4 and
the mixed Tendem NVFP4 drafter. Keep the drafter's `tendem.json` next
to its config. AX reads the trained block length from that file. Without
the pairing record, pass `--speculative-num-draft-tokens 16` explicitly.

The tree profiles set block 16 explicitly. The launcher exports the
DFlash2 lattice setting together with all four chain and state
settings before plugin import. A temperature override needs
`AX_LATTICE=1` at the first validation step. Two initial quality
launches without it stopped in `doctor`. Choose 4 or 8 for the slot
count.

```bash
export TARGET DRAFT
bash benchmarks/sglang/run_tendem_thor.sh doctor 4
bash benchmarks/sglang/run_tendem_thor.sh serve 4
```

The default throughput command uses one-token pages and sets
`--max-total-tokens` to 16,640 at four slots and 33,280 at eight.
With the default node policy the extra 64 positions per slot cover
speculative allocation within a 4,096-token context. The earlier
launcher comparison used 16,384 and 32,768. See the
[capacity control](#occupancy-at-the-context-limit).

For the two deterministic tree commands, use the same checkpoint pair
with a clean environment. Both add
`--attention-backend triton --enable-deterministic-inference`,
request prefill graphs for 32, 64, 128, 192, 256, 320, 384, 448,
512, 640, 768, 896 and 1,024 tokens, fix the tree at 32 nodes with
temperature 1.55 and set
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`.

The `deterministic` profile also captures the [four smaller graphs](#prefill-graphs-for-short-final-chunks)
at 2, 4, 8 and 16 tokens. To reproduce the fragment check, take prompt
index `40 + r` in `release-prompts.ids.json`, repeat its token IDs to
reach the requested length and truncate to `1024 * k + r`. Use `k` of
1 and 3 and the 12 remainders listed above. Stream one request at a
time with temperature zero, 32 generated tokens and EOS disabled.
Record the prefill sizes and graph flags from the log for each request.

The chunked server uses `--page-size 64 --chunked-prefill-size 1024
--max-prefill-tokens 16384` with 18,432 or 36,864 total KV positions.
For the unchunked control, replace `deterministic` with
`deterministic-unchunked`. It uses `--page-size 1 --chunked-prefill-size -1
--max-prefill-tokens 1024` with 16,640 or 33,280 total positions.

```bash
bash benchmarks/sglang/run_tendem_thor.sh doctor 8 deterministic
bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic
```

For the [mixed-traffic profile](#tendem-with-a-fixed-chain), start
from a clean environment with the same target and drafter.
The launcher sets `AX_GDN_CHAIN_REPLAY=1` and
`AX_DFLASH_MIXED_GREEDY=1`, selects native `DFLASH` with eight
positions and keeps the 17 prefill sizes and paged KV budget.
Check for the first mixed-selector message in the server log when
the two types of requests overlap.

```bash
bash benchmarks/sglang/run_tendem_thor.sh doctor 8 mixed
bash benchmarks/sglang/run_tendem_thor.sh serve 8 mixed
```

Use a separate client shell with a fresh output directory.

```bash
python benchmarks/sglang/check_tendem_mixed.py "$RECEIPTS" "$WORK/mixed.json" --sampled-control
python benchmarks/sglang/check_stream_reuse.py "$RECEIPTS/release-prompts.ids.json" \
  "$WORK/reuse.json" --sampled-peers --require-exact
```

The fixed client expects the chain by default. For the deterministic
tree or target alone, add `--expect tree` or `--expect target`.
A changed greedy response or nonzero final occupancy fails the
check. The separate sampling pass records hashes for comparison
between starts. The client does not grade sampled text.

Use a separate server process and a new combined stdout and
stderr log for the [seeded control](#seeded-sampling-and-server-history).
Point `LOG` at that log on the same host as the test client.

```bash
python benchmarks/sglang/check_tendem_mixed.py "$RECEIPTS" "$WORK/seeded.json" \
  --server-log "$LOG" --expect-selector on --sampled-only fresh
```

Replace `fresh` with `primed` on the next clean start. For a
control with the flag disabled, use `--expect-selector off`.
For a mixed audit with log validation, replace `--sampled-only
fresh` with `--sampled-control`. The client checks that both
KV pools and the recurrent slot count match the server, that
the same log grows and that no requests are retracted. An enabled
mixed audit must log a width-eight selector call. An isolated
sampled run should never log a mixed call.

The general launcher leaves chunking to SGLang or to the caller.
A conflicting inherited node table or temperature stops the
deterministic benchmark before it starts the server. Omit the
last argument to return to the throughput profile.

To test automatic block selection with the pairing record, use the
following four-slot command in a clean shell.

```bash
export SGLANG_PLUGINS=ax-engine AX_TREE=1 AX_SSM_POSITIONS=8
export AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8
python -m ax_engine_sglang.cli serve --model-path "$TARGET" \
  --speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path "$DRAFT" \
  --host 127.0.0.1 --port 30517 --served-model-name qwen --tp-size 1 \
  --trust-remote-code --random-seed 42 --disable-radix-cache \
  --disable-flashinfer-autotune \
  --max-running-requests 4 --cuda-graph-max-bs-decode 4 \
  --context-length 4096 --max-total-tokens 16384 --mem-fraction-static 0.85 \
  --fp4-gemm-backend flashinfer_cutlass --chunked-prefill-size 512
```

To compare the two inverse kernels on the same model, restart with
`AX_GDN_TREE_INVERSE=0` and `AX_GDN_TREE_INVERSE=1`, changing only
that variable. To exercise the new search set `AX_BTREE_FUSED_BUILD=1`
before launch.
The log identifies each eligible graph by batch size and node count.
The default `FC1_COMPILE_BUILD=1` retains compiled single-request search.
To test the single-request Triton implementation too, explicitly set
`FC1_COMPILE_BUILD=0`. Set `AX_BTREE_NODES_BY_BATCH=0` to keep 32 nodes
at every batch size or `2:16` to reproduce the historical override.

Use the [Tendem release prompts](../jetson_thor_tendem/REPORT.md)
directory containing `release-prompts.ids.json` and
`release-prompts.meta.json` as `RECEIPTS`.

```bash
for mode in stream fixed; do
  python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/$mode.json" \
    --mode "$mode" --family-range 32 56 --sequence 1 2 4
done
```

For the screen use `--family-range 0 8`. To test eight slots raise both
slot limits to eight and the KV budget to 32,768, then use
`--sequence 4 6 8`. Keep the server seed at 42. The client validates
the full output length, verification counts and zero cached prompt
tokens. The initial comparisons on both hosts skipped built-in server
warmup. The current Thor launchers retain it for Tendem and the Qwen4
tuning and deterministic routes. Wait for
`/ready` and check `/server_info` before timing the separate client
warmups. Some starts logged a refused loopback connection from the
SGLang background `/freeze_gc` call before the HTTP port opened.

Use `--prefill-boundaries forward` or `--prefill-boundaries reverse`
in place of `--family-range`, with `--max-tokens 64`, for the
synthetic 32-prompt test. The [client commands](../../benchmarks/sglang/README.md#tendem-repeatability-on-jetson-thor)
use the same lengths in both orders. The benchmark client uses
separate warmups and retains request IDs for the fixed-batch
order check. Our initial diagnostic ran all six passes in one process
and measured time within each group.

### Regenerating the multilingual questions

These are the same 24 topics and eight tasks used for
[the fixed-length transfer test](#transfer-to-longer-and-multilingual-questions).
Write the questions to a new file. The loop orders topics first, then
tasks. On the Qwen4 target the SHA-256 digest of the resulting 192
input-ID lists in compact JSON is
`8209ad70548eb1b928a5a55deb0b9b91bb1607681113aab128bacc2af35325f8`.

```bash
python - "$WORK/questions.json" <<'PY'
import json
from pathlib import Path
import sys

topics = [
    "weather observations", "robot battery checks", "train departures",
    "solar panel readings", "piano practice sessions", "tide predictions",
    "rental bike returns", "water tank levels", "archive scans",
    "hiking trail counts", "river gauge readings", "satellite observations",
    "skating rink visits", "telescope reservations", "robotics class attendance",
    "greenhouse sensors", "fountain water usage", "streetlight repairs",
    "orchard harvest records", "puzzle submissions", "ceramics workshop bookings",
    "insect sightings", "forest path lengths", "aquarium water changes",
]
tasks = [
    "Use a short Python function to find the first occurrence of the largest count. Describe the tie rule and a unit test.",
    "Find the median, the range and the total. Give the calculation and the final three values.",
    "Design a database schema for these observations. Include two uniqueness and consistency checks and a sample query.",
    "Explain what a teacher could demonstrate with this series. Include the largest change between neighboring entries.",
    "請用繁體中文向新同學解釋這組數據的趨勢，並舉出一個可以驗證結論的例子。",
    "Explica en español cómo prepararías un pequeño gráfico de estos datos. Incluye el título y las unidades.",
    "日本語で、最大値と最小値を示し、どのようにして計算結果を確かめるかを説明してください。",
    "Give a concise one-paragraph summary followed by a JSON object containing the total and the two highest unique counts.",
]
questions = []
for topic_id, t in enumerate(topics):
    for task_id, task in enumerate(tasks):
        count = (3, 5, 8, 12, 18, 25, 34, 46)[(topic_id * 5 + task_id * 3) % 8]
        rows = [f"Observation {j+1} has a count of {(j*7+topic_id*13+task_id*23)%83+1}." for j in range(count)]
        prompt = f"We collected the following data about {t}, listed in order.\n"+"\n".join(rows)+"\n"+task
        questions.append(dict(id=f"topic-{topic_id:02d}-task-{task_id}", question=prompt))
with Path(sys.argv[1]).open("x") as output:
    json.dump(questions, output, ensure_ascii=False)
PY
python benchmarks/sglang/bench_thor_answers.py "$WORK/questions.json" "$TARGET" \
  "$WORK/open.json" --base-url http://127.0.0.1:31857 \
  --unscored --max-tokens 768 --trust-remote-code
```

Repeat on each launch with a new output file. Add `--reverse` on
the second start. For [Tendem](#tendem-multilingual-replies),
use the 27B target tokenizer and port 30517 on df-thor-02.
This workload has no answer key. No generated code is executed.

### Comparing the two Qwen4 commands at eight slots

Use a clean shell for each server. Keep the same installed
wheel and populated caches. Choose one command per start.

```bash
# F
bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8

# D
QWEN4_TUNE_WIDTH=4 AX_THOR_BF16_TILES=1 \
  bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8
```

Use the [holdout file](#qwen4-on-thor-01) and
[the 192 questions](#regenerating-the-multilingual-questions).
The command-line completion client normally measures 24 prompts.
Call its `stream_pass` function directly for both prompt sets.
We use IDs from the same trusted local tokenizer. Run F, D, D, F,
D, F, F, D, changing `START` from 1 through 8. The client reverses
the order of the five timed passes on starts 3, 4, 7 and 8. It
leaves the order of the prompts unchanged. Keep the files local.
They include output IDs.

```bash
START=1
PYTHONPATH=benchmarks/sglang python - "$WORK" "$TARGET" "$START" <<'PY'
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from bench_qwen4_dflash2 import stream_pass
from bench_thor_answers import prepare
from bench_thor_sustained import digest

root, target, start = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
hold = json.loads((root / "prompts/holdout.json").read_bytes())
items = json.loads((root / "questions.json").read_bytes())
tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=True)
multi = [p["ids"] for p in prepare(items, tok, unscored=True)]
assert digest(hold) == "eaaf82c6a5d64af41418166f57c9f60a709b766cefa55b952152e5f1846dce02"
assert digest(multi) == "8209ad70548eb1b928a5a55deb0b9b91bb1607681113aab128bacc2af35325f8"
passes = [(hold[8:], c) for c in (1, 4, 8)] + [(multi, c) for c in (4, 8)]
if start in (3, 4, 7, 8):
    passes.reverse()

def run(ids, clients):
    return stream_pass(ids, range(len(ids)), clients,
                       "http://127.0.0.1:31857/v1/completions", "qwen",
                       length=128, seed=42, verify_counts=True)

with (root / f"choice-{start}.jsonl").open("x") as out:
    for prompts, clients in passes:
        run(hold[:8], clients)
        result = run(prompts, clients)
        result["prompt_sha256"] = digest(prompts)
        print(json.dumps(result, allow_nan=False), file=out, flush=True)
PY
```

Pair starts 1–2, 3–4, 5–6 and 7–8. Match the prompt hash and
client count, then compare each request by its index. Pool the
tokens and elapsed times separately in each arm. Use the
per-request `seconds` for the latency distribution. The sum of
`spec_verify_ct` counts request verifications. One GPU step can
contribute to multiple requests.

### Testing live KV capacity

Use [the capacity client](../../benchmarks/sglang/README.md#kv-capacity-at-the-context-limit-on-thor)
on the server host with a new output path per launch. Use the Qwen4
holdout, or the Tendem release prompts at family offset 20 for the
page controls and 32 for the launcher comparisons. The client records
the input hash for each group. The ten length vectors, shuffle seed
128, request order, arrival delays and EOS settings are in
[check_thor_capacity.py](../../benchmarks/sglang/check_thor_capacity.py).

The occupancy check requires a sample with every slot running and
`num_used_tokens` at least as large as the sum of input lengths.
This is a scheduler observation. The count includes KV allocations
for decoding and can include reserved space or page rounding.
It does not tell us the final prefill position of each request.
The four required bursts in one start come from two exact-limit
cases. The other 16 concurrent groups have no occupancy requirement.
A missed sample can fail the check even when the pool is large enough.

For each stream the updated client records the HTTP start, first
nonempty chunk and last data event relative to the group start.
We measure the interval from the latest first chunk to the earliest
last data event, with a floor of zero. Positive overlap means every
stream began returning data before any reached its final event as
observed by the client. Buffering can shift these times relative
to the GPU work. The 680 ms maximum delay is assigned by input
index on the last two groups. Reversing the worker submission order
does not reverse those assigned delays.

### Launching at 8,192 tokens

Start with a fresh shell on the corresponding host. Set `TARGET`
and `DRAFT` to the local checkpoints, and `SERVER_LOG` to a new
log path. These commands show the original prefill settings for
the [longer test](#testing-8192-token-requests). Leave the benchmark
launchers at their original context limits.

On Thor-01 the pinned runtime resolved the prefill chunk to
8,192. Repeat with `--chunked-prefill-size 4096` and the default
split. For the three smaller-split runs set
`SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE=1024` in the launch
environment and pass `--chunked-prefill-size` with `1024`, `2048`
and `8192` in order. Repeat the four comparisons in reverse,
unsetting the split override before the 4,096-token run.

```bash
PYTHONUNBUFFERED=1 SGLANG_PLUGINS=ax-engine AX_ALLOW_UNTESTED_SGLANG=1 \
AX_QWEN4_STABLE_HC=0 AX_QSA_SHORT_CONTEXT=0 AX_QSA_STABLE_TOPK=0 \
python -m ax_engine_sglang.cli serve "$TARGET" \
  --host 127.0.0.1 --port 31857 --served-model-name qwen --trust-remote-code \
  --tp-size 1 --max-running-requests 8 --context-length 8192 \
  --mem-fraction-static 0.60 --max-total-tokens 67584 --disable-radix-cache \
  --disable-flashinfer-autotune --random-seed 42 --kv-cache-dtype bf16 \
  --cuda-graph-max-bs-decode 8 --enable-deterministic-inference \
  --speculative-dflash-block-size 8 --cuda-graph-backend-prefill breakable \
  --min-free-slots-delay 1 --speculative-draft-attention-backend triton \
  --cuda-graph-bs-prefill 32 64 128 256 --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT" --speculative-use-block-verification \
  > "$SERVER_LOG" 2>&1
```

On Thor-02 add `2048` at the end of the prefill graph list for the
middle four launches. Change `--chunked-prefill-size` to `2048` for
the third and fourth launches only.

```bash
PYTHONUNBUFFERED=1 SGLANG_PLUGINS=ax-engine AX_TREE=1 AX_LATTICE=1 \
AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 \
AX_SSM_POSITIONS=8 AX_AUTO_DEFAULTS=1 AX_BTREE_NODES_BY_BATCH=0 \
FC1_TREE_N=32 AX_TREE_TEMP=1.55 SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0 \
python -m ax_engine_sglang.cli serve "$TARGET" \
  --speculative-algorithm FC1_DFLASH_TREE --speculative-draft-model-path "$DRAFT" \
  --speculative-num-draft-tokens 16 --fp4-gemm-backend flashinfer_cutlass \
  --host 127.0.0.1 --port 30517 --served-model-name qwen --tp-size 1 \
  --trust-remote-code --random-seed 42 --disable-radix-cache \
  --disable-flashinfer-autotune --max-running-requests 8 --cuda-graph-max-bs-decode 8 \
  --context-length 8192 --max-total-tokens 69632 --mem-fraction-static 0.85 \
  --enable-deterministic-inference --attention-backend triton --page-size 64 \
  --chunked-prefill-size 1024 --max-prefill-tokens 16384 \
  --cuda-graph-bs-prefill 2 4 8 16 32 64 128 192 256 320 384 448 512 640 768 896 1024 \
  > "$SERVER_LOG" 2>&1
```

In a second shell, add `--context-length 8192` to the corresponding
[capacity command](../../benchmarks/sglang/README.md#kv-capacity-at-the-context-limit-on-thor).
Use Tendem offset 32. The client requires an idle server before the
run. Each start also gets the 128-token streaming holdout at C8
after the capacity tests.

### Comparing greedy outputs to the target alone

Start a fresh SGLang process with the same target, seed, cache,
memory budget and attention backend as the deterministic run. Remove
all speculative flags and disable the AX plugin. Use
`SGLANG_PLUGINS=benchmark-no-plugins` and
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`. On Qwen4, request
`--moe-runner-backend flashinfer_cutlass --attention-backend flashinfer`.
On the 27B target, request `--fp4-gemm-backend flashinfer_cutlass
--attention-backend triton --mamba-ssm-dtype float32`. Keep
`--enable-deterministic-inference` on both targets.

On Thor-01, save four-slot receipts separately for each server
using the frozen holdout, request seed 42, `--stream-token-ids`,
`--max-tokens 128` and `--concurrency 1 4 4 1`. Compare them with

```bash
python benchmarks/sglang/check_qwen4_determinism.py \
  "$WORK/ar.json" "$WORK/dflash.json" --workload holdout
```

On Thor-02, run the first command with the target alone and the
second on a fresh Tendem server, using eight slots for both.

```bash
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/ar.json" \
  --mode stream --family-range 32 56 --sequence 1 4 8 --autoregressive
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/tree.json" \
  --mode fixed --family-range 32 56 --sequence 8 4 1 --reference "$WORK/ar.json"
```

The Tendem client compares all timed passes to the first pass in
the reference file, even when the concurrency or submission pattern
changes. It checks the input digest, request order, token budget and
cache counters before warmup. `--require-exact` returns status 1
after saving all passes if any output differs. Without a reference
file, the same switch checks every pass against the first timed
pass on that server. Comparisons report zero-based output positions.
Keep the receipts local because they contain generated token IDs.

### Package verification

The CPU suite at `43836ed` ran 884 tests per local environment. Python 3.11.15
with the CI dependencies skipped 110 tests. Python 3.12.13 with
PyTorch and Optuna skipped 15, and minimal Python 3.12.13 skipped
114. All three runs had zero failures. We ran the engine contract
check on both Python versions. A source build and an offline wheel
build produced identical content for all 69 Python modules.
These modules also matched the working tree byte for byte.
The final wheel contains the runtime at `fea2200`. Later commits
changed the clients and tests. The rebuilt wheel had SHA-256
`9a5350044c422738d452de08bab52dea583c8445f4d5e8ff567027ceccc43780`.
The earlier wheel used in the primary BF16 series had 881 tests
per environment and SHA-256
`57169415cefc65f6efe26e8d7098075904e0886441e3a3391140bc193316067c`.
`twine check --strict` passed on both wheels and the source archive.
A clean installation without dependencies printed the expected
CLI version and help.

Each ARM64 host verified the 69 installed module hashes and ran
884 tests with 13 skips and no failures. The tree device tests
passed 107 checks at 16 nodes and 115 at 32 nodes on each host.
The day-0 runtime passed eight integration checks and skipped
one replay check. Version 1.0.0 passed all nine.

| Installed GPU selector | Cases | Paired calls | Native greedy differences | Differences after the fix |
|---|---:|---:|---:|---:|
| Qwen4, block verification, widths 4 and 8 | 36 | 18,800 | 13,876 | 0 |
| Tendem, no block verification, width 8 | 18 | 9,400 | 4,795 | 0 |

The negative controls deliberately create ties. Both selectors
preserved sampled lengths, bonus tokens, trims, Philox state and
offsets, processed logits and proposal cleanup. The day-0 test
checked the sampler pool. The 1.0.0 test also exercised greedy
flags after filtering and merging requests.
[Package and test record](../../docs/reports/data/2026-12-17-thor-nvfp4/validation.json)

### Device checks

Run the relevant script in each host's environment. The optional tree
trace comes from setting `AX_LATTICE_TRACE` on a separate diagnostic
server. Omit `--trace` for synthetic inputs alone.

```bash
PYTHONPATH=ax-engine-sglang python benchmarks/sglang/bench_qsa_prefill.py
PYTHONPATH=ax-engine-sglang python benchmarks/sglang/bench_btree_search.py \
  --seed 42 --trace "$WORK/c4.jsonl" --out "$WORK/search.json"
TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas \
  python benchmarks/sglang/bench_tree_finish.py --compare-inverse \
  --seed 42 --out "$WORK/inverse-130.json"
python benchmarks/sglang/bench_tree_finish.py --compare-inverse \
  --seed 42 --out "$WORK/inverse-default.json"
python -m unittest discover -s ax-engine-sglang/tests
```

For the installed wheel, the tree device script needs the package
directory itself on the import path. Run both checks in a fresh shell
on each host. Set `AX_ALLOW_UNTESTED_SGLANG=1` on the Qwen4 day-0
host. Leave it unset in the 1.0.0 environment.

```bash
module_dir=$(python -c 'import ax_engine_sglang as p; print(next(iter(p.__path__)))')
for nodes in 16 32; do
  PYTHONPATH="$module_dir${PYTHONPATH:+:$PYTHONPATH}" \
    AX_LATTICE=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1 \
    FC1_TREE_N="$nodes" FC1_DRAFT_BLOCK=16 AX_BTREE=4 \
    python ax-engine-sglang/tests/gpu_btree_kernels.py
done
replay=0
if [[ "$(python -c 'import sglang; print(sglang.__version__)')" == 1.0.0 ]]; then
  replay=1
fi
AX_QSA_RING=16 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1 \
  FC1_TREE_N=16 FC1_DRAFT_BLOCK=16 AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8 \
  AX_GDN_CHAIN_REPLAY="$replay" AX_LATTICE=1 AX_BTREE=4 \
  python ax-engine-sglang/tests/gpu_runtime_check.py -v
```

The installed selector and BF16 checks each need a fresh
process on the corresponding host. The matrix test records the
actual Triton launch parameters. It compares complete tensors
in eager mode and on graph replay, including the first row count
outside each rule. A separate graph mixes stock and selected
calls with changing live prefixes and padded tails.
Choose new output paths under `$WORK`.

```bash
export SGLANG_PLUGINS=benchmark-no-plugins
# Thor-01, Qwen4 day-0
python ax-engine-sglang/tests/gpu_thor_bf16.py --seed 43 --output "$WORK/qwen4-tiles.json"
python ax-engine-sglang/tests/gpu_dflash_mixed.py --seeds 2000 --output "$WORK/qwen4-selector.json"
# Thor-02, Tendem 1.0.0
python ax-engine-sglang/tests/gpu_dflash_mixed.py --tendem --seeds 2000 --output "$WORK/tendem-selector.json"
# Historical comparison only, with both test and installed wheel from 11b0ccb
python ax-engine-sglang/tests/gpu_thor_bf16.py --tendem --seed 43 --output "$WORK/tendem-tiles.json"
```
