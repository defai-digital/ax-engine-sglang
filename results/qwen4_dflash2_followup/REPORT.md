# Qwen4-35B-A3B DFlash2 serving follow-up

The December 4, 2026 follow-up used one RTX PRO 6000 Blackwell Server
Edition, driver 595.112.07, TP1, and the same model revisions and Qwen4
serving builds as the [initial run](../qwen4_35b_dflash2_rtx_pro_6000/REPORT.md).
The client requested raw output token IDs using the OpenAI-compatible
streaming completions API. All lanes used the same frozen input token IDs,
temperature zero, top-p 1, ignored EOS, and request seed 42.
The prompt file SHA-256 was
`6e99b0d1f3050aa36d54e2098cf926b89fe27cf08d7e8033675ab4afab1d9ed4`.

The benchmark checks that the number of returned IDs matches the usage
count and records first differences independently of detokenization.
Median throughput covers the full HTTP request and prefill. First-token
latency measures the arrival of the first stream message with output
IDs. TPOT measures the elapsed delivery time of the subsequent tokens.

## Stock SGLang AR repeat

One stock AR server with decode graphs repeated 24 C1 prompts with 16 output
tokens each. All 24 prompts matched on the first output token. Three
matched through all 16 tokens. The earliest divergence was at the second
token, and the median first divergence among the remaining 21 prompts
was at token eight. The earlier full-text checksum differences therefore
included actual token differences, even without a draft or concurrent
requests.

With both prefill and decode CUDA graphs disabled, the same AR probe
matched through all 16 tokens on five of 24 prompts. The first token
still matched for all prompts. The earliest difference was at token two
and the median was token nine among the 19 differing prompts.

### AR stability controls

| Stock SGLang AR control | Within-launch 16-token matches | First observed difference |
|---|---:|---:|
| Default MoE, decode graph, first launch | 3 / 24 | Token 2 |
| Default MoE, no graphs | 5 / 24 | Token 2 |
| Default MoE, decode graph, fresh launch | 6 / 24 | Token 2 |
| FlashInfer CUTLASS MoE, decode graph | 7 / 24 | Token 2 |
| Default MoE, decode graph, `--bf16-gemm-backend torch` | 10 / 24 | Token 2 |

Comparing the first timed passes across the two default launches yielded
five complete matches out of 24. Replaying both archived passes with the
[offline comparator](../../benchmarks/sglang/README.md#qwen4-dflash2-admission-and-token-checks)
gave the following cross-launch results for `ar_probe.json` and
`ar_probe_reboot.json` with `--concurrency 1 1`.

| Paired C1 pass | Complete 16-token matches | First differing token (1-based) | First / fresh launch output tok/s | First / fresh launch mean request (ms) |
|---|---:|---:|---:|---:|
| 1 | 5 / 24 | 2 | 110.8 / 111.1 | 144 / 144 |
| 2 | 8 / 24 | 2 | 110.7 / 110.3 | 144 / 145 |

Each clone sweep sent eight consecutive
requests per prompt. Across the two clone sweeps, inputs 8, 10 and 14
produced 11, seven and six distinct sequences. The issue persists with
repeated identical inputs and after switching the MoE backend.

The separate native `/generate` diagnostics requested the four highest
log probabilities. On original prompt index 10, the fresh default
launch picked different tokens at position two after the same prefix
ending in token 271. The top two candidates changed, with margins
ranging from 0 to 0.375. Replaying that prefix as a fresh prefill and
asking for one token still produced two different IDs. With CUTLASS at
the same decode position, one run picked ID 1206 and another ID 1919,
with positive top-two margins of 0.125 and 0.5. The variation reaches
the ranked model scores and can appear even during fresh prefill.

Reanalysis of the four archived native probe files covers three selected prompts
per launch and six trials per arm (144 requests). In nine of 12 prompt/launch
pairs the saved replay prefix ended immediately before the first divergence;
in three it ended earlier. The table compares the next token at the **recorded**
prefix. All three CUTLASS pairs had the same one-token generated prefix
`[271]` within their respective base prompt. The four server logs recorded
zero cached tokens on every logged prefill batch.

| Stock AR with CUTLASS, prompt index | First divergence within 16-token trials | Position replayed | Decode next ID (count) | Fresh prefill next ID (count) |
|---:|---:|---:|---|---|
| 8 | 8 | 2 | 464 (6) | 71093 (6) |
| 10 | 2 | 2 | 1206 (5), 1919 (1) | 95222 (6) |
| 14 | 9 | 2 | 2 (6) | 95222 (6) |

At prompt 10, five decode trials ranked 1206 above 95222 by 0.5 nats.
The sixth ranked 1919 first and omitted 95222 from the returned top four.
All six fresh prefills ranked 95222 above 1206 by 0.25 nats. The two observed
rankings reverse the same pair of candidates even with strictly positive
margins. At prompts 8 and 14 both arms were internally repeatable at position
two and selected different IDs across arms. These comparisons vary the
generation path and requested output length together. The six longer requests
preceded the six one-token requests in this CUTLASS launch. Kernel attribution
and output accuracy remain unresolved.
[Collection and offline analysis](../../benchmarks/sglang/README.md#replay-the-shared-prefix-at-the-first-divergent-token)

Stock `--enable-deterministic-inference` failed during decode graph
capture. The QSA deterministic path asked FlashInfer for graph-safe
top-k 512. FlashInfer rejected the available backends for that call on
SM120 before the endpoint became ready. On an isolated eager build,
disabling the graph-safe constraint let the endpoint start, and
FlashInfer then raised `operation not supported` during generation.
A second isolated eager build replaced that call with stable PyTorch
sorting for the QSA row ranges. It served all requests and matched
five of 24 complete sequences between passes. This diagnostic patch ran
only with CUDA graphs disabled and is separate from the released plugin.
Stock graph capture still fails for this mode on the tested build.
Exact-output parity remains unverified.

The native `--bf16-gemm-backend torch` control bypassed the automatic
SM120 BF16 GEMV path. Fourteen prompts still differed within its own
launch, with a median first difference at token two. This confirms
that disabling that optimization alone does not resolve the observed
non-repeatability.

### Deterministic QSA block order

The Qwen4 SGLang image's deterministic QSA test selects the highest-scoring
blocks, breaking ties by the smaller relative index, then orders the selected
indices by position. When all blocks fit, this returns every relative index
in sequence, followed by `-1` padding. AX's opt-in `AX_QSA_STABLE_TOPK=1`
previously emitted score order. The metadata transform also retained a direct
import of the original selector. The fallback now follows the upstream
ordering and also installs on that alias.

The CPU check used the expected-index calculation from
`test/registered/kernels/ops/attention/qsa/test_qsa_determinism.py` in the
pinned amd64 image, seed 42, nine ragged rows and 4,096 score columns. Both
versions used the same tensors in each comparison.

| Selected blocks | Rows with index-order differences before | After |
|---:|---:|---:|
| 512 | 7 / 9 | 0 / 9 |
| 2,048 | 7 / 9 | 0 / 9 |

These results cover the plugin selector on CPU. The two original stock AR
launches ran without the plugin. CUDA graph replay, served-output parity and throughput
with the revised opt-in fallback still require a GPU run.

## DFlash2 admission and prefill graphs

The baseline used one server at a time with eight running slots, a
2,048-token context, BF16 target and draft KV, decode graphs through
batch eight, and prefill graphs disabled. Each pass warmed eight separate
prompts and then completed 24 timed requests of 128 tokens. The order was
C1, C8, C8, C1, C8.

In the measured SGLang source, the DFlash scheduler starts delaying new
prefills when there is one allocatable slot and another request is
decoding. At eight slots the default threshold is two, and an explicit
`--min-free-slots-delay 1` disables the wait. The measured vLLM source
models active request admission and runner capacity as separate limits.
Its behavior makes it important to distinguish runnable requests from
the advertised number of slots when comparing throughput.

| First launch pair | C1 output tok/s | C8 output tok/s | C8 TTFT p95 (ms) | C8 TPOT p95 (ms) |
|---|---:|---:|---:|---:|
| AX DFlash2, upstream admission | 220.7 | 699.3 | 510.3 | 11.78 |
| AX DFlash2, admit on one free slot | 227.3 | 744.5 | 181.0 | 11.73 |
| AX DFlash2, same admission and prefill graphs | 241.5 | 825.3 | 78.2 | 10.41 |

Values are medians across the timed passes at each concurrency. The
admission comparison used the same graph settings on both arms. The
next lane enabled breakable prefill graphs with aggregate-token buckets
`32 64 128 256`. All 121 logged prefill batches used a graph in that
lane. The initial run timed the buffered API. The table uses streaming
timings throughout.

In the first pair, decode logs with seven running requests and a
nonempty queue appeared five times at the upstream setting and zero
times with immediate admission. The median logged acceptance length was
2.73 in both lanes. These are sampled log observations across the runs.

The second pair launched AX with automatic admission first, then the
upstream threshold. The AX launcher and effective server arguments
both recorded `--min-free-slots-delay 1`, with prefill graphs disabled
on both arms.

| Reverse launch pair | C1 output tok/s | C8 output tok/s | C8 TTFT p95 (ms) | C8 TPOT p95 (ms) |
|---|---:|---:|---:|---:|
| AX DFlash2, auto-admission first | 225.7 | 748.6 | 147.0 | 11.95 |
| AX DFlash2, upstream admission second | 225.4 | 710.4 | 471.3 | 11.37 |

C8 throughput rose 6.5% in the first pair and 5.4% in the reverse
pair. C8 p95 TTFT fell 64.5% and 68.8%, respectively. The automatic
setting applies on one SM120 GPU with the NVFP4 MoE target, a DFlash2
drafter, width eight and eight running slots. Use
`--min-free-slots-delay 2` to restore the upstream threshold.

The final launcher also completed two sets of 24 streaming smoke
requests with `block_size: 8.0` in a copy of the draft configuration and
both width flags omitted. The AX launcher and `doctor` selected
immediate admission, and the server resolved width eight.

## Runtime and MoE backend comparison

The stock vLLM Qwen4 build used native MTP3 and the same streaming
client, pass order and prompts. SGLang selected Marlin for the mixed
ModelOpt MoE checkpoint in the first pair. vLLM logged
`FlashInferExperts [w=nvfp4,a=nvfp4]`. SGLang's explicit
`flashinfer_cutlass` backend reduced throughput to 198.6 / 640.5 tok/s
at C1/C8 with upstream admission and eager prefill. With immediate
admission and breakable prefill graphs, it achieved 208.9 / 791.3 tok/s.
The corresponding Marlin runs reached 220.7 / 699.3 and 241.5 / 825.3
tok/s. Backend results apply to these builds, shapes and routes.

With CUTLASS, a four-row verification block reached 212.7 / 914.1 tok/s
with immediate admission and breakable prefill graphs. The DFlash worker
logged that the checkpoint declared width eight and used the explicit
width four. The median logged acceptance length fell from 2.67 to 2.36
between the CUTLASS width-eight and width-four lanes as C8 throughput
increased. Stock SGLang MTP3 with CUTLASS and breakable
prefill graphs reached 197.3 / 853.0 tok/s. Stock vLLM MTP3 measured
215.8 / 959.1 tok/s, with C8 p95 TTFT of 62.8 ms and TPOT of 8.39 ms.
The vLLM build rejects the external DFlash2 checkpoint, so these numbers
compare the available speculative routes for the same target.

### Width four with Marlin

With Marlin, immediate admission and breakable prefill graphs, width
four reached 242.4 / 1,001.4 tok/s, 12.3% and 4.4% faster than vLLM
MTP3 at C1 and C8. Its three C8 passes were 980.2, 1,022.3 and 1,001.4
tok/s. C8 p95 TTFT was 71.3 ms and p95 TPOT was 8.33 ms. All first
tokens matched in the within-concurrency repeat checks. The complete
128-token sequences differed for every prompt in those repeat checks.
The intermediate width six measured 244.2 / 891.2 tok/s. Width four
remains an explicit launch option.

| Launch | C1 output tok/s | C8 output tok/s | C8 mean request time (ms) | C8 TTFT p95 (ms) |
|---|---:|---:|---:|---:|
| First stock vLLM MTP3 | 215.8 | 959.1 | 1,020.6 | 62.8 |
| First AX DFlash2 width four | 242.4 | 1,001.4 | 970.9 | 71.3 |
| AX DFlash2 width four recheck | 244.9 | 999.5 | 982.5 | 71.5 |
| Stock vLLM MTP3 recheck | 212.5 | 930.6 | 1,058.7 | 93.0 |

The graph configuration led in throughput in both launch orders. The
C8 throughput gains were 4.4% and 7.4%. The table uses the median of
each pass's mean request time. All timed requests returned exactly
128 tokens, removing the early-stop length variation that affected
the [B200 sweep](../b200_gdn_prefill_break/REPORT.md). Generated token
IDs still varied, so expert routing and speculative acceptance may
vary between passes. TTFT also varied by launch. These results are for
the tested short-prompt workload on one pod.

Stock SGLang with the same explicit width four, admission threshold,
BF16 KV and prefill graphs reached 242.7 / 981.5 tok/s. Its three
C8 passes were 1,008.0, 965.8 and 981.5 tok/s. The ranges overlap
the AX runs, and both use SGLang's native kernels. The width and graph
configuration accounts for the throughput gains. AX supplies the
compatible draft KV default and tunes width-eight admission.

Upstream FP32 ReplaySSM spec verification with width eight reached
246.5 / 970.2 tok/s with immediate admission and breakable prefill graphs.
The server logged GDN replay buffers for a 16-step ring. The replay lane
used the opt-in flags `--enable-linear-replayssm-spec --mamba-ssm-dtype float32`.

The width-eight BF16 SSM state variant reached 252.7 / 928.4 tok/s. The
lane requested FlashInfer verification, and the GDN dispatcher reported
Triton for decode, prefill and verification. This result measures a
BF16 state configuration with Triton dispatch.

## Reproduction

Use the same revisions and common SGLang/vLLM settings as the first
report. Serve only one lane at a time. The prefill graph variant replaces
`--disable-prefill-cuda-graph` with
`--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256`.
The admission control uses `--min-free-slots-delay 2`; the explicit
immediate-admission case uses `--min-free-slots-delay 1`. To reproduce
the four-row variant, set `--speculative-dflash-block-size 4` and pass
`--min-free-slots-delay 1` explicitly with the prefill graph settings.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json passes.json \
  --url http://127.0.0.1:30000/v1/completions \
  --stream-token-ids --seed 42 --max-tokens 128 --concurrency 1 8 8 1 8
```

The AR repeat uses `--max-tokens 16 --concurrency 1 1`. Its eager arm
also sets `--disable-decode-cuda-graph`.
