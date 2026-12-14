# AX Engine for SGLang benchmarks

Run these tools from the repository root on a Linux NVIDIA CUDA host.
Install the plugin and SGLang version specified by the benchmark.
This checkout pins SGLang 1.0.0. To reproduce a 0.5.x study, use the
checkout and environment recorded in its report. Treat a 1.0.0 rerun as
a new measurement.
[Platform and model support](../../docs/README.md) · [Upgrade from 0.8.x](../../docs/README.md#upgrade-from-08x)

Record a new serving comparison in this GPU order: B200, H200, RTX PRO 6000,
GeForce RTX 5090, then Jetson Thor. On each GPU, measure Qwen4-35B-A3B with
DFlash2 first, then Qwen3.8-27B. Keep one GPU and one model in a result
directory. Rates from different boards or checkpoints stay in separate tables.
[Landing-page order](../../README.md#measured-throughput)

The shared prompt sets, speed harness and quality evaluator live in
the baseline suite. [Shared baselines](../baselines/)

## SGLang 1.0.0 B200 reference run

Use `bench_27b_nvfp4.py` at the `v1.0.0` tag for the matched single-B200
Qwen3.8-27B NVFP4 comparison. The report pins the released plugin wheel,
model revisions, prompt asset, kernel options, AX launch override and
pass order.
[Results and reproduction](../../results/b200_sglang_v1_speed/REPORT.md)

## Comparing tree verifier changes

`bench_27b_nvfp4.py` normally refills each client as its request finishes.
For a second comparison, use `--fixed-groups --slots 8 --concurrency 2 4 8
--repeat 4` with the same server settings and frozen inputs. Each group goes
through the batch API in input order. The next group waits for the whole
previous group to finish. Every concurrent pass must contain full groups.
The ten published prompts give 40 requests at each of these three widths.

Compare token IDs by pass and input position across the two builds.
Report the two submission methods separately. Fixed groups report batch
latency, and a server can still combine or split work internally. This
option preserves the selected route, precision, graphs and prefill size.

For a separate experiment with long prompts, set `--chunked-prefill-size`
to the same number of tokens in both throughput runs. The driver defaults
to 512, and checks an explicit size against the running server. A value
of `-1` disables chunking. Different chunk sizes can change generated
tokens and the arrival time of the first token for neighboring requests.
Parity tests and the verified profile keep their own prefill settings.

To compare two builds on the same host, run the same command twice with
different output directories and pass the two lane directories to

```bash
python benchmarks/sglang/compare_27b_runs.py results/before/tree32 results/after/tree32 --require-exact
```

The comparison checks the launch command, flags, input digest, submission
mode, pass order, request counts and output lengths. It pools tokens and
wall time per concurrency, reports median and p95 latency, and counts
requests with different verification counts. Pass, row and first differing
token indices start at zero. `--require-exact` prints the comparison and
exits nonzero if any output IDs differ. Check repeat launches of the same
build to measure variation from restarts and dynamic batching.

For time to first token, add ordered `--stream-probe CLIENTS TOKENS REPEAT`
options to both benchmark commands. For example, `--stream-probe 8 8 2
--stream-probe 8 128 4 --stream-probe 8 128 4` sends 20 short requests,
then two passes of 40 longer requests each. These probes use continuous
submission to `/v1/completions` after the timed `/generate` workload, even
with `--fixed-groups`. They record the arrival of the first token-bearing
chunk. Each probe starts again at the first input.

Add `--stream` to the comparison command to include those results and
apply `--require-exact` to the stream as well. The report groups probes by
client count, output length and requests per pass. It gives per-request
median, mean and p95 time to first token in seconds. Within each build,
`repeat_vs_first` compares token IDs from each equal-sized repeat against
the first pass of that workload. This helps distinguish variation within
a build from differences across paired runs. Earlier launches lack a
declared probe schedule, so only the observed pass order can be checked.

### Matched server restarts

Run each build in a fresh process and alternate startup order within
each host. Always pass the reference directory first, including when
the candidate ran first. Use one `--pair` per pair of restarts.

```bash
python benchmarks/sglang/compare_27b_restarts.py --mode stream \
  --pair host1 results/a1/tree32 results/b1/tree32 \
  --pair host1 results/a2/tree32 results/b2/tree32 \
  --pair host2 results/a3/tree32 results/b3/tree32 \
  --pair host2 results/a4/tree32 results/b4/tree32
```

Omit `--mode stream` to compare only the main passes. For the radix
benchmark below, use `--mode tree-core` and pass the Python and Rust
directories in that order. Each pair must use the same workload order.
The radix benchmark can shuffle that order between pairs.

The comparator pools tokens and wall time for each build. It also
reports the geometric mean of the candidate/reference ratios, weighting
each pair equally. The latency ratios compare per-launch medians and
p95s. With at least two pairs on every host it reports descriptive 95%
percentile intervals from 20,000 resamples of whole pairs within each
host (seed 20261214). These intervals describe restart variation on the
same prompts and machines. The `within_build` counts compare every two
restarts of the same build on the same host. They reuse observations and
are excluded from resampling. Check the actual builds, hardware, server
settings and launch order separately.

When the server returns verification counts, `request_verifications_s`
is the sum of `spec_verify_ct` over all requests divided by elapsed
client time. A single batched GPU step can contribute several counts.
Multiplying this rate by `tokens_per_verify` gives output tokens per
second. Check both factors when a throughput change coincides with
different outputs or batch composition. Neither measures kernel time.

### GDN tree kernels on Jetson Thor

Run these in the same Torch and Triton environment as the server. They
use synthetic inputs and require no model weights. Each compares the
original and tuned launch on CUDA graph replays with changing inputs,
then times interleaved samples. Bit differences fail the run.

Check the `compiler` field in the results. FlashInfer 0.7.4 on the
tested Thor image selected the system CUDA 13.0 assembler for the server.
The standalone Triton 3.8.0 default was CUDA 13.3. To reproduce that
server configuration, run the following commands with the CUDA 13.0
toolkit on `PATH`. If the server uses another assembler, select that
same binary for the benchmark.

```bash
export TRITON_PTXAS_BLACKWELL_PATH="$(command -v ptxas)"
python benchmarks/sglang/bench_tree_conv.py --seed 642 --out /tmp/conv.json
python benchmarks/sglang/bench_tree_finish.py --seed 42 --out /tmp/finish.json
python benchmarks/sglang/bench_tree_snapshot.py --seed 342 --out /tmp/snapshot.json
```

All three cover 16 and 32 nodes and batch sizes 1 through 8. Convolution
and GDN verification report microseconds **per layer**. Verification
includes preparation and the triangular inverse, with just the final
projection varied. The snapshot benchmark reports microseconds for **all
48 layers** in one in-place update. Use the paired server test above to
measure the combined effect on client requests.

### Python and Rust prefix cache backends

Use `bench_tree_core.py` with the same frozen input file and installed AX
build on both sides. This measures SGLang's cross-request radix index.
The AX candidate tree remains at 32 nodes. The Rust run needs a compatible
bundled SGLang extension. Both runs disable source builds and verify the
actual backend class in the server log. A fallback fails the benchmark.

```bash
for backend in python rust; do
  python benchmarks/sglang/bench_tree_core.py \
    --target "$TARGET" --draft "$DRAFT" --input-ids "$PROMPTS" \
    --backend "$backend" --out "$OUT/$backend" --seed 42 --repeats 3
done
python benchmarks/sglang/compare_tree_core.py "$OUT/python" "$OUT/rust"
```

Each run needs a new output directory. Reverse the startup order on the
next pair and use the same workload seed within a pair. The launcher uses
eight slots, 16,384 KV tokens, an 80-slot Mamba pool and a 256-token
tracking interval. It flushes the serving cache between trials. Each
trial streams eight requests with either one or eight concurrent clients.
The cold trial puts a different short input before a 1,024-token block.
The shared trial puts the block first, primes it outside the timed
interval, then appends the same short inputs. Each request must report
exactly 0 or 1,024 cached tokens, respectively. Compare backends within
each layout and output length. Responses and first-chunk lengths are
recorded alongside wall time and time to first token.

For a separate control, add `--fixed-groups` to both invocations of
`bench_tree_core.py`. Each trial submits the same eight inputs as a single
nonstreaming `/generate` batch, checking every cache hit and verification
count. The reported latency covers the whole group. Priming and flushing
remain outside the timed interval. Use the same two comparison scripts,
keeping these batches separate from the independent streaming runs.
Compare full output IDs and verification counts before attributing a
throughput difference to the index.

## Qwen4 native MTP3 reference run

`bench_qwen4_mtp3.py` compares native MTP3 on stock SGLang, AX Engine and
stock vLLM using the same pinned Qwen4 NVFP4 checkpoint and token-ID
prompts. Give it the two runtimes' Python interpreters. The driver launches
one local server per lane, excludes startup and warm-up, and records token
IDs, streamed latency and speculative metrics. `summarize_qwen4_mtp3.py`
validates the completed passes before generating a chart receipt.
[B200 settings and results](../../results/qwen4_b200_mtp3/REPORT.md)

## Stock and plugin baselines

The original baseline sweep used SGLang 0.5.23. These commands show that
historical setup.

```bash
source /root/venv-sgl/bin/activate          # uv pip install "sglang[all]==0.5.23"
GPU=0 PORT=30000 MODES="ar mtp3 mtp7" bash benchmarks/sglang/run_baselines.sh
GPU=1 PORT=30001 MODES="dflash dspark mtp5 mtp2" bash benchmarks/sglang/run_baselines.sh
python benchmarks/baselines/summarize.py results/track_a_baselines > results/track_a_baselines/REPORT.md
```
`READY_TIMEOUT` (seconds, default 1800) bounds the wait for each server to answer; Flash Next on
one Jetson Thor needed 3600. Each mode runs greedy without thinking and the model card sampling (temperature 1.0, top-p 0.95,
top-k 20) with thinking, on code (HumanEval), math (GSM8K) and chat prompts at concurrency 1, 8
and 32. Every mode sees the same 64 requests per set (prompt i, seed i). All modes run with
FlashInfer autotune and the radix prefix cache off, so the comparison uses one kernel policy
(autotune hangs for the DFlash draft graph on B200). DSpine is the exception: its plugin requires
the radix cache, so a sweep that includes `dspine` must set `RADIX_CACHE=1` for every mode
(`run_baselines.sh` refuses a mixed sweep otherwise). DSpine's plugin also accepts only the `fa3`
draft attention backend, which SGLang 0.5.22 supports on SM80..SM90 GPUs: on B200 the server does
not start (hang in draft graph capture; `NotImplementedError` from sgl-kernel without CUDA graphs),
so measured DSpine numbers need an H100/H200.

DSpine needs its own environment because the plugin pins SGLang 0.5.22:
```bash
git clone https://github.com/Tencent/DSpine && uv venv /root/venv-dspine && source /root/venv-dspine/bin/activate
uv pip install -e DSpine
GPU=0 PORT=30000 MODES="dspine" OUT=results/track_a_stage0 bash benchmarks/sglang/run_baselines.sh
```
Numbers from different SGLang versions are not compared with each other; Stage 0 re-measures every
baseline that enters a comparison on one version.

## Speculative decoding checks

| Entry point | Purpose |
|---|---|
| `bench_27b_nvfp4.py` | Fixed-output Qwen3.8-27B NVFP4 benchmark. Use `--verify-parity` to compare AX AR, tree 16 and chain 8 bit for bit. The historical `--verified-profile` launches AR and chain 8 with `AX_QUALITY_PROFILE=verified` and requires the qualified 0.5.23 stack. Use `--lanes stock8 replay8 tree16 tree32` for the GDN replay and tree-width comparison. Compare `replay8` with `replay8-kv-graph`, `replay8-kv-direct`, or `replay8-plan-reuse` to measure the experimental KV append and planning paths. Each timed replay pass saves optimized and fallback counts by live batch size in `passes.json`. |
| `ab_adaptive_width.py` | Throughput of chain-width policies on the same captured graphs, one server per lane: `w<W>` (fixed width), `table` (`AX_CHAIN_WIDTH_BY_BATCH`, `--table`, default `1:16,4:8`), `schedule` (`AX_CHAIN_SCHEDULE`, `--schedule`, default `16x31,8x1`) and `adaptive` (`--adaptive-env` for its settings). `--mixed-concurrency 1 2 4 8` repeats those request waves in one pass. `--env NAME=VALUE` applies to every lane. Without the verified profile the generated text differs between lanes, so use many distinct prompts (`--input-ids`, about 200) and `--repeat 1`. Check the server log for `max_running_requests is capped` when the GDN state cache lowers the limit. |
| `simulate_lattice_tree.py` | Offline pricing of chain widths and draft-tree shapes from an `AX_LATTICE=1 AX_LATTICE_TRACE=<file>` recording: `chain:W`, `tree:N[:C][:notail][:spine]` (the `tree_ops.beam_tree` rule without options, ax-engine's Metal rule with `4:notail`) and `oracle[:N]`, scored at each recorded anchor against the request's own greedy continuation. It first replays the logged route (chain drafts and accept lengths, tree accept lengths). `--cost POLICY=MS` projects tokens per second from measured round times |
| `tree_width_study.py` | Driver of the 2026-11-25 RTX PRO 6000 study: `trace` records per-family lattice traces for the tree (C1) and the width-16 chain (C1, C4); `replay` runs `bench_27b_nvfp4.py` lanes (`replay8`, `replay16`, `stock16`) per family at C1-C8; `lanes` serves AR, the one-request tree (`tree16`) and batched trees (`btreeK` fused, `btreeKn` native GDN; a trailing `s` adds `--shape-env`), saving outputs for exact-match checks. [Results](../../results/rtx_pro_6000_tree_width/REPORT.md) |
| `tune_tree_optuna.py` | Offline Optuna (TPE) search of the lattice tree shape (`AX_TREE_TEMP`, `AX_TREE_BRANCH_PENALTY`, `AX_TREE_TAIL`, `AX_TREE_LMAX`, `FC1_CHAIN_FIRST`) on `AX_LATTICE_TRACE` recordings, scored by `simulate_lattice_tree.py` at a fixed `FC1_TREE_N` (so the round time is fixed). Tunes on one half of the requests by hash and reports the other half per prompt family; the result still needs a GPU A/B (`tree_width_study.py lanes ... tree16s --shape-env ...`). Needs `optuna` |
| `run_stage1a.sh` | Qwen3.8-27B comparison with greedy, sampling and multi-user checks |
| `optuna_spec.py` | Optuna (TPE) tuning of the adaptive speculative-length policy on a running server: SGLang with ax-engine-sglang `AX_ADAPTIVE_LIVE`, or vLLM with ax-engine-vllm `AX_VLLM_ADAPTIVE_K`. `prompts` writes held-out tuning prompts, `tune` scores each policy by the geometric mean of output tok/s, `evaluate` runs the standard prompts with chosen policies. Requires `optuna` |
| `build_token_map.py` | Hot-token lists for `--speculative-token-map` from UltraChat and GSM8K training text plus special tokens; `--coverage ids.jsonl` reports how many generated tokens a list covers |
| `run_tree_plugin.sh` | Select and run SGLang stock and plugin lanes. Use `LANES="chain8n axreplay8"` for stock width-eight DFlash2 and AX accepted-prefix GDN replay. See the [profiling procedure](../../docs/decisions/2026-11-21-dflash-hotpath.md#stability-and-profiling-follow-up). |
| `run_paired.sh` | Repeat matched benchmark lanes for paired statistics |
| `run_trtllm_dflash2.sh` | TensorRT-LLM DFlash2 comparison |
| `bench_thor_v1_refresh.py` | Replays the frozen Tendem and Qwen4 workloads on one Thor with stock SGLang 1.0.0 and AX Engine 1.0.0, validating the actual server settings and recording all completed and failed lanes. Run on both hosts and use `summarize_thor_refresh.py` to compute equal-weight per-host means for matched, completed lanes. [Settings and results](../../results/thor_v1_refresh/REPORT.md) |
| `bench_thor_qsfp.py` | Measures idle interconnect goodput and RTT, then compares stock two-node PP2 AR on the management path and one dedicated QSFP lane in separate runs. Keep both Thor hosts free during either phase. [Reproduction and scope](../../results/thor_v1_refresh/REPORT.md#reproduce) |
| `run_edgellm_thor.sh` | TensorRT Edge-LLM 0.12.0 lanes on one Jetson Thor (`trtedge serve`): 27B NVFP4 and BF16 AR, MTP3, DFlash2 chain and DDTree 32, and Flash Next NVFP4 AR and MTP3 at C1 and C4. Each lane drops the page cache, builds or reuses engines, and runs the shared speed harness from a separate client environment. [Results](../../results/edgellm_thor/REPORT.md) |
| `token_identity.py`, `sampling_dist_check.py` | Collect and compare greedy IDs and sampled distributions |
| `mixed_requests_check.py`, `stress_multiuser.py` | Check mixed serving, cancellation and slot reuse |

The regression runner can compare a current checkout with an older checkout
that still stores its validation scripts under `track_l/`.
[Regression runner](../../scripts/check_model_regression.py)

Speed lanes default to FlashInfer attention and `flashinfer_cutlass` FP4 GEMMs.
Use `--attention-backend`, `--fp4-gemm-backend`, and `--kv-cache-dtype` to keep
all lanes on another compatible backend, for example `fa3`, `marlin`, and
`fp8_e4m3` on H200. Record the resulting `launch.json` with each measurement.

### AX Draft greedy parity

This recipe is for the historical SGLang 0.5.23 setup. The 1.0.0 plugin
rejects `AX_DRAFT_MODEL`.

```sh
python benchmarks/sglang/bench_27b_nvfp4.py --ax-draft-parity --eager-decode \
  --target "$target" --draft "$dflash2" --ax-draft "$ax_draft" \
  --input-ids "$holdout_ids" --out "$out/eager" --slots 8 --concurrency 8 8 \
  --repeat 4 --output-tokens 64 --kv-tokens 16384
```

Supply a JSON array of token-ID arrays. Each concurrent pass must contain
whole batches. The harness sends one ordered batch at a time, compares
target-only greedy at C8 with the serialized target, and compares each
speculative path with target-only at the same batch size. It exits
nonzero on any divergent token and saves the raw outputs. Rerun in a
separate output directory without `--eager-decode` to isolate decode CUDA
graphs, then add `--overlap` to measure overlap. This measures client
wall time and batch latency. CUDA phase attribution requires a separate
profiling run.

Use `--ax-draft-rows 2`, `4` or `8` to compare the same AX checkpoint
at different verification widths. DFlash2 remains at eight rows.

Record backend-matched training data from a target-only SGLang instance
with `--return-hidden-states-mode full`, radix caching disabled, and a
prefill chunk that covers the longest prompt. Record serially by default
or use `--batch-size` within the server's maximum running requests:

```sh
python benchmarks/sglang/capture_ax_draft_teacher.py --url http://127.0.0.1:30517 \
  --prompts "$prompt_jsonl" --output "$recording" --length 96 \
  --hidden-size "$hidden_size" --vocab-size "$vocab_size"
```

Each prompt has `id` and `input_ids`. The recording uses the same format
as AX Engine's `ax_draft_teacher` and `scripts/train_ax_draft.py`. Row zero
for each request is the last prefill feature paired with the first
generated token. Each later row is the feature that produced its token.

`--verified-profile` requires `ar` when selecting lanes explicitly. A
timed replay pass requires at least one optimized round and zero fallbacks
at the requested live batch size. The results also record smaller batches.
[RTX PRO 6000 validation and workload settings](../../results/rtx_pro_6000_hotpath_validation/REPORT.md)

## Qwen4 DFlash2 admission and token checks

Use the [Qwen4 launch recipe](../../ax-engine-sglang/README.md#qwen4-35b-a3b-with-dflash2).
Run one server at a time on the test GPU. Compare SGLang AR to itself at
concurrency one before comparing speculative runs. Record the launcher
arguments and the effective target and draft KV dtypes.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json ar-repeat.json \
  --tokenizer "$target" --stream-token-ids --max-tokens 16 --seed 42 --concurrency 1 1
```

The token stream mode works with the Qwen4 SGLang and vLLM builds that
return `token_ids` from `/v1/completions`; a server that ignores
`return_token_ids` fails with a message that says so. It records the first
differing generated token for each prompt relative to the first pass at the
same concurrency. Each complete request must return every token ID and a
matching usage count.

`ar-repeat.json` above is only the AR self-check. `--reference` needs a
receipt with the same prompts, pass order, output length and request seed,
so record the AR reference with the settings of the lanes it will be
compared with:

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json ar-reference.json \
  --stream-token-ids --seed 42 --concurrency 1 8 8 1 8
```

Pass `--reference ar-reference.json` to a DFlash2 lane to count
its outputs that differ from that AR receipt. Check whether the AR
receipt reproduces across server launches before treating it as an
exact-output reference. Record the per-request `seconds` alongside
throughput when a slow final request can dominate pass wall time.

To compare two saved streaming runs offline, supply the full planned pass order.
For an AR repeat, restart the same server configuration and record the second
run as `ar-restart.json` with the same benchmark arguments.

```bash
python benchmarks/sglang/compare_qwen4_runs.py ar-repeat.json ar-restart.json --concurrency 1 1
```

Each JSON entry pairs one measured pass across the two files. It reports
the count of complete token-ID matches and the first differing **generated**
token for each differing prompt (`output_position` starts at zero).
Throughput divides all measured output tokens by pass wall time. Mean
request time averages the 24 client-side durations from dispatch through
stream completion. Both include prefill and exclude the eight warmups.
The comparator validates the prompt hash, request indices, seed, token
limit and planned pass sequence. New receipts also store pass numbers.
For older receipts, repeated passes at the same concurrency rely on their
original file order. Check server arguments, build and hardware separately
when attributing a difference to a configuration change.

For a restart with a different planned order, specify both schedules.
The comparator validates each original receipt before pairing the first
occurrence of each concurrency with the first on the other side, then the
second with the second. Each pair retains both original pass numbers.

```bash
python benchmarks/sglang/compare_qwen4_runs.py ax-first.json ax-restart.json \
  --concurrency 1 2 4 4 2 1 --candidate-concurrency 4 2 1 1 2 4
```

`median_common_prefix_tokens` counts matching initial output IDs per prompt,
including the full output length for exact matches. Streaming receipts also
provide the pass's nearest-rank p95 TTFT and a histogram of how many token
IDs arrived in the first chunk. `median_paired_ttft_delta_s` is the median
of candidate minus reference TTFT for the same prompt. Pairing by occurrence
preserves concurrency while the earlier and later pass positions can have
different batch histories and temperatures.

Use the same target, BF16 KV caches, graph settings and eight slots in
both DFlash2 lanes. Launch one with the upstream eight-slot threshold,
`--min-free-slots-delay 2`, and the other with
`--min-free-slots-delay 1`. Alternate launch order across repeats and use
the same prompt file and pass order for both runs.

```bash
# Launch with --min-free-slots-delay 2 before the first run.
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json delay-default.json \
  --stream-token-ids --seed 42 --concurrency 1 8 8 1 8
# Restart with --min-free-slots-delay 1 before the next run.
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json delay-one.json \
  --stream-token-ids --seed 42 --concurrency 1 8 8 1 8 --reference delay-default.json
```

Compare output tokens/s, TTFT and TPOT with running requests, queue
depth, acceptance length and retractions from server logs or metrics.
The stream measures when token IDs reach the client. TPOT uses the
interval from the first to last token message divided by the number of
tokens delivered after the first message. It is missing when all tokens
arrive in one message. Use the same client mode on both arms.

### Replay the shared prefix at the first divergent token

Start stock SGLang AR with radix caching disabled. Use the frozen token-ID
prompt file from the streaming benchmark. This diagnostic sends native
`/generate` requests serially at temperature zero, seed 42, with EOS ignored
and four candidate log probabilities per output token.

```bash
python benchmarks/sglang/qwen4_prefix_probe.py collect prompts.json ar-prefix.json \
  --url http://127.0.0.1:30000 --indices 8 10 14
python benchmarks/sglang/qwen4_prefix_probe.py summarize ar-prefix.json
```

For each prompt, the collector makes six 16-token requests, finds the first
position where the emitted IDs differ, and appends the shared generated prefix
to the original input IDs. Six fresh requests predict one token at that
position. If all sequences match, it replays the first generated ID to probe
the second token. A difference at token one compares two initial predictions.
The collector checks the finish reason, input/output token counts and zero
cached tokens on every request.

The summary uses one-based generated token positions. `compared_token` is
the position actually replayed. `first_divergent_token` describes the
16-token trials and is null when all six match. A shorter archived prefix
can place the comparison earlier. New receipts contain both arms' input IDs.
Older receipts identify the base prompt by index. Each arm reports the emitted
ID counts, the range of top-two logprob gaps in nats and the number of tied
top scores. For each ID emitted by either arm, `candidate_scores` counts
how often it appeared in the top four and gives its observed gap from the
top score. An ID absent from every returned list has a null gap. These
observations apply to requests made with logprobs enabled.

## DFlash2 draft vocabulary subset

Use a local Qwen3.8-27B NVFP4 target and DFlash2 drafter with SGLang 0.5.23.
Set `ELIGIBLE_IDS` and `FALLBACK_IDS` to JSON arrays of token-ID lists.
Eligible prompts need their latest 64 IDs in `[0, 148352)` or
`[247936, 248320)`. Each fallback prompt must contain an ID from
`[148352, 247936)` in its last 32 tokens.

```bash
run=results/dflash_draft_vocab/raw/local
python benchmarks/sglang/ab_dflash_draft_vocab.py \
  --target "$TARGET" --draft "$DRAFT" --input-ids "$ELIGIBLE_IDS" \
  --fallback-ids "$FALLBACK_IDS" --check-sampling --concurrency 1 2 \
  --kv-tokens 4096 --output-tokens 128 --out "$run/ab"
python benchmarks/sglang/probe_dflash_draft_head.py \
  --target "$TARGET" --out "$run/head.json"
```

The serving benchmark runs both launch orders and requires subset graph
replay at each measured concurrency. Inspect `summary.json` for output
throughput, p95 latency, tokens per verify, exact outputs, and replay counts
by live and padded graph rows. Both lanes use the Python radix tree with
radix caching disabled.
The projection probe measures the checkpoint's NVFP4 head and top-k with
synthetic activations. For the Runpod comparison, use
`--concurrency 1 8 --kv-tokens 8192`.
[Thor-01, RTX PRO 6000 and B200 results](../../results/dflash_draft_vocab/REPORT.md)

To check a multi-client result against a controlled admission pattern, use
`--arrival-mode batch --concurrency 8 --repeats 5` in a fresh output
directory. Each group of eight pretokenized inputs goes to SGLang in one
`/generate` request. The next group starts when the previous group
finishes. The reported p95 uses the time to receive that batch response.
Check `decode_profile` for mean live requests, full-batch rounds, and
subset replays. Check `matches_against_first_order` for output
repeatability within each lane. The default `refill` mode launches
independent requests and refills as they finish.

The harness warms each timed concurrency before measuring. Add
`--graph-timing` to set `AX_DFLASH_BENCH_GRAPH_TIMING=1` in both
lanes. Each `c<N>.json` then records `graph_us`, the mean CUDA time of
each draft and verify graph call keyed by phase, live requests and
graph variant, and `host_us` for the subset eligibility check. Compare
the `native` and `ax-dflash-draft-vocab` draft rows inside the subset
lane, because they share one server. The timing adds overhead, so
take throughput from a separate run without the flag.

## DFlash2 FP8 verification tactics

`ab_fp8_verify.py` requires one RTX PRO 6000 or RTX 5090 with SGLang 1.0.0,
FlashInfer 0.7.4, and the AX plugin installed. Use local Qwen3.8-27B NVFP4
and DFlash2 checkpoints. Capture and qualify profiles separately for each
GPU model and runtime. Profiles from SGLang 0.5.23 and FlashInfer 0.7.2 are
not accepted by the 1.0.0 benchmark. Set `TUNE_IDS` and `EVAL_IDS` to JSON files
containing arrays of token-ID lists. Use distinct held-out evaluation prompts
and keep both files fixed across comparable runs.

```bash
c=8
run="results/fp8_verify_tactics/raw/rtx-c${c}"
python benchmarks/sglang/ab_fp8_verify.py capture \
  --target "$TARGET" --draft "$DRAFT" --input-ids "$TUNE_IDS" \
  --concurrency "$c" --out "$run/capture"
python benchmarks/sglang/ab_fp8_verify.py probe \
  --operands "$run/capture/operands" --out "$run/probe"
python benchmarks/sglang/ab_fp8_verify.py compare \
  --target "$TARGET" --draft "$DRAFT" --input-ids "$EVAL_IDS" \
  --concurrency "$c" --profile "$run/probe/profile.json" --out "$run/compare"
```

The historical RTX 5090 C8 run used `--context-length 2048 --kv-tokens 8192
--mem-fraction-static 0.94` for both server commands. The four supported
concurrencies are C6, C8, C12, and C16, which use 48, 64, 96, and 128 rows
when all clients are live. Capture defaults to four distinct layers per
projection. Check `probe.json` for
rejected kernels and paired timings. Run `compare` when the probe emits
`profile.json`. It starts a fresh server for each lane in both launch
orders and requires verified candidate graph replay at the requested live
batch size. `summary.json` records throughput, p95 request latency,
tokens per verify, exact output sequences, and graph coverage. Use
`--output-tokens 128` in a separate output directory for a short-output
comparison.
