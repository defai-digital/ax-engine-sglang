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
python benchmarks/sglang/bench_tree_finish.py --compare-inverse --seed 42 --out /tmp/inverse.json
python benchmarks/sglang/bench_tree_snapshot.py --seed 342 --out /tmp/snapshot.json
```

All three cover 16 and 32 nodes and batch sizes 1 through 8. Convolution
and GDN verification report microseconds **per layer**. Verification
includes preparation and the triangular inverse. The default comparison
changes the final projection. `--compare-inverse` holds the projection
fixed, checks every FP32 word of the in-place inverse and compares the
full GDN outputs after CUDA graph replays. This measures the optional
`AX_GDN_TREE_INVERSE=1` path. The snapshot benchmark reports microseconds for **all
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
| `run_tendem_thor.sh` | Launch the four- or eight-slot Qwen3.8-27B NVFP4 and mixed Tendem NVFP4 benchmark. Set `TARGET` and `DRAFT`, then run `bash benchmarks/sglang/run_tendem_thor.sh doctor 4` or `serve 4`. Use `8` for eight slots. |
| `bench_tendem.py` | Defaults to the release completions test. Use `--mode stream` for independent clients or `--mode fixed` for sequential groups on a radix-disabled server. Both use `/generate`, check cache and verification counts and save output IDs. `--family-range 32 56 --sequence 1 2 4 4 2 1` times 72 prompts per pass. Use `--autoregressive` on a target-only server. `--reference FILE` compares every pass to the file's first pass. `--require-exact` fails on any output ID difference, using the first timed pass if no file is supplied. [Thor NVFP4 recipes](../../results/thor_nvfp4_hotpath/REPORT.md) |
| `bench_btree_search.py` | Compares PyTorch and fused SM110 lattice search graphs on changing inputs, with optional `--trace` for a 15-position, top-16 `AX_LATTICE_TRACE` file. Only synthetic inputs contribute to CUDA event timings. |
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

### Cancellation during streaming

The usual `stress_multiuser.py` test sends cancellations at random times.
A request can finish while its cancellation is in flight. To check live
cancellation explicitly, run a second pass with `--abort-after-first-chunk`.
For every selected request the client asks for 512 tokens with EOS ignored,
waits for the first nonempty token chunk, cancels the request by ID, then
requires a terminal abort and a complete stream. Use prompts short enough
to fit the server's context with that budget. The server log supplies the
idle KV and recurrent state usage checks.

```bash
python benchmarks/sglang/stress_multiuser.py --base-url "$BASE_URL" \
  --server-log "$SERVER_LOG" --input-ids "$PROMPT_IDS" \
  --n-ref 12 --ref-tokens 64 --repeat-reference --n-stress 240 \
  --workers 12 --abort 0.7 --seed 42 --abort-after-first-chunk \
  --out "$WORK/live-cancel.json"
```

### Sustained streaming on Thor

Run this against a dedicated, warmed server on four or eight slots.
Use the same 32-entry Qwen4 holdout JSON or the Tendem release
directory containing the prompt IDs and family labels. The script
automatically fills all slots. It uses indices 8–31 for Qwen4 and
indices 32–55 in each Tendem family.

```bash
python benchmarks/sglang/bench_thor_sustained.py --qwen4 "$WORK/prompts/holdout.json" \
  --passes 40 --telemetry "$WORK/qwen4-sustained.json"
python benchmarks/sglang/bench_thor_sustained.py --tendem "$RECEIPTS" \
  --passes 28 --telemetry --require-exact "$WORK/tendem-sustained.json"
```

The default ports are 31857 and 30517 respectively. Use `--base-url`
to override them. The client streams 128 tokens per timed request,
records throughput, TTFT and output hashes, and checks 12 serial
64-token replies before and after the loop. A changed serial reply
fails the run. Use `--require-exact` for a deterministic server to
also fail if a live repeat differs from the first pass. The live
comparison uses the same number of clients on both sides.
`verification_counts` lists each timed request's verification count
in prompt order. Its sum is `verifications`. Compare the list across
passes to detect changes even when the sum and token IDs match.
The exact check continues to use output IDs.
`request_start_s` records when the client started each HTTP call
in seconds from the start of `measure_ids` timing. The pass offset
`start_s` is recorded just before that call and rounded to milliseconds.
`first_chunk_tokens`
counts the IDs in the first nonempty chunk per request.
`request_ttft_s` and `request_wall_s` use the same prompt order. They
measure seconds from the client starting the HTTP call until
the first nonempty token chunk and until the stream finishes,
respectively. Worker threads refill slots independently. Prompt
order need not match the order in which requests reach the server.
For the pooled p95, sort all request times and use rank
`ceil(0.95 * n)` starting at one. Each pass has its own p95
in milliseconds. With 24 prompts this is the second slowest
observation in that pass.

`--telemetry` samples the **client host** every ten seconds. Use it
when client and server share the same Thor. Each completed pass
updates a new JSON file. Only a completed test has a `passed` field.

### KV capacity at the context limit on Thor

Run the matching command on the same host as the dedicated server.
Set `SERVER_LOG` to a fresh log of this launch. Capture stdout and
stderr with normal scheduler logging and `PYTHONUNBUFFERED=1`. Keep
the log on the same inode for the duration of the test. Use the 32 Qwen4
holdout prompts or the Tendem release prompt directory from the
[sustained test](#sustained-streaming-on-thor).

```bash
python benchmarks/sglang/check_thor_capacity.py --qwen4 "$WORK/prompts/holdout.json" \
  --server-log "$SERVER_LOG" --require-exact "$WORK/qwen4-capacity.json"
python benchmarks/sglang/check_thor_capacity.py --tendem "$RECEIPTS" \
  --server-log "$SERVER_LOG" --require-exact "$WORK/tendem-capacity.json"
```

Use `--base-url` to change the local address. Add `--target-only` for
a matching server without speculation. Tendem uses examples 32–39
of each family. Use `--tendem-start 20` for examples 20–27.
The test checks ten sets of prompt lengths. Each set runs serially,
as a fixed batch and with reversed submission order. Two allow EOS
and use fixed batches in both orders. The other eight submit the
second pass to streaming workers. The last two stagger arrivals by
input index, so actual send order can differ from worker submission
order. The client records the delay, start, first nonempty event,
final data event, time to first token and total HTTP time for each
stream in `stream_times`, in input order. Event times use the group
clock. Individual latencies exclude the assigned delay.
`stream_overlap_s` measures how long every client had received data
and none had yet received its final event.

The client expects a context length of 1,792 for Qwen4 or 4,096 for
Tendem. On the [larger servers](../../results/thor_nvfp4_hotpath/REPORT.md#testing-8192-token-requests)
add `--context-length 8192`. This changes only the client workload
and the expected server setting. It leaves the running server alone.

The client checks KV and recurrent allocations in the log, counts
retractions and verifies that the server logged new prefill batches.
It samples `/v1/loads` every 120 ms plus RPC time. It requires an
observation of all slots running with the reported KV usage at
least as large as the sum of input lengths on each of four bursts
with EOS disabled. Usage can include generated tokens and reserved
pages. This check cannot identify which positions have been filled
for each request. The
occupancy check uses 64 and 128 output tokens at the default context
lengths and 128 and 256 at 8,192. The extra 64-token burst at 8,192
records occupancy separately. Missing a brief peak can cause a failure. It also checks
that serial runs peak at one request, the idle server releases all
KV tokens and the control reply repeats after a forced stop. The
record lists how often the two ordinary EOS cases ended before the
cap. Those counts can be zero.

Deterministic servers always fail on any concurrent change in output
IDs, finish reason or completion count relative to the serial run.
For throughput profiles omit `--require-exact` to record these
changes without failing. For instance, to measure the eight-slot
Tendem throughput server, run

```bash
python benchmarks/sglang/check_thor_capacity.py --tendem "$RECEIPTS" \
  --server-log "$SERVER_LOG" "$WORK/tendem-throughput-capacity.json"
```

The JSON records hashes and the first difference per changed reply.
For a metadata-only difference the offset equals the output length.

### Normal EOS and numerical answers on Thor

Use `bench_thor_answers.py` on a dedicated four- or eight-slot server
with seed 42 and the radix cache disabled. The local `items.json` is
an array of objects with a unique `id`, `task`, `question` and numeric
`expected` answer. The client selects `gsm8k` and `python-trace` in file
order and applies the target chat template with thinking disabled.
It never runs generated code. Choose a multiple of the slot count
and allow 1,536 output tokens after every input.

```bash
python benchmarks/sglang/bench_thor_answers.py "$WORK/items.json" "$TARGET" \
  "$WORK/qwen4-eos.json" --base-url http://127.0.0.1:31857 --trust-remote-code
python benchmarks/sglang/bench_thor_answers.py "$WORK/items.json" "$TARGET" \
  "$WORK/tendem-eos.json" --base-url http://127.0.0.1:30517 --reverse
```

Use the matching local `TARGET` directory for each server. Pass
`--trust-remote-code` only for a trusted checkpoint requiring custom
tokenizer code. Each run warms and times two patterns, first fixed
groups of prompts in one HTTP call per group and then independent
requests that refill slots. Use `--reverse` on the second start to
swap that order. A group latency covers **all** replies in the group.

Use a new output file for the target alone and for each speculative
launch. Check that `prompt_sha256` and the ordered question IDs match
before comparing the `sha256` of each output token sequence. Also
check `answer_key_sha256` before comparing grades. The prompt IDs
do not include expected answers. The
`strict` score requires the expected number plus a single `####`
marker on the final line. A correct number elsewhere can get credit
under the more permissive `correct` score. The client reports both
requests per minute and tokens per second since lengths can differ.
The count and hash cover returned IDs. An `omitted_stop` flag marks
an EOS response whose reported count includes one unreturned token.
The reported count must still fit the cap, and the client rejects
an empty output even if the server omitted an immediate stop token.
The saved `server.prefill_graph_sizes` comes from the resolved graph
configuration when available. On Tendem, `speculative_num_draft_tokens`
in the response counts verification nodes, typically 32. The launcher
requests 16 draft positions.
[Protocol, input fingerprint and results](../../results/thor_nvfp4_hotpath/REPORT.md#time-to-finish-88-questions)

Compare two saved runs offline. Use the same ordered question set,
slot count and cap. The client pairs fixed groups with fixed groups
and refill with refill, including when one run used `--reverse`.

```bash
python benchmarks/sglang/compare_thor_answers.py "$WORK/before.json" "$WORK/after.json" \
  --require-exact --require-counts --no-score-loss
```

With no flags, the command reports differences without failing on
them. Invalid or misaligned inputs exit with status 2. A requested
check that fails on either paired pass prints the comparison and
exits with status 1.

* `--require-exact` checks output token hashes, visible lengths,
  finish reasons and omitted stop flags. The saved hashes cannot
  locate the first changed token.
* `--require-counts` checks each question's verification count.
  Omit it for a target-only control.
* `--no-score-loss` checks both scoring rules per question. An
  improvement elsewhere cannot cancel a lost answer. Omit it
  for unscored prompts and older receipts without an answer key
  digest. The flag requires matching keys. New scored runs hash
  the ordered numeric answers, treating `5` and `5.00` alike.
  Different answer keys fail validation. An older scored run
  still supports a descriptive comparison of recorded scores with
  `answer_key_verified: false`. Check the original inputs first.

The `fixed_to_refill` section reports differences within each run
separately. The flags apply only to comparisons across runs.
Check the recorded execution order for possible warmup effects.
The rate change uses completed requests per unit time. Inspect
token counts and changed server settings before interpreting a
gain. A fixed-mode RPC includes a whole group of replies.

For questions without a numeric answer key, use a JSON array of
objects with `id` and `question`. The following run uses every question
as supplied, with the same chat template and no grading instructions.
It reports replies that reach the output limit. Choose a limit of at
least two tokens that fits after the longest prompt.

```bash
python benchmarks/sglang/bench_thor_answers.py "$WORK/questions.json" "$TARGET" \
  "$WORK/timing.json" --base-url http://127.0.0.1:31857 \
  --unscored --max-tokens 768 --trust-remote-code
```

For each run keep the launch arguments, relevant AX settings and server
log alongside the timing file. The client sees resolved SGLang settings.
Only the server log can confirm whether a particular AX kernel or graph
was used. Compare finish reasons as well as lengths and token hashes.

### Closing HTTP streams and reusing slots

On a dedicated four- or eight-slot server with the radix cache off,
compare three ways of sharing a 512-token generation with other clients.
The direct control submits 64-token requests alongside it. A second
control lets short chat streams finish before submitting the same
requests. The third closes the chat connections after two nonempty
deltas, without calling the abort API. The script runs four rounds of
each and polls `/v1/loads`. Supply the same JSON token-ID prompt array
used by the server tests. The test uses the rows starting at index 8.

```sh
python benchmarks/sglang/check_stream_reuse.py "$PROMPT_IDS" "$WORK/reuse.json" \
  --base-url "$BASE_URL" --model qwen --require-exact
```

For mixed traffic, add `--sampled-peers` to sample the chat streams
at temperature 0.8, top-k 20 and top-p 0.9. The survivor and replacements
stay greedy. Every chat wave must fill all slots and each replacement
must receive a token before the long reply ends. Used tokens must
return to the initial idle count after every wave. Serialized checks
before and after the test must match. Use
`--require-exact` on the deterministic profile to fail on any live
token-ID difference as well. Without it the report still records the
first difference. A server becoming idle cannot confirm the finish
reason on an already closed connection.

### AX Draft greedy parity

This recipe is for the historical SGLang 0.5.23 setup. The plugin rejects
`AX_DRAFT_MODEL` on SGLang 1.0.x.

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

### Tendem repeatability on Jetson Thor

Use the 1.0.0 image on one Thor with the Qwen3.8-27B NVFP4 target
and the mixed Tendem NVFP4 draft checkpoint. In a clean shell run

```bash
export TARGET DRAFT
bash benchmarks/sglang/run_tendem_thor.sh doctor 8 deterministic
bash benchmarks/sglang/run_tendem_thor.sh serve 8 deterministic
```

The repeatability claim covers greedy-only batches eligible for
tree verification. A sampled request switches the batch to a chain
and can change [a greedy request already in flight](../../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-sampled-peers).

Keep the original matrix tiles on Tendem. The
[paired comparison](../../results/thor_nvfp4_hotpath/REPORT.md#why-tendem-kernel-gains-did-not-reach-clients)
found that most of the BF16 projection already ran alongside
a longer CUTLASS kernel. All four eight-client runs were slower
with smaller tiles.

For clients that mix greedy and sampled requests, restart with
`bash benchmarks/sglang/run_tendem_thor.sh serve 8 mixed`. The
`mixed` profile keeps the width-eight DFlash2 chain active for every
batch. It uses GDN replay and applies the greedy argmax tie rule to
greedy rows in the mixed selector. Compare against a fresh serial
reference from this profile. The chain, the tree and the target alone
can all produce different answers.

Omitting the profile selects `throughput`. All four profiles use
a 4,096-token context. The larger KV pools include space for
speculative verification before a request finishes.

| Profile | Nodes | Page size | Prefill chunk | Prefill budget | KV positions per slot |
|---|---|---:|---:|---:|---:|
| `throughput` | 32, then 16 from batch five | 1 | 512 | Runtime default | 4,160 |
| `deterministic` | 32 | 64 | 1,024 | 16,384 | 4,608 |
| `deterministic-unchunked` | 32 | 1 | Off | 1,024 | 4,160 |
| `mixed` | Chain of 8 | 64 | 1,024 | 16,384 | 4,608 |

The two deterministic tree profiles and `mixed` request Triton
attention. Both 1,024-token chunk profiles capture 17 prefill
graph sizes, including 2, 4, 8 and 16
to handle short final chunks. The unchunked command keeps the 13
sizes from 32 to 1,024. A single unchunked prompt can exceed its
scheduling budget. The throughput profile respects tuning overrides.
Unset `AX_BTREE_NODES_BY_BATCH`, `FC1_TREE_N` and `AX_TREE_TEMP`
for matched runs. With `FC1_TREE_N=64` the launcher budgets 128
extra KV positions per slot and the automatic batched-tree selection
for 16/32 nodes no longer applies. Each profile requires automatic
defaults and rejects conflicting replay, tree sampling, chain scheduling,
attention and slot settings. The deterministic tree profiles also
reject tree scoring or ordering overrides. The mixed profile needs
a clean shell without tree or lattice settings. Use the general
launcher to tune those separately.
Check the [page comparisons](../../results/thor_nvfp4_hotpath/REPORT.md#full-occupancy-on-a-second-tendem-prompt-set)
and [capacity tests](../../results/thor_nvfp4_hotpath/REPORT.md#occupancy-at-the-context-limit)
before tuning the KV pool.

For a mixed server, use a second shell with the release prompt
receipts and a fresh output directory. Keep the server idle between
checks.

```bash
python benchmarks/sglang/check_tendem_mixed.py "$RECEIPTS" "$WORK/mixed.json" --sampled-control
python benchmarks/sglang/check_stream_reuse.py "$RECEIPTS/release-prompts.ids.json" \
  "$WORK/turnover.json" --sampled-peers --require-exact
```

The first client compares 128-token greedy replies against C1 for
five types of companions in both submission orders. Add
`--expect tree` to test the deterministic tree or `--expect target`
for a deterministic target-only control. The chain settings alone
cannot show whether the selector ran. For a local chain with a
dedicated, append-only server log, add
`--server-log "$LOG" --expect-selector on` to check the allocation
sizes, startup note, first mixed call and retractions. Use `off` for
a control without the wrapper. Write combined server stdout and
stderr to a new log for each launch.

`--sampled-control` records sampled-only hashes **after** the audit.
The preceding mixed requests can change the RNG state. To compare
the same request history, restart the server and run this first.

```bash
python benchmarks/sglang/check_tendem_mixed.py "$RECEIPTS" "$WORK/seeded.json" \
  --sampled-only fresh --server-log "$LOG" --expect-selector on
```

Repeat with a new process, output path and server log. Use
`--sampled-only primed` on another clean start to add one preceding
sampled batch. Both modes run the same three sampling passes twice
and report agreement separately. A sampled-only check expects no
mixed calls. Its exit code covers the protocol, idle state and any
requested log checks. The hashes are measurements of repeatability.

The second client in the first example checks
greedy requests that outlive sampled streams, replacement requests
and idle state after each wave. See the
[mixed profile results](../../results/thor_nvfp4_hotpath/REPORT.md#tendem-with-a-fixed-chain).

For a single-server repeatability check, use a separate
client shell and the Tendem release prompts.

```bash
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/stream.json" \
  --mode stream --family-range 32 56 --sequence 1 4 6 8 --require-exact
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/fixed.json" \
  --mode fixed --family-range 32 56 --sequence 8 6 4 1 \
  --reference "$WORK/stream.json" --require-exact
```

The first timed stream pass supplies the reference in this example.
The client checks the response IDs of fixed batches and records the
first differing token position for each changed reply. For two
speculative passes it also records `verification_differences`, with
the prompt index and both counts for each change. Check this list
even if `median_paired_verification_delta` is zero. The tree size
can change with the batch, so only ID differences fail
`--require-exact`. The files contain generated token IDs.
Keep these receipts local. For a
target-only reference, see the
[comparison commands](../../results/thor_nvfp4_hotpath/REPORT.md#comparing-greedy-outputs-to-the-target-alone).

For the 4,096-token server, repeat with the
[long prefill workload](../../results/thor_nvfp4_hotpath/REPORT.md#long-prompts-on-the-tree-server).
It fills four groups of eight from 32 held-out prompts. The client
drains each group before the next and saves rows in the original
prompt order so both submission orders share a reference.

```bash
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/long-stream.json" \
  --mode stream --sequence 1 8 --max-tokens 64 --prefill-boundaries forward --require-exact
python benchmarks/sglang/bench_tendem.py "$RECEIPTS" "$WORK/long-fixed.json" \
  --mode fixed --sequence 8 --max-tokens 64 --prefill-boundaries reverse \
  --reference "$WORK/long-stream.json" --require-exact
```

To test the last 64 tokens of the context, replace
`--prefill-boundaries` in both commands with `--fill-context` and use
new output files. The client resizes the first eight held-out prompts
to 4,032 tokens each. With `--max-tokens 128` it uses 3,968 instead.
Use `--sequence 1 4` and `--sequence 4` on a four-slot server.
Review `Retract requests` in the server log and `/v1/loads` during
the concurrent pass. Client concurrency alone does not establish that
all prompts were resident together. Keep the context at 4,096 when
comparing pool sizes. Run the [capacity check](#kv-capacity-at-the-context-limit-on-thor)
to measure occupancy automatically.

### Qwen4 throughput tuning on Jetson Thor

In the Qwen4 day-0 image, set `TARGET` and `DRAFT` to the NVFP4
target and its BF16 DFlash2 checkpoint. For a local eight-slot server run

```bash
bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8
```

Omit `8` for four slots. The shortcut uses width six at four slots and
width four at eight. It pins Triton draft attention, stable HC,
short-context QSA, the draft subset and bounded prefill graphs,
overriding inherited sweep parameters. The draft uses the full head
for ineligible batches. The target always checks the full vocabulary.
The Qwen4 subset requires SGLang `0.5.24.dev1+gcd1dc28` for both
FlashInfer and Triton draft attention. Both Thor shortcuts reject
`AX_GDN_CHAIN_REPLAY=1`, `AX_NVFP4_VERIFY_PARITY=1` and
`AX_QUALITY_PROFILE=verified`.
Throughput tuning can change greedy replies. Use the deterministic
command below for repeatability.

The draft width that maximizes short streaming throughput can differ
from the best choice for a complete answer. To try a single width
while keeping the other shortcut settings, pass `--width` after an
explicit slot count. The range is two through eight.

```bash
bash benchmarks/sglang/run_qwen4_5090.sh thor-throughput 8 --width 8
```

In the [88-question comparison](../../results/thor_nvfp4_hotpath/REPORT.md#throughput-draft-width-with-normal-eos),
eight clients refilling at width eight took 37.45 s, down from 46.14 s
at width four. They generated 5.1% fewer tokens at a 16.9% higher rate.
Both scored 87/88, and only 11 of 88 width-eight outputs matched every
target-only token. Recheck reply quality after changing width.

Use a clean shell for `ax-tune`. To change more than the width, start
from this equivalent of the default eight-slot throughput command.

```bash
QWEN4_BENCH_PROFILE=thor QWEN4_TUNE_SLOTS=8 QWEN4_TUNE_WIDTH=4 \
  QWEN4_TUNE_PREFILL=bounded QWEN4_TUNE_DRAFT_ATTENTION=triton \
  AX_QWEN4_STABLE_HC=1 AX_QSA_SHORT_CONTEXT=1 AX_QSA_STABLE_TOPK=0 AX_DFLASH_DRAFT_VOCAB=1 \
  bash benchmarks/sglang/run_qwen4_5090.sh ax-tune
```

The `ax-tune` prefill graph sizes start at 32 and double through
128 for `small` and 256 for `bounded`. On Thor, use
`QWEN4_TUNE_PREFILL=1024` or `2048` to extend the sequence through
that many tokens per batch. The context limit stays at 1,792
tokens per request. Changing graph sizes costs startup time and
memory and may change greedy replies. Measure both output tokens
per second and the first-token latency distribution on your inputs.
Both Thor shortcuts use `bounded`. In the
[eight-slot holdout test](../../results/thor_nvfp4_hotpath/REPORT.md#eight-slot-prefill-choices-in-the-launcher),
extending capture through 2,048 tokens raised throughput from 205.27
to 219.15 tok/s. It also increased p95 time to first token and dropped
the numerical score from 87/88 to 85/88.

### Qwen4 deterministic inference on Jetson Thor

Use a single Thor with the Qwen4 day-0 SGLang image. Set `TARGET` and
`DRAFT` to the RadixArk Qwen4-35B-A3B NVFP4 and BF16 DFlash2
checkpoints. Start with the draft vocabulary optimization off.

```bash
export TARGET DRAFT
bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic
```

This chooses the four-slot Thor benchmark with width eight, the trained
draft block size. Set `QWEN4_TUNE_WIDTH` to an integer from two through
eight to override it. This shortcut clears inherited stable HC, short-context QSA,
stable Top-K and draft attention overrides. It rejects an enabled
draft subset, `AX_AUTO_DEFAULTS=0` and forced DeepGEMM for the
batch-invariant matmul. It uses bounded prefill graphs and passes
`--enable-deterministic-inference`. AX resolves the attention, MoE and
batch-invariant matmul settings. The default draft backend is Triton.
The target still uses FlashInfer. Pass `thor-deterministic auto` to use
SGLang's draft backend choice or `thor-deterministic flashinfer` to
request FlashInfer explicitly. For eight slots use
`thor-deterministic triton 8` or `thor-deterministic auto 8`.
These explicit arguments prevent
a previous speed sweep from changing the backend or slot count.
The draft width still follows `QWEN4_TUNE_WIDTH`. The launcher reports
the width and `AX_DFLASH_MIXED_GREEDY` value on stderr. Leave the latter unset
for the native selector. To apply greedy tie ordering when sampled
requests share the batch, opt in at width four or eight.

```bash
AX_DFLASH_MIXED_GREEDY=1 QWEN4_TUNE_WIDTH=4 \
  bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8
```

For the experimental BF16 tile comparison, alternate the launch below
with the same command after changing `AX_THOR_BF16_TILES` to `0`.
Use width four or eight. Check the server log for
`AX_THOR_BF16_TILES selected qwen4_tiles` on the enabled run.

```bash
AX_THOR_BF16_TILES=1 QWEN4_TUNE_WIDTH=8 \
  bash benchmarks/sglang/run_qwen4_5090.sh thor-deterministic triton 8
```

The following GPU check runs in a separate process with the installed
plugin and SGLang. Stop the server first. It compares the original
kernel with the patched ATen path by BF16 bits on eager execution and
graph replays. It also checks the fallback outside the measured sizes.

```bash
SGLANG_PLUGINS=benchmark-no-plugins python ax-engine-sglang/tests/gpu_thor_bf16.py \
  --output "$NEW_RECEIPT" --seed 43
```

In the client shell, select the same slot count for the concurrency sweep.

```bash
QWEN4_BENCH_PROFILE=thor QWEN4_TUNE_SLOTS=8 \
  bash benchmarks/sglang/run_qwen4_5090.sh bench "$PROMPTS" "$RECEIPT"
```

For mixed traffic use the pinned holdout prompts and match the running
server's slot count. The DFlash2 check requires block verification,
width 4 or 8, a FlashInfer target and a Triton or FlashInfer draft.
Confirm the selector flag separately in the server's launch log.
Pass `--autoregressive` on a target-only server or
`--workload screen` for the other pinned prompt set.

```bash
python benchmarks/sglang/check_qwen4_mixed.py \
  "$WORK/prompts/holdout.json" "$WORK/mixed.json" --slots 8
```

The client first issues each measured greedy prompt alone. It then
groups three greedy prompts per companion and reverses the submission
order within each group. The companions use greedy decoding, top-k 20
with top-p 0.9, unrestricted sampling, the same top-k 20 setting for
just four tokens, and top-k 2. The check compares all 128 greedy token
IDs and exits with status 1 on a difference. It records the first
differing position and the hashes of the measured sequences. This
test does not assess the distribution of the sampled responses.

To isolate sampling, add `--sampled-only fresh` on a newly started
server using seed 42 and a fresh output path. The client skips all
greedy and mixed requests. It submits three sets of 24 sampled
requests twice and records how many full sequences repeat. For the
history control, restart and use `--sampled-only primed` with a new
output path. This runs one extra sampled batch first. Compare the
same pass numbers and slot counts between starts.

[Thor results and commands](../../results/thor_nvfp4_hotpath/REPORT.md)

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

Check that `/server_info` reports `disable_radix_cache=true` on
each Thor server before measuring. The Qwen4 completions client
cannot establish a cold prefix from token IDs alone.
On a speculative SGLang server that supports
`return_spec_tokens_details`, add `--verify-counts` to measure how
many verification rounds each request used in the same HTTP pass.

```bash
python benchmarks/sglang/bench_qwen4_dflash2.py prompts.json counts.json \
  --url http://127.0.0.1:31857/v1/completions \
  --stream-token-ids --verify-counts --seed 42 --max-tokens 128 --concurrency 2 4
```

The client expects one positive `spec_verify_ct` per stream, so omit
the flag on target-only servers or requests that finish at prefill.
`request_verifications` sums those counts. `tokens_per_verify` divides
all returned tokens by that sum. A batched verification can contribute
to several requests. Use a GPU trace for individual step durations.
`compare_qwen4_runs.py` rechecks both totals against the per-request
counts. When both runs include counts, it also reports the median
per-prompt change in verifications (candidate minus reference).
Check `verification_differences` for each prompt whose count changed.
An empty list means all counts matched. A zero median can hide opposite
changes between prompts. The comparison omits both fields when either
run lacks counts.
You can still compare output IDs to a target-only run without counts.
[Thor results at partial occupancy](../../results/thor_nvfp4_hotpath/REPORT.md#qwen4-at-half-occupancy)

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

## Agent requests with long cached contexts

The published tables use short greedy prompts with the radix cache off.
AX Code sends another kind of request. This script counts it from AX
Code's local event log. It opens the databases read-only and prints
counts only.

```bash
python benchmarks/sglang/axcode_tree_eligibility.py
```

Agent requests are usually sampled, so by default they get chain rounds (on a
Jetson Thor only past 65,536 tokens of context), and they read most of a long
context from the cache.

`bench_agent_context.py` measures that shape with one client on
Qwen3.8-27B NVFP4 with DFlash2 and the radix cache on. It compares stock
SGLang, `--ax-auto` with `AX_TREE_SAMPLING=0`, and the same with
`AX_TREE_SAMPLING=1`, both without a context limit for trees, at
temperature 0.55, at 1.0 and greedy. Each session loads 98,304 tokens of
SGLang's own source once and continues from them for six turns.
No results are recorded yet.

All servers run with `--hybrid-cache-checkpoints-level 3`. With SGLang
1.0.1's default of 2, a request that branches from an already continued
context prefilled all 98,304 tokens again on a Jetson Thor.

Download the target and the drafter first: the servers start offline.
Run the route check before the timed run. It records every round, so its
times are not speed measurements. It fails if a setting does not get the
expected tree or chain rounds.

```bash
python benchmarks/sglang/bench_agent_context.py routes --out results/agent_context/raw/routes
python benchmarks/sglang/bench_agent_context.py run --out results/agent_context/raw/run
python benchmarks/sglang/bench_agent_context.py summarize results/agent_context/raw/run
```

On a Jetson Thor add `--server-arg=--mem-fraction-static=0.70
--server-arg=--max-mamba-cache-size=128
--server-arg=--max-total-tokens=262144` to `routes` and `run`. The script
stops the server there when less than 12 GB of host memory is free.
AX Engine 1.1.0 also needs `--server-arg=--attention-backend=flashinfer`
there. Without it the AX lanes run
[Triton attention](../../ax-engine-sglang/README.md#attention-backend-on-jetson-thor).

Repeat the same `run` command after an interruption: finished lanes are
kept. `--sessions 2 --turns 2 --rounds 1` with another `--out` gives a
short trial for estimating the full run time. Add `stock16` to `--lanes`
to include stock SGLang's 16-token draft block. The summary reports turn
time, time to first token, decode rate, accepted tokens, cached share and
GPU memory. Check the lowest cached share: a small value means a turn
had to prefill its context again.

### Tree against chain by context length

`bench_tree_crossover.py` runs every prompt as tree and as chain rounds on one
server behind the same cached context and reports the difference for each
context length. `run --native` measures the usual sampled chain rounds, to check
the chain that the first run uses. `run --defaults` runs the launch defaults
alone, so the tree column shows the route the server picks. `--prompts` takes token-ID
lists with the chat template and `--families` one family name for each.

```bash
python benchmarks/sglang/bench_tree_crossover.py run --out results/tree_context_crossover/raw/full --prompts prompts.ids.json --families prompts.meta.json
python benchmarks/sglang/bench_tree_crossover.py summarize results/tree_context_crossover/raw/full/result.json
```

On a Jetson Thor add the same three `--server-arg` options as above. Results:
[tree and chain by context length](../../results/tree_context_crossover/REPORT.md).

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

For Qwen4 on Thor, set `TARGET` and `DRAFT` to the RadixArk NVFP4 target
and BF16 DFlash2 drafter. Use the Qwen4 day-0 image and an installed AX
plugin. This option uses the four-slot Thor profile in
`run_qwen4_5090.sh` with stable HC, short-context QSA, BF16 KV and
native block verification. The launcher opts into the day-0 build.
Both launch orders use the same width. Add `--thor-draft-attention triton`
to test the same two heads with Triton draft attention. This maps to
`QWEN4_TUNE_DRAFT_ATTENTION=triton` for `ax-tune` on Thor. Target
attention stays on FlashInfer. Use a fresh directory for each run.

For eight concurrent clients, add `--thor-qwen4-slots 8` and use
`--concurrency 4 8`. The equivalent launch environment is
`QWEN4_BENCH_PROFILE=thor QWEN4_TUNE_SLOTS=8` with `ax-tune`. This
captures decode sizes through eight, doubles the token budget to 16,384
and admits a waiting request when a single slot opens. The different
batches can change greedy output. `thor-deterministic` ignores the slot
environment variable and defaults to four slots.

```bash
python benchmarks/sglang/ab_dflash_draft_vocab.py \
  --thor-qwen4-width 8 --target "$TARGET" --draft "$DRAFT" \
  --input-ids "$ELIGIBLE_IDS" --fallback-ids "$FALLBACK_IDS" \
  --check-sampling --concurrency 1 2 4 --out "$run/qwen4-width8"
```

With multiple clients, `--check-sampling` checks a sampled request alone
and paired with a greedy request. Only the greedy remainder can use the
subset once the sampled request finishes.
[Thor NVFP4 measurements](../../results/thor_nvfp4_hotpath/REPORT.md#draft-vocabulary)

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

`ab_fp8_verify.py` requires one RTX PRO 6000 or RTX 5090 with SGLang 1.0.1,
FlashInfer 0.7.7, and the AX plugin installed. Use local Qwen3.8-27B NVFP4
and DFlash2 checkpoints. Capture and qualify profiles separately for each
GPU model and runtime. Profiles from earlier SGLang and FlashInfer versions
are not accepted. Set `TUNE_IDS` and `EVAL_IDS` to JSON files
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
