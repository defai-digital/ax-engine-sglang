# Offline Qwen4 DFlash2 tuning

The [RTX 5090 retest](../results/qwen4_rtx5090_launch_safeguards/REPORT.md)
found a tie at four clients in the first pair and a 3.7% AX throughput loss
after restart. A fast single pass is not enough to select a launch default.
This pilot searches settings for one GPU at a time. It does not modify
serving defaults or install Optuna as a serving dependency.

On the RTX 5090, neither shortlisted configuration cleared both holdout
pairs. The width-four, three-bucket configuration lost 10.8% and 12.4% at
four clients. Width eight with four buckets gained 10.4% in one pair and
lost 1.8% in the other. The launch defaults remain unchanged.
[Full pilot and per-pair latency](../results/qwen4_rtx5090_optuna/REPORT.md)

## Pilot plan

1. Use the real `ax-defaults` route as the reference. It must resolve to
   width 4 and prefill buckets `32 64 128 256`. `GridSampler` enumerates the
   three other combinations of width 4 or 8 and the full or `32 64 128`
   bucket list without resampling. The RTX 5090 screens at four clients
   and RTX PRO 6000 at eight. Each screen trial uses fresh reference and
   candidate servers in alternating order and two timed passes per server.
2. Rank feasible candidates by candidate/reference end-to-end output tok/s
   at the primary concurrency. The rates are medians of the two passes.
   Incomplete streams and failed candidate startups do not rank. The p95
   TTFT guard is the nearest-rank p95 of the 48 timed requests per server and
   client count. By default the candidate must stay within 1.10× the paired
   reference p95. There is no early pruning based on one timed pass.
3. Freeze the first two feasible candidates before looking at the holdout.
   Run a separate ABBA block against `ax-defaults` for each, with two
   passes per server at one and the primary client count. Both adjacent
   pairs must clear the minimum primary-concurrency gain (3% by default)
   and the TTFT guard at both client counts. Report each pair separately.

The width and prefill flags are scoped to the benchmark's `ax-tune` route.
The runner checks for CUDA workers and an idle VRAM limit (512 MiB by
default), then verifies the owned listener, resolved `/server_info` settings
and actual prefill capture buckets before timing. It stops only its own
server group. A busy GPU, an unexpected listener or a reference failure
stops the study instead of producing a poor candidate score.

## Run on a dedicated idle GPU

Use a Linux environment with the pinned SGLang build, the AX package, and
the [same Qwen4 NVFP4 target and DFlash2 drafter](../results/qwen4_rtx5090_launch_safeguards/REPORT.md#test-setup).
Set `TARGET` and `DRAFT` to the local checkpoint directories. Prepare two
JSON files, each with exactly 32 distinct input token-ID lists, using the
target tokenizer. The first eight lists are warmups and the other 24 are
measured. Do not reuse the same input token sequence between files. Mix
representative short and longer prompts, including measured inputs in the
129–256 token range so the extra prefill bucket is relevant. Keep each
input plus the forced 128 output tokens within the profile context cap.
That length check does not prove a bucket was replayed or full-context
capacity was exercised. Include those cases in a separate capacity check
before considering any profile for production.

For a smoke or a reproducible pilot rather than a production traffic
sample, generate the supplied synthetic sets with the target tokenizer.

```bash
python benchmarks/sglang/qwen4_optuna_prompts.py "$TARGET" /workspace/data/qwen4-optuna-prompts
```

```bash
uv pip install -r benchmarks/sglang/requirements-optuna.txt
python benchmarks/sglang/tune_qwen4_optuna.py \
  --profile rtx5090 --target "$TARGET" --draft "$DRAFT" \
  --prompts /workspace/data/qwen4-optuna-prompts/screen.json \
  --holdout /workspace/data/qwen4-optuna-prompts/holdout.json \
  --out results/qwen4-5090-optuna
```

Select `--profile rtx-pro-6000` and a new output directory on the PRO 6000.
The launcher pins four slots and a 1,792-token cap on the 5090, versus eight
slots and a 2,048-token cap on the PRO 6000. Do not pool rates between cards.
Use `--screen-only --trials 1` for a two-launch smoke test. It reports no
qualified result and may use the original short prompts. Decide thresholds
and choose both workload files before running the full study. Use a new
output directory per run, including retries after an interrupted study.
To estimate reference variation, run `--calibrate` with `--prompts` set to the
workload of interest and a new output directory. It measures two fresh
`ax-defaults` servers and produces `calibration.json` without ranking anything.
Repeat on the same idle GPU, runtime, and prompts, then summarize the raw
receipts in chronological pair order.

```bash
python benchmarks/sglang/summarize_qwen4_calibration.py \
  results/qwen4-aa-pair-01 results/qwen4-aa-pair-02 results/qwen4-aa-pair-03
```

The summary checks for changed provenance, prompts and resolved settings.
It reports each launch and pair, plus the observed ranges. Those ranges
are not confidence intervals or an upper bound on future variation.
[RTX 5090 calibration follow-up](../results/qwen4_rtx5090_restart_variation/REPORT.md)

The [active/idle control](../results/qwen4_rtx5090_warm_state/REPORT.md)
separates ordinary pass warmup from additional serving work at unchanged
settings. It is a diagnostic, not an Optuna candidate or tuning result.
The [MoE backend follow-up](../results/qwen4_rtx5090_moe/REPORT.md)
compares one backend flag using the same harness. Native expert recordings
and Nsight captures run separately from the serving comparison.

The output includes the Optuna SQLite study, a readiness and measurement
receipt per server, observed prefill graph/eager counts (including warmup),
raw token streams, and a `summary.json` with screen
states and separate holdout pair results. `performance_qualified` means
only that a candidate cleared the specified paired throughput and latency
gates for that workload. Token matches, first streamed chunk sizes and
server-wide acceptance length are diagnostic. This pilot does not verify
exact output parity or quality and never exports a changed default. The
48-request tail measurement is a small sample, not a production tail SLO.
For workloads where exact matching is expected, `--require-exact-output`
also excludes any measured pair with a cross-route token-ID mismatch. It
does not replace a deterministic reference or validate general correctness.

Use a larger independent workload and a quality or deterministic-reference
check before changing a default. TPE is a reasonable later option for a
larger search space. The existing offline tree-shape tuner has a different
objective and does not replace these serving measurements.

[Design review brief](reviews/2026-12-05-qwen4-optuna-qa-brief.md) ·
[Optuna GridSampler documentation](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GridSampler.html)
