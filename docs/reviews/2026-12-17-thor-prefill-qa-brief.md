# Deterministic prefill and streaming disconnect checks on Thor

Read only the working tree. Do not edit files, execute code, contact
any devices or services, or delegate. Reply in Traditional Chinese.
Keep this review to the proposed serving changes.

## Reading order

1. Read the deterministic tree startup, node policy and long prompt
   sections in `results/thor_nvfp4_hotpath/REPORT.md`. Check the four
   relevant entries in
   `docs/reports/data/2026-12-17-thor-nvfp4/tendem-long.json` and
   `repeatability.json` in the same directory.
2. Inspect `benchmarks/sglang/run_tendem_thor.sh` and
   `ax-engine-sglang/tests/test_tendem.py`. Check the parser in
   `ax-engine-sglang/ax_engine_sglang/doctor.py`.
3. Read the checks in `benchmarks/sglang/stress_multiuser.py` and
   `benchmarks/sglang/mixed_requests_check.py`.

## Hardware evidence and questions

On the SM110 Qwen3.8-27B NVFP4 target with the Tendem mixed NVFP4
drafter we fixed 32 nodes, enabled deterministic inference and turned
off prefill chunks. SGLang 1.0.0 then captured no prefill graphs.
The server allows 4,096 tokens per request and eight running requests.
On 32 prompts up to 3,904 tokens, followed by 24 short prompts,
the measured C8 streaming rates were

| Variant | Long tok/s | p95 TTFT s | Short tok/s |
|---|---:|---:|---:|
| tcapOff, unchunked | 56.19 | 15.84 | 226.59 |
| tcap4096, same plus --max-prefill-tokens 4096 | 60.25 | 14.50 | 217.94 |
| tcap4096g, same plus 22 prefill graph sizes up to 4,096 | 59.89 | 14.52 | 239.71 |

All three starts matched 160/160 long and 120/120 short replies to
their streamed C1 references with matching C1 digests. The extra
graphs took 24.56 s and 2 GB. We are repeating the experiment with
graphs only up to 512 and 1,024. Assess setting a batch prefill
budget and explicit graphs in the dedicated deterministic launcher.
Preserve the throughput route and general defaults. Identify issues
that could affect memory, prompt admission, restart consistency and
the four-slot launch. Give a concrete promotion test.

Separately, real clients may close a streaming chat connection while
waiting for its next token. The existing cancellation gate sends an
explicit abort and requires a matching finish reason. What extra
evidence would a client disconnect check give? Propose a minimal
test that avoids claiming an unseen abort or complete pool reclamation
from coarse log counters.

## Answer format

List blockers in severity order with file and symbol references,
then recommend a specific configuration and validation steps.
Distinguish confirmed findings from hypotheses. Limit the reply to
500 words.
