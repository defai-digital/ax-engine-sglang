# Reviewing normal EOS comparisons on Jetson Thor

Review only. Read files in this checkout. Do not change files,
run code, contact a host or inspect any external receipt.
The question sets are private. Omit absolute paths.

The two Thor servers have different models and software. We
pair runs within one host. The first fixed 16-node and 32-node
Tendem trials scored 84/88 each with one individual loss, one
gain and 74 changed sequences. Smaller BF16 tiles on Qwen4 left
both output IDs and verification counts unchanged. A count can
change even if the total does not. We want usable failure modes
for these comparisons and an explicit limitation on earlier
answer receipts.

Read in order

1. `benchmarks/sglang/bench_thor_answers.py` including its new
   answer-key digest. Read `generation_result` in `stress_multiuser.py`
   alongside it for the returned-token contract.
2. The new `benchmarks/sglang/compare_thor_answers.py` and
   `ax-engine-sglang/tests/test_thor_answers.py`.
3. The section "Normal EOS and numerical answers on Thor" of
   `benchmarks/sglang/README.md`.
4. Look at `benchmarks/sglang/compare_qwen4_runs.py` only for
   comparison with the fixed-length client.

Respond in at most 250 words. Give a decision and list only
concrete correctness defects, misleading documentation or
important missing tests. Identify a file and a triggering case
for each. Prioritize misaligned or false-green comparisons,
normal and omitted stops, opposite score changes, reversed
submission order, AR controls and earlier scored data. The
scope is small, offline and independent of the runtime.
