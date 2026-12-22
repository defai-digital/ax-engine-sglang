# Jetson Thor repeatability and launch interface

Read the working tree only. Do not edit files, contact the network,
connect to a device, or run experiments. Ignore unrelated changes.

## Reading order

1. Read the Qwen4 deterministic, Tendem launcher and sustained serving
   sections in `results/thor_nvfp4_hotpath/REPORT.md`.
2. Read `benchmarks/sglang/run_qwen4_5090.sh`,
   `benchmarks/sglang/run_tendem_thor.sh` and their tests in
   `ax-engine-sglang/tests/test_qwen4_optuna.py` and `test_tendem.py`.
3. Under `ax-engine-sglang/ax_engine_sglang/`, inspect
   `defaults.py` (especially attention declaration and the batched node
   table), `ax_chain.py` round selection, and `doctor.py`.

## Additional evidence

On Thor-01, the pinned Qwen4 day-0 build with deterministic inference,
FlashInfer target and Triton draft attention retained the same 24 greedy
holdout answers across widths 4, 6, 8, four and eight slots and client
counts C1–8 in the report. The shortcut now accepts a separate explicit
backend and slot count. Its inherited settings are cleared.

On Thor-02 with SGLang 1.0.0, the Tendem throughput launcher uses Triton
and replay. It uses 32 nodes up to B4, 16 at B5–8. A diagnostic run
added deterministic inference and explicitly set Triton attention,
which also leaves all batches at 32 nodes. It set the DeepGEMM override
to zero, as in Qwen4. C1 and C4 agreed on all 24 screen prompts.
C8 agreed on 23 streamed and 21 fixed-group replies compared with C1.
Comparisons with other node counts and repeated loads are pending.

## Answer format

In at most 350 words recommend whether, and under what measured gates,
to expose a Tendem stability setting. Address scoped launch arguments,
preserving explicit settings, interactions with graph sizing and batch
selection, rollback and validation. Review whether the new Qwen4
positional controls introduce regressions. Prioritize reproducible
issues, distinguish hypotheses and give file and line references.
