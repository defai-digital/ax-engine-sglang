# Thor NVFP4 command and measurement review

Read only. Inspect the working tree including new files. Do not
run tests, edit files, contact machines, read private settings, use
other assistants or fetch external data. Focus on defects that can
change live behavior or invalidate the comparisons. The two hosts
use different runtimes. The Qwen4 day-0 build runs native DFlash2.
SGLang 1.0.0 runs the 27B Tendem tree. Keep each comparison on
its own machine.

Read in order.

1. [Main results and commands](../../results/thor_nvfp4_hotpath/REPORT.md#main-results),
   [context-limit controls](../../results/thor_nvfp4_hotpath/REPORT.md#qwen4-occupancy-at-the-context-limit),
   [complete answers](../../results/thor_nvfp4_hotpath/REPORT.md#throughput-draft-width-with-normal-eos)
   and [small prefill graphs](../../results/thor_nvfp4_hotpath/REPORT.md#prefill-graphs-for-short-final-chunks).
2. [Qwen4 launcher](../../benchmarks/sglang/run_qwen4_5090.sh) and
   [Tendem launcher](../../benchmarks/sglang/run_tendem_thor.sh) with
   [Qwen4 tests](../../ax-engine-sglang/tests/test_qwen4_optuna.py) and
   [Tendem tests](../../ax-engine-sglang/tests/test_tendem.py).
3. [Answer client](../../benchmarks/sglang/bench_thor_answers.py) and
   [capacity client](../../benchmarks/sglang/check_thor_capacity.py)
   with [answer tests](../../ax-engine-sglang/tests/test_thor_answers.py)
   and [capacity checks](../../ax-engine-sglang/tests/test_thor_capacity.py).
4. [Design decisions](../decisions/2026-12-17-thor-nvfp4.md).
   Inspect the plugin where a launcher or measurement depends on it.

The throughput shortcut now allows an explicit Qwen4 width. Neither
its short streaming defaults nor the deterministic command's default
width changed. The chunked deterministic Tendem command adds 2, 4,
8 and 16 to 13 existing prefill sizes. The first test captured 24/24
short fragments. The 16-graph list missed a final fragment of length
one. Additional 17-graph restarts, complete-question runs, mixed
traffic and sustained validation are in progress.

In at most 350 words, give a ship or hold recommendation and concrete
findings with severity, file and location, trigger, consequence and
the smallest fix or test. Check option precedence, continuity of the
two profile contracts, equality claims, EOS and timing validity, and
any hidden cost or unsafe default. Separate measured evidence from
inferences and distinguish required fixes from follow-ups. If no
defect is found, say so. Use relative paths and omit tool narration.
