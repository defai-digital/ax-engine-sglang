**CLI recommendation:** Add only `--width N` to `thor-throughput [4|8]`, accepting Thor’s existing widths 2–8: `thor-throughput 8 --width 8`. Keep defaults fixed at width 6/4 for four/eight slots and preserve every other pinned setting. An explicit flag must override inherited `QWEN4_TUNE_WIDTH`; defaults must continue ignoring it. Extend `test_qwen4_optuna.py:47` for explicit/default equivalence, dirty environments and invalid arguments. Document the equivalent `ax-tune` command for reproducibility.

**Concrete gaps:**

- The shortcut currently rejects this option and hardcodes widths (`benchmarks/sglang/run_qwen4_5090.sh:31-43`).
- The client accepts either deterministic mode and any nonempty draft backend (`bench_thor_answers.py:95-103`). It does not enforce matched throughput settings; archive and compare complete launch configurations.
- It records hashes, token counts, finish reasons and timings, but provides no target/repeat comparison logic (`bench_thor_answers.py:112-135`). Hashes support equality checks; omitted answer text prevents receipt-based human review.

**Measurement priorities:**

1. Wait for the second width-eight start. Then run paired fresh-server width-4/8 comparisons at eight slots, reversing start and fixed/refill order. Report per-prompt output counts, total time, output tok/s and strict scores.
2. Run the 192 multilingual prompts at both slot counts with ordinary EOS and cap 768, ensuring prompt plus cap fits the 1,792-token context. Alternate fixed groups and refill using `--reverse`; include widths 4/8 and target-only runs. Compare target agreement, cross-mode/restart repeats, output counts, cap hits and time.
3. Blind-review outputs by language, especially mismatches, early stops and cap hits. Without an answer key, automatic correctness scoring is unavailable.

**Interpretation:** Deterministic width eight justifies retaining that deterministic default: repeated 45.16 s, equal 13,185 tokens, 86/88 strict and 2,112/2,112 target matches. The single 37.47 s throughput result is promising, but fewer output tokens confound completion time. The 84–87/88 spread establishes neither quality parity nor regression. These results do not justify changing throughput defaults or claiming a general width-five/eight advantage.
