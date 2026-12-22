**CLI:** Add no option yet. `benchmarks/sglang/README.md:560` already gives the complete `ax-tune` command, so add one sentence about changing `QWEN4_TUNE_WIDTH` in a clean shell. If width eight holds up, add `--width N` (2-8) after an explicit slot count, never read from the environment.

**Defects**
1. The 192 prompts aren't new. REPORT lines 622-646 already ran them at widths four and eight with 128 tokens. They are new only for complete replies.
2. `thor-deterministic` still inherits `QWEN4_TUNE_WIDTH` (`run_qwen4_5090.sh:65`), so a leftover sweep value changes it. This is documented, but easy to miss.
3. `ax-tune` skips the shortcut conflict guards (lines 12-38), so leftover replay, parity or mixed-greedy settings pass through.
4. Receipts omit the HC, QSA and draft-vocabulary flags (`bench_thor_sustained.py:23`). Save the launch environment and log.
5. `bench_thor_answers.py` stores hashes without comparing them to the target. Compare offline after matching `prompt_sha256` and IDs.

**Measurements, in order**
1. Second width-eight start with `--reverse`, then second starts for five and six.
2. On the 192 prompts, at each slot count: target alone, deterministic eight, and throughput at the current default and eight. Add five at eight slots. Use two starts each, reversing width and submission order.
3. Report seconds, output tokens, tok/s, verification rounds, caps, repeats and target matches. Separate capped replies.
4. Streaming TTFT for any candidate; this client doesn't measure it.

**What the results support**
- One 37.47 s start with fewer tokens justifies a repeat, not a speed claim. Shorter answers can finish sooner without faster decoding.
- Times aren't monotonic across widths (40.29 s at five, 48.80 s at six), so check output lengths first.
- Scores of 84-87/88 differ by at most three questions, too few to rank quality.
- Token mismatches show changed output, not worse answers. The ungraded prompts can't establish quality.
- Deterministic width eight is supported on the 88 questions: exact matches at equal length.
