# Choosing an eight-slot Qwen4 server on the measured build

Read only. Do not change files or contact any service. Work
from the checkout. This is a measurement design question.
Use these sources in order.

1. `results/thor_nvfp4_hotpath/REPORT.md`, "Eight-slot streaming holdout across restarts", "Sustained Qwen4 shortcut runs", "Qwen4 with smaller BF16 tiles", "Qwen4 with 192 multilingual questions and normal EOS".
2. `benchmarks/sglang/run_qwen4_5090.sh`, only the Thor commands.
3. `benchmarks/sglang/bench_qwen4_dflash2.py`, especially `stream_pass`.
4. `benchmarks/sglang/bench_thor_answers.py`, prompt rendering only.

The eight-slot width-four throughput shortcut and the tuned
deterministic command (same width, Triton draft, released BF16
tile option on) both measured about 205 tok/s at full load
in different tests. The timing and clients differ. We want
one direct comparison on the released wheel. No change to defaults.
We plan four adjacent pairs of cold starts in balanced order.
Each start streams 128 greedy tokens per request with refill
at 1/4/8 clients on the 24 holdout prompts and 4/8 clients
on the separate 192 multilingual prompts. Equal input order
and warmups in each pair. Record first-token latency, completion,
throughput, verification counts and output ID hashes.
All prompts have been used before. No answer key for these sets.

In at most 200 words, review the comparison design. Which
controls, measurements or decision rules are essential for
useful launch advice? Give concrete showstoppers first. Focus
on serving tradeoffs and validity. Avoid new implementation
proposals and avoid claiming that output differences measure
quality.
