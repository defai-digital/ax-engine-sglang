# Final review of the Jetson Thor measurements

Read only. Do not edit files, open logs outside this repo, run a server,
contact any host or rerun the benchmarks. Use the working tree for
the new documents and measurement files. This is a focused check
of the final numbers and launch advice on df-thor-01 and df-thor-02. Output no progress notes.

Read these sections in order. The report is long, so use the headings
to restrict the review.

1. `README.md` under "Jetson Thor", and the first 100 lines of
   `results/thor_nvfp4_hotpath/REPORT.md`. Check the difference
   between changing a wheel and changing a whole command.
2. In the same report, read "Choosing an eight-slot Qwen4 profile",
   "Sustained Qwen4 runs with smaller BF16 tiles", "First-token latency at eight clients", "Over one million tokens per Tendem
   command", "Repeating complete answers after cancellations and
   mixed traffic" and "Package verification".
3. In `docs/decisions/2026-12-17-thor-nvfp4.md`, read "Rechecking first-token latency at eight clients" and "Choosing between
   the two eight-slot commands".
4. Spot-check figures in `docs/reports/data/2026-12-17-thor-nvfp4`.
   Use `profile-choice.json` (summary), `sustained.json`
   (`qTileTail`, `qPeak`, `tPeak`), `paired-answers.json`
   (`after_stress`) and `validation.json`. Distinguish a per-pass
   p95 from a percentile computed over individual requests.
5. Consult `benchmarks/sglang/run_qwen4_5090.sh` and
   `benchmarks/sglang/run_tendem_thor.sh` for the stated commands.

In at most 220 words, give a verdict and only actionable corrections.
Provide a path and the contradictory detail for any finding. Look for
wrong denominators, mismatched protocols, unsupported performance or
quality claims, and commands that would start a different profile.
State limits of your review. No new feature proposals.
