# Review of the Jetson Thor memory default in --ax-auto

Read only. Do not edit files, run servers or contact any host. No progress notes.

`--ax-auto` now adds `--mem-fraction-static 0.70` on a Jetson Thor (SM110) unless
the user passes a fraction. Reason: with SGLang's default (0.83) three eight-slot
starts of the 27B NVFP4 target on two Thors gave two passes and one stall of over
ten minutes with about 11 GB left for the CPU.

1. `ax-engine-sglang/ax_engine_sglang/auto.py` (all of it).
2. `device_capability` in `ax-engine-sglang/ax_engine_sglang/defaults.py`, `parse`
   and `parser` in `ax-engine-sglang/ax_engine_sglang/doctor.py`, and
   `ax-engine-sglang/ax_engine_sglang/cli.py`.
3. `ax-engine-sglang/tests/test_auto.py`.
4. `ax-engine-sglang/README.md`: "Automatic launch" and "Settings that differ from
   a discrete GPU".

Look for: a user's fraction being overridden or missed, a launch on another GPU
that changes, `serve` and `doctor` disagreeing, harm from probing the GPU before
SGLang starts, and documentation that disagrees with the code.

Answer in at most 180 words: a verdict (release, or fix first), then findings with
`path:line`, a concrete input and the wrong result. Mark what you did not confirm.
