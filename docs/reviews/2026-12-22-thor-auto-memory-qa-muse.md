Verdict: fix first.

- `ax-engine-sglang/ax_engine_sglang/auto.py:124-126`, `ax-engine-sglang/tests/test_auto.py:68`: `serve M --ax-auto --sm 11.0` on a B200 adds `--mem-fraction-static 0.70`, contradicting "Thor only" (`ax-engine-sglang/README.md:52`). `--sm` is doctor-only (`ax-engine-sglang/ax_engine_sglang/doctor.py:157`) but `ax-engine-sglang/ax_engine_sglang/cli.py:42-76` forwards it to SGLang, so doctor accepts a launch serve likely rejects (rejection unconfirmed).
- `ax-engine-sglang/ax_engine_sglang/auto.py:124`: `serve <27B-BF16> --ax-auto` on Thor adds 0.70, while `ax-engine-sglang/README.md:926-928` prescribes 0.80 plus `--chunked-prefill-size 2048`; no precision or TP/PP check.
- `ax-engine-sglang/ax_engine_sglang/defaults.py:1293-1295`: probe failure returns None silently, so a Thor with unusable torch/CUDA falls back to 0.83 with no warning — the stalling default.
- `ax-engine-sglang/ax_engine_sglang/defaults.py:1288-1292`: every `--ax-auto` initializes CUDA in the parent pre-SGLang (footprint/hang unconfirmed), on unified Thor memory.
- `ax-engine-sglang/ax_engine_sglang/doctor.py:421-422`: `doctor M --ax-auto` on Thor lists the added 0.70 as "not checked", while serve enforces it.
- Canonical `--mem-fraction-static` forms are honored; abbreviation/underscore bypass unconfirmed.
