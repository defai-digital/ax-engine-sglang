**Defects, by priority**

1. **High: receipts cannot identify the arm.** `bench_thor_answers.py:91` stores slots as `width`, so a draft-width-4 run on eight slots records `width=8`. Draft width, draft backend, deterministic mode and admission delay are neither recorded nor checked (`:85`). `test_thor_answers.py:60` does not cover this.
2. **Medium: the default is the slowest Triton width measured at C8.** `run_qwen4_5090.sh:63-65` selects auto (FlashInfer) and width 8 at either slot count.
3. **Medium: changing the default to width 6 breaks the mixed opt-in.** With `AX_DFLASH_MIXED_GREEDY=1` and no width set, `:66-69` would exit 2. Keep 8 for that case.
4. **Low: no TTFT, and p95s are not comparable.** `rpc_s` (`:108`) times whole groups in fixed mode but single requests in refill.

**Measured**

- Frozen-length C8, Triton widths 4/6/8: 199.26/196.87/190.92 tok/s. Four-slot C4: 138.92/143.15/140.90.
- Triton beat FlashInfer in every matched deterministic cell, with identical IDs.
- Normal-EOS refill gains over target-only were 140% (four slots) and 76% (eight), against about 48% and 23–29% frozen.
- Eight-slot fixed throughput mode emitted 14% fewer tokens than deterministic. Compare modes by requests/min, not tok/s.

**Hypotheses**

- These math and tracing prompts accept longer drafts, favoring wider blocks.
- Fixed groups drain to low occupancy, also favoring width. Refill better represents a busy server.

**Minimum evidence**

- Your 12 starts, with width order reversed (4-6-8, then 8-6-4) and `--reverse` on one start per cell.
- Resolved server settings in each receipt.
- All 88 sequences equal to target-only. Equal tokens make wall time directly comparable.
- Per-start results. Treat gaps under about 2% as ties, and add starts if one decides the default.
- Do not pool with mode d: its selector setting differs, and the pooled summary omits its width.

**Preferred defaults**

Use Triton at both slot counts, keeping `auto`, `flashinfer` and `QWEN4_TUNE_WIDTH` as explicit overrides.

| Outcome | 4 slots | 8 slots |
|---|---:|---:|
| Workloads agree with frozen results | 6 | 4 |
| Normal-EOS refill favors wider | 6 | 6 |

At eight slots, width 6 costs about 1% at frozen C8 but gains 9% at C1 and 3% at C4. Choose 8 only if its refill gain over 6 exceeds its frozen loss (about 2% at four slots, 3% at eight). Fixed-group results alone should not change a default.
