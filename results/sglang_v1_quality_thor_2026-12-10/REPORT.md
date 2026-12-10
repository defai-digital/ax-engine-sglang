# Answer quality on SGLang 1.0.0 and AX Engine 1.0.0

**No reproducible AX-specific quality regression was found in this run.**
All three routes solved the same 32 of 33 questions in the targeted
solve-first rerun. The three blinded CLI reviews rated AX Replay even with
stock on all eight fresh open-ended tasks. AX Tree tied on seven and won one.
This is evidence of comparable quality on the tested tasks, not a claim of
general quality improvement. No serving-code change was made.

## Targeted rerun with the final answer last

The first-line-answer prompt often made every route guess first and correct
itself in the explanation. To check whether its apparent regressions survived
ordinary prompting, we selected all 25 items with any difference in first or
last marked numerical correctness and eight seeded controls. We used the
same questions, asked for reasoning followed by the final answer, and set
the same 768-token limit for all routes. We scored the final marked number
against the expected answer, not against the other model's wording.

| Route | GSM8K | Python output tracing | Combined |
|---|---:|---:|---:|
| Stock SGLang, DFlash2 block 8 | 23/24 | 9/9 | 32/33 |
| AX Replay, DFlash2 block 8 | 23/24 | 9/9 | 32/33 |
| AX Tree, 32 nodes, draft block 16 | 23/24 | 9/9 | 32/33 |

All routes answered the same 32 items correctly. On the remaining item
(`math-0406`), stock and Replay both answered 160 rather than the dataset's
200. Tree reached the budget without a final parseable answer. The sample
is deliberately enriched for disagreements, so the absolute pass rate is
not a population estimate. [Published scoring aggregates](../../docs/reports/data/2026-12-10-sglang-v1-thor/quality.json)

## Blinded review of full responses

Grok, Muse and AGY CLIs reviewed randomized A/B answer pairs under the same
read-only rubric. They considered correctness, instruction-following, and
usefulness. Different phrasing or code structure was not penalized. The
same three CLIs gave the same verdict on every fresh pair.

| Comparison with stock block 8 | AX better | Tie | Stock better |
|---|---:|---:|---:|
| Replay, all eight open-ended tasks | 0 | 8 | 0 |
| Tree, all eight open-ended tasks | 1 | 7 | 0 |
| Replay, selected numerical audits | 1 | 3 | 3 |
| Tree, selected numerical audits | 4 | 1 | 7 |

The numerical audits were intentionally selected for differences or parsing
ambiguity from the answer-first test. They are useful for finding concrete
failure modes, not counting how often a route regresses. The panel found
actual arithmetic errors in both directions, not just token differences.
The Tree win on an open task was an explanation that finished the relevant
point about tuples as dictionary keys before hitting its cap.

All routes also made the same programming mistake on the second-largest
distinct integer task. The generated function compares an integer with a
variable initialized to `None` before guarding that case, so it raises
`TypeError` on nonempty lists. This was checked by reading the code, not by
executing model output. In an extra open-only pass, Grok flagged Tree's
interval merger for input mutation. The submitted code actually adds fresh
endpoint lists to `merged` before changing them, so that flag did not hold
on inspection. Per-item outputs and verdict mapping remain in the local
benchmark artifacts.

[Grok review](../../docs/reviews/2026-12-10-sglang-v1-quality-fresh-qa-grok.md) ·
[Muse review](../../docs/reviews/2026-12-10-sglang-v1-quality-fresh-qa-muse.md) ·
[AGY review](../../docs/reviews/2026-12-10-sglang-v1-quality-fresh-qa-agy.md)

## Test setup and limitations

- NVIDIA Jetson Thor, Qwen3.8-27B-NVFP4 with the same DFlash2 drafter, SGLang
  1.0.0 in all lanes, AX 1.0.0 in the AX lanes. AX source `8a69f3b`.
- Eight concurrent clients in fixed groups, greedy decoding, BF16 KV cache,
  Triton attention and FlashInfer CUTLASS FP4 GEMMs. Stock disabled plugins.
- Initial fresh batch: 64 seeded GSM8K test items, 24 local Python output
  traces, and eight open tasks. In the answer-first stress test, first marked
  numeric answers scored 29/88 stock, 29/88 Replay, and 28/88 Tree. Last
  marked answers scored 42/88, 41/88, and 42/88, respectively. Contradictory
  answers were possible, so neither metric alone is a general-quality
  benchmark.
- A discarded low-budget pilot cut off 64/88 numerical stock responses and
  was not included in the comparison. The separate blinded review of 20
  older speed-test pairs restored the first EOS. Its majority verdict was
  13 ties and seven inconclusive results, with no stock or AX winner.
- The normal-prompt rerun is selected, and the open-ended set is small.
  This does not qualify all models, hardware, workloads or sampling modes.
  Favor Replay when choosing the route with the strongest quality evidence.

[GSM8K dataset and answer format](https://github.com/openai/grade-school-math) ·
[Matched throughput benchmark](../sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md)
