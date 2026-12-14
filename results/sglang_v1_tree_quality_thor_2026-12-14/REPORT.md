# Answer stability after AX tree changes on Jetson Thor

**Both versions can produce the same two wrong answers.** On the first
two-host comparison, the integrated AX build missed one more numerical
answer on host 2 at each output limit. Changing the order in which the
old build processed the same prompts reproduced each error, down to the
output IDs and verification counts of all eight requests.

We found no consistent loss of numerical accuracy across restarts. With
fixed groups, all 384 full responses in the two-host repeat matched. With
independent clients, the new build can change answers in either direction.
These results do not qualify tree decoding for a strict output parity
requirement. The [verified profile](../../README.md#exact-outputs) remains
unavailable on SGLang 1.0.0.

## Questions and scoring

We compared the original AX plugin at `194721900035` with the integrated
plugin at `7b4cc9d625d6` on two Jetson AGX Thor systems. Both ran the same
[32-node Qwen3.8-27B NVFP4 configuration](../sglang_v1_tree_gpu_thor_2026-12-14/REPORT.md)
with DFlash2, BF16 KV and Triton attention. The servers used eight
request slots, 512-token prefill chunks, a 4,096-token context, 8,192
KV tokens, overlapping scheduling and CUDA graphs. Radix caching and
FlashInfer autotuning were off. Decoding used greedy selection, seed 42
and normal stopping. These runs have no role in the throughput calculation.

We reused the [December 10 corpus](../sglang_v1_quality_thor_2026-12-10/REPORT.md).
The set contains 64 GSM8K problems, 24 Python output-tracing questions and
eight open-ended prompts. We applied the target's chat template with thinking
disabled. For each numerical task we appended this instruction.

> Solve the problem. Show only the calculation or reasoning needed to answer it.
> On the final line write #### followed by the numeric answer, without units.

We scored the last marked decimal answer. An explicitly labeled answer or a
number alone at the beginning or end was a fallback. An unparseable response
counts as a miss. A separate stricter pass required a single `####` marker and
the expected number on the final line. No generated code ran. The
[scoring data](../../docs/reports/data/2026-12-14-thor-tree-verify/answers.json)
includes the input hashes, question order, per-task scores, token agreement
and cap hits.

The original run sent 12 groups of eight independent HTTP requests, waiting
between groups. The initial output caps were 768 tokens for numerical tasks
and 512 for open questions. After seeing truncation, we repeated **all** 96
questions with caps of 2,048 and 1,024. Repetitions across hosts and budgets
are observations of the same questions.

## Normal stopping

| Host | Caps, numerical / open | Original correct | Integrated correct | Identical numerical outputs | Identical open outputs |
|---|---|---:|---:|---:|---:|
| 1 | 768 / 512 | 84/88 | 84/88 | 62/88 | 6/8 |
| 2 | 768 / 512 | 84/88 | 83/88 | 71/88 | 5/8 |
| 1 | 2,048 / 1,024 | 84/88 | 84/88 | 46/88 | 8/8 |
| 2 | 2,048 / 1,024 | 85/88 | 84/88 | 62/88 | 8/8 |

All 24 Python traces scored correctly in each run. Every parsed answer
used the strict marker. Requiring it on the last line gave the same
scores. At the initial cap, the same four numerical answers ran out of
space in every run. With more room only `math-1119` still lacked an
answer. Both builds missed the dataset answers for `math-0406` and
`math-0119` at the longer limit. Both also missed the concert problem
on host 1, as did the integrated build on host 2.

These are matches to the supplied answer key. Some questions are
ambiguous. For example, `math-0119` gives a salary 30% above another
one and leaves one raise unspecified. Assuming both grew by 40% gives
`56,000 + 56,000 / 1.3 ≈ 99,076.92`. Both builds produced that amount
on host 2. We kept the published key of 95,200 for scoring.

The output columns compare full sequences of token IDs. For example,
42 of 88 numerical outputs on host 1 changed at the longer limit with
no change in which final answers were correct. Equal scores can hide
reasoning errors and do not guarantee identical text.

## Repeating the full corpus

After the first differences we ran [eight additional launch pairs](../../docs/reports/data/2026-12-14-thor-tree-verify/answers-restarts.json).
Each host ran one pair with fixed batches of eight through the batch API
and three pairs with eight independent HTTP calls per group. Each process
served both budgets. We alternated which budget went first by pair and
reversed the build order between hosts. The table excludes the original
comparison. Scores count 88 numerical answers per launch and budget.
Full-output counts also include the eight open answers.

| Submission | Budget | Pairs | Original matches | Integrated matches | Capped numerical replies | Identical full outputs |
|---|---|---:|---:|---:|---:|---:|
| Fixed | initial | 2 | 168 / 176 | 168 / 176 | 8 → 8 | 192 / 192 |
| Fixed | longer | 2 | 170 / 176 | 170 / 176 | 2 → 2 | 192 / 192 |
| Independent | initial | 6 | 503 / 528 | 503 / 528 | 23 → 24 | 437 / 576 |
| Independent | longer | 6 | 509 / 528 | 512 / 528 | 7 → 4 | 401 / 576 |

All verification counts also matched in the fixed runs. On independent
calls, the initial-budget scores changed in two launch pairs by one
answer each, in opposite directions. The two changes were cap hits on
`python-3-4` in the integrated run and `math-0301` in the original.

At the longer budget the six changes in total score were +2, +2, 0,
−1, −1 and +1, in host and launch order. The concert question changed
from correct to wrong once and from wrong to correct twice. The literal
last-line check agreed with the primary score on every numerical answer.
A capped response can still contain an earlier marked answer. One
integrated `math-0119` response contained an incorrect mark and continued
until reaching the limit.

The small net differences reflect repeated observations of the same
questions, including ambiguous ones. They do not establish an accuracy
gain. We also inspected [open responses](#blind-review-of-the-open-answers)
and reproduced the two original changes under controlled submission.

## Blind review of the open answers

[Kimi Code](../../docs/reviews/2026-12-14-tree-answers-qa-kimi.md),
[agy](../../docs/reviews/2026-12-14-tree-answers-qa-agy.md),
[Grok](../../docs/reviews/2026-12-14-tree-answers-qa-grok.md) and
[Muse](../../docs/reviews/2026-12-14-tree-answers-qa-muse.md) reviewed the
[anonymized pairs](../../docs/reviews/2026-12-14-tree-answers-qa-brief.md).
The four runs produced 32 pairs representing eight prompts. We kept one
copy of each distinct prompt and unordered text pair, yielding 17 comparisons
of which only four differed in text. We shuffled comparisons and randomized
sides using seed 20261214. At least three votes were required for agreement.
The [assignment key and results](../../docs/reports/data/2026-12-14-thor-tree-verify/blind-results.json)
show which cases were repeated.

**All four reviewers tied both sides in every comparison.** The rubric
awarded a win only when one answer passed and the other did not. All four
found that both versions ran out of space explaining tuple keys at the
initial cap. They rated the other seven prompts complete and correct.

At the longer cap the two builds gave identical answers to all eight
questions on both hosts. The majority awarded eight passes to both.
Grok flagged a specific error in R07 that the other three missed.
The example wrongly says a single-element tuple literal needs no comma.
In Python, `(1)` is an integer and `(1,)` is a tuple. We agree with Grok.
Counting the mistake gives **seven passes per side at both limits**.
The coding tasks were reviewed by inspection. These judgments cannot
establish equivalence on a larger set of problems.

## Reproducing two wrong answers

The [diagnostics](../../docs/reports/data/2026-12-14-thor-tree-verify/answers-focus.json)
focus on two cases selected after comparing the original and integrated
runs on host 2.

- **`math-0012`**. The annual return is 7.5. At year 12 the model has
  accounted for the full 90 cost of planting the tree. Positive profit
  starts in year 13. At the initial cap the original response gave 13,
  and the integrated one gave 12. Their first 134 generated tokens
  matched. The original prefill logs showed six requests sharing 512
  tokens, then three sharing 271. The integrated run showed five and
  four respectively. One prompt crossed the 512-token boundary.
- **`math-0846`**. The concert has 110 available minutes and each group
  takes 10. At the longer cap the original response gave 11. The
  integrated one computed 110 / 10 as 10. The first difference appeared
  at the third generated token, well before that arithmetic. The first
  four requests shared 360 prefill tokens in one run and 328 in the other.

### Changing the prefill order

We could recover counts of requests and prefill tokens from the initial
logs. They do not identify the order of those requests. On the same host
we sent the eight original prompts in one batch in different orders,
with ordinary stops. A worker observer recorded the requests present
at each forward pass. We restored corpus order before comparing results.

For the tree problem we ran the natural order and each possible set of
four complete prompts and a fifth split prompt compatible with the
observed five-then-four layout. Within each complete subset we kept
corpus order. For the concert we ran the natural order and the partitions
compatible with either set of counts, varying the focal row's position
within each partition. This gives 81 and 21 groups respectively.

| Focal problem | Group orders | Matching worker traces | Identical outputs and verification counts | Wrong focal answers in each build |
|---|---:|---:|---:|---:|
| Tree | 81 | 81 | 648/648 | 2 |
| Concert | 21 | 21 | 168/168 | 14 |

For one order in the tree test and six in the concert test, even the old
plugin reproduced every output and verification count of the initial
eight-request group in which the new plugin erred. The two builds agreed
on correct and incorrect answers for every tested order. These counts
describe selected schedules. They give no estimate of the probability
of a mistake under traffic.

A separate check on the tree problem kept the original stop behavior
and varied the number of clients, neighbors' output limits and order.
On each host we ran 32 trials per build, including 12 groups of separate
HTTP calls. Across both hosts, both versions had 58 correct focal answers
and six cap hits without a parseable answer. The focal outputs matched
in 62 of 64 pairs. Including neighbors, 379 of 442 outputs and verification
counts matched. All 274 from groups with matching forward modes, order,
input lengths, visible output lengths and prefill counts agreed. Future
batch composition can itself depend on earlier outputs, so this last
comparison is descriptive.

### Checking target scores

A separate diagnostic captured the entire target score vector at the
first differing position. We checked the 248,320 float32 values against
their recorded SHA-256 digest, checked the chosen token against a maximum
and compared every accepted path token with the corresponding output
ID through the response limit. The matching test also checks prefill
rows and sizes, ordered request identities, GPU prefix lengths, active
mask contents, tree parents, draft tokens, positions and the focal path
up to the token of interest. A synchronous observer can affect scheduling.

On host 1, sending the original eight prompts in corpus order produced
scores of 25.25 for “recover” and 24.75 for “break” in the tree problem.
It led to 13. With the same eight requests in the order
`17, 19, 20, 22, 18, 16, 21, 23` (zero-based corpus positions), the
111-token focal prompt split at 98. Scores became 24.75 and 24.875,
and both builds answered 12. All 269 output tokens and 33 verification
rounds of the focal answer matched the initial error, as did the outputs
and verification counts of the other seven requests. A second split
gave tied scores and another answer of 12 with different wording.

We used the same width, order and neighbor probes as in the passive
check, plus selected prefill orders and a control holding all eight
requests for 672 tokens with EOS ignored. That control contributes to
score comparisons only.

| Submission plan, both hosts | Focal comparisons | Identical scores at the probe | Identical focal output |
|---|---:|---:|---:|
| Fixed submissions, including four held controls | 154 | 154 | 154 |
| Separate HTTP calls | 48 | 45 | 39 |

The original and integrated versions had the same observed input layout
through the probe in 155 of 202 comparisons. All 155 had identical score
vectors and identical final output on the focal request. A fixed client
submission does not always fix the worker's internal batches.

**A single score comparison cannot explain the whole answer.** In one
of the 48 concurrent cases the original answered 11 and the integrated
version 10 on the concert question. The third token had identical scores.
The two answers first differed at output token 141, when the original
batch had two requests and the integrated one had four. The prefill
groups had already differed. We saw no other changes in the extracted
answers in this comparison.

On host 1 we repeated the diagnostic with all three new tree launch
options disabled. The 77 fixed submissions again had identical focal
scores and outputs to the original. We then enabled the new options
and compared against the old operations in the same process. Across
the two live checks, the last recorded checkpoints covered 5,710 state
updates and 275,616 layer calls each for GDN and convolution, including
warmup and graph construction. We found no mismatch in the checked
plans, masks, state updates or layer results. The counters are persisted
every ten updates.

The additional checks changed the observed worker schedules. On the
concert problem, 18 of 53 trials still matched the original layout through
the probe and all 18 had identical scores and focal outputs. Among the
others the final numerical answer changed six times, all from 10 to 11.
This diagnostic does not estimate accuracy under ordinary scheduling.

### Checking whether the observer changes the result

We separately repeated the 102 ordered groups on host 2 with
[synchronous score reads](../../docs/reports/data/2026-12-14-thor-tree-verify/answers-marked.json).
The two builds agreed on all 102 score vectors and all 816 outputs and
verification counts. But for the concert question, in **both** builds,
10 of 21 schedules differed from the passive test and nine final answers
changed. Matching results between instrumented servers alone could miss
the original conditions.

For the [last control](../../docs/reports/data/2026-12-14-thor-tree-verify/answers-deferred.json)
we retained the candidate score rows for the concert problem on the GPU
and waited until the 102 groups finished before reading them. Both builds
then reproduced the passive test's 21 concert schedules and all 168 outputs
and verification counts. They also agreed on the full score vector at the
third token in each case.

| First four rows, corpus indices | Next three rows | Final row | Score for “the” | Score for “how” | Answer in both builds |
|---|---|---:|---:|---:|---:|
| 48, 49, 50, 51 | 55, 52, 53 | 54 | 27 | 27 | 11 |
| 48, 49, 50, 52 | 55, 51, 53 | 54 | 27.875 | 28.5 | 10 |

In both examples the focal request occupied the same row of a
seven-request verification batch. The first order reproduced all eight
responses and verification counts of the initial reference group. The
second reproduced those of the initial integrated group. We cannot infer
their original request orders or scores from these reconstructions.
