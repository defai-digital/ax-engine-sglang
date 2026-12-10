## (1) Interpretation of the loss

**Evidence** from the [matched fixed-token report](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md:47-53):

* Stock with graphs + CUTLASS + native PP overlap: `17.46` C1 and `42.72` C4 tok/s.
* Second stock boot: `17.32` and `39.98`, with C4 passes at `42.57` and `37.68`.
* EAGLE3 3-step full-vocab: `17.42` C1 and `25.66` C4, with TTFT `447` ms and `793` ms.
* Both ranks replayed target-verify graphs for batch `1,2,4`; tail also replayed draft graphs; same QSFP lane.
* Typical advance `2.0-2.6` tokens at target width `4`; `8/8` objective answers at C1 and C4.

**Evidence** from the [optional transport](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py:1-7) and the [EAGLE3 brief](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/reviews/2026-12-10-minimax-pp-eagle3-qa-brief.md:14-18):

* Target verifier and tail draft worker stay native SGLang.
* Only ordered auxiliary features move through the existing proxy slot.
* Rank 0 keeps its plain target path and gains no draft branch.
* No zero-filled live features and no unchecked draft output.

So C1 ties while accepting `2.0-2.6x` per cycle, because one `4`-wide verify plus three sequential `200K`-head draft forwards costs about `2.0-2.6x` one stock decode. This is arithmetic, not a hypothesis.

**Hypotheses** for the C4 collapse to `-39.9%`, still unseparated:

* Draft cost scales with batch: three sequential forwards plus three `200064x3072` BF16 head projections.
* Target cost scales faster: `B=4,width=4` pushes `16` tokens through 62 NVFP4 MoE layers versus `4` in stock.
* PP2 bubble plus 10GbE payload: `4x` tokens of `hidden_states` plus the `3072`-wide prefix move per verify, while rank 0 idles during tail draft, possibly losing the `+8.2%` stock overlap gain.

Graph fallback and broken verification are ruled out by replay logs and `8/8` quality. Which of the three costs dominates at `B=4` is not yet measured.

## (2) Most informative next control

First use only available signals on the scheduled one-step 32K run, before any rewrite:

* Per-load accept length at width `2`, graph-replay versus eager markers on both ranks, pooled tok/s plus TTFT and per-pass spread to allow for the observed `6.4%` boot shift.
* One short `nsys` or torch-profiler comparison of stock C4 versus one-step C4, split into target verify on rank 0 plus rank 1, tail draft bubble with rank 0 idle, and NCCL `send/recv` wait including the proxy slot.

Then branch on whether one-step 32K crosses `17.46` C1 and `42.72` C4. It already removes sequential draft forwards and shrinks the head `6.25x`, and width `2` is the smallest non-trivial spec width.

* If C1 and C4 both cross: run **two-step 32K (width 3)** on the same hosts and workload. This holds vocab fixed and tests whether one more cheap draft step plus wider verify still pays. No code change is needed because steps `1,2,3` are already accepted.
* If C1 ties or crosses but C4 still loses, or both lose: run a **paired C2 stock versus one-step 32K plus `nsys` timeline**, optionally with `SGLANG_PP_COMM_OVERLAP` on versus off. Do not rewrite width, microbatch packing, or exact PP transport yet. C2 finds the break-even batch: early loss at C2 means even `4`-token verify exceeds width-`2` gain, while C2 hold plus C4 loss points at `B=4` saturation or overlap failure.

This respects the constraint because width `2` needs no new test, and microbatch versus transport work starts only when `nsys` names it.

## (3) Success and failure evidence

Common gates for either branch: graph replay at `1,2,4` with no fallback, no proxy validation error, same `C1,C4,C4,C1` fixed-token order, and `8/8` complete answers without approximating the target or skipping verification.

* Two-step 32K branch. Success is C1 `>17.46` and C4 `>42.72` and above one-step 32K, so depth helps. Failure is C4 below one-step or below the `39.98-42.72` stock band, so lock the line at one-step width `2`.
* C2 plus `nsys` branch. Stop signal is accept length near `1.0-1.3` or target-verify time growing faster than accept ratio with no dominant bubble or comms share, because then neither rewrite fixes C4. Microbatch signal is dominant rank-0 idle during tail draft with C2 still near stock. Transport signal is dominant NCCL proxy or prefix wait at C4.
