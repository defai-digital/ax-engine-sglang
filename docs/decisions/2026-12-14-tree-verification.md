# Tree verification on SGLang 1.0.0

The [native performance review](2026-12-13-native-performance.md) singled
out host synchronization and Gated DeltaNet state traffic. We kept AX's
Python plugin interface and the Triton kernels. The two optimizations
below can run independently.

- For target verification on Triton, use the draft reservation to size
  a full attention mask when the backend needs no host length mirror.
  Use exact prefix lengths on the GPU to populate it. The same
  [planner](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py)
  handles single and batched trees.
- For measured SM110 shapes, select the
  [launch dimensions](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py)
  of the tree convolution, final GDN projection and accepted-state update.
  Each has a separate override. Set `AX_GDN_TREE_CONV`,
  `AX_GDN_TREE_FINISH` or `AX_GDN_TREE_SNAPSHOT` to `0` to restore its
  original launch. The invalid-slot guards remain in effect.

The decisions below summarize ten design reviews and three follow-up reviews. Each linked brief
lists the inputs the reviewers could see. The answers include hypotheses
that need upstream or hardware checks.

## Lengths and publication

Grok, Muse and agy reviewed the [prefill and tree design](../reviews/2026-12-14-gdn-tree-design-qa-brief.md),
[implementation](../reviews/2026-12-14-gdn-tree-implementation-qa-brief.md)
and [SGLang 1.0.0 contracts](../reviews/2026-12-14-tree-v1-contract-qa-brief.md).
They agreed on testing the length handoff, variable batches and state slots.
Their findings led to three changes.

- Reserve upper bounds for the Triton full-mask path without a host mirror.
  FlashInfer retains exact offsets. A fresh device copy handles changed request
  indices. The reservation is never published as the length of a sequence.
  [Muse](../reviews/2026-12-14-tree-v1-contract-qa-muse.md)
  proposed dropping overlap mirror reuse entirely. AX retains reuse only for
  the original scheduler handoff with the same index tensor.
- [Grok](../reviews/2026-12-14-tree-v1-contract-qa-grok.md)
  identified that the drafter append can fail after target verification has
  committed a path. AX now publishes the committed lengths before the append.
  With `AX_CHECK=1` a short reservation fails before verification, including
  single-request rounds. In production the fast path relies on SGLang's
  per-request DFlash reservation.
- [agy](../reviews/2026-12-14-tree-v1-contract-qa-agy.md)
  asked about finished and filtered rows during overlap. The live reference
  checks include early stops, cancellations and replacement requests.

## Projection and tree construction

For [GDN launch tuning](../reviews/2026-12-14-thor-tree-finish-qa-brief.md),
[Kimi Code](../reviews/2026-12-14-thor-tree-finish-qa-kimi.md)
and [Muse](../reviews/2026-12-14-thor-tree-finish-qa-muse.md)
recommended an independent switch to separate tree verification from ring and
convolution changes. We adopted that switch. [agy](../reviews/2026-12-14-thor-tree-finish-qa-agy.md)
urged caution with the wider tile. AX uses it only for the measured 32-node
shapes with four to eight requests. A one-warp inverse changed saved values
and was excluded. Unrolling the inverse loop also failed to show a consistent gain.

[Kimi Code](../reviews/2026-12-14-shared-lattice-qa-kimi.md)
and [agy](../reviews/2026-12-14-shared-lattice-qa-agy.md)
also reviewed the shared lattice builder. We added comparison of first-child
and next-sibling links, output dtypes, and CUDA graph replay of a compiled
builder on changed inputs with ties and masked scores. All seven output
fields were checked. The production single-request comparison uses compilation.

## Register pressure in the final projection

The [node trace](../reports/data/2026-12-14-thor-tree-verify/gpu-node-shares.json)
at four requests put 4.6% of the target graph's summed GPU kernel time in
the final GDN projection. Its
[compiled code](../reports/data/2026-12-14-thor-tree-verify/isa.json)
used 255 registers per thread and a 112-byte stack with 28 local loads
and 22 local stores in the disassembly. Static instruction counts alone
cannot tell us how much time those accesses take.

The [follow-up panel](../reviews/2026-12-14-thor-gdn-spills-qa-brief.md)
agreed on checking all four outputs as raw bits and measuring the complete
verification step. [Kimi](../reviews/2026-12-14-thor-gdn-spills-qa-kimi.md),
[agy](../reviews/2026-12-14-thor-gdn-spills-qa-agy.md) and
[Grok](../reviews/2026-12-14-thor-gdn-spills-qa-grok.md) suggested computing
the query–key product before loading the initial state. Each proposed
a different order for the other products. [Muse](../reviews/2026-12-14-thor-gdn-spills-qa-muse.md)
suggested delaying the query load until after the value store.

We screened [28 variants](../reports/data/2026-12-14-thor-tree-verify/spill-system.json)
at 32 nodes and batches 4–8 on both hosts. A change that moved the
query–key product to preparation altered BF16 outputs in all four variants
of that design. Each of the 24 remaining variants took longer on average
than the current kernel on both hosts. The smaller changes suggested by
the reviewers added 1.24–1.63% for the Kimi order and 0.92–1.02% for the
delayed query. Combining both state projections eliminated the spill
slots but increased shared memory from 98,304 to 102,408 bytes. The time
for preparation, inversion and projection together increased by 0.45%
and 0.18% on the two hosts. We kept the current order.

The standalone benchmarks initially used the CUDA 13.3 assembler bundled
with Triton. The server loaded FlashInfer 0.7.4, which selected the
system CUDA 13.0 assembler. The two produced different machine code
and 38 versus 28 local words for the same wide projection. We repeated
the sweep and [kernel benchmarks](../reports/data/2026-12-14-thor-tree-verify/system-compiler.json)
with the server's assembler. The original projection in the repeated
sweep matched all 33,536 bytes of the server's executable kernel section
on both hosts. One cubin differed only in debug line tables. The benchmark
tools now report the assembler build.

## Accepted state and history windows

The [snapshot review](../reviews/2026-12-14-thor-snapshot-qa-brief.md)
covered aliasing, tracking a second endpoint and launch order.
[Kimi Code](../reviews/2026-12-14-thor-snapshot-qa-kimi.md)
flagged a missing negative-slot check on the single-request path. Passing
a pool with extra space before the first row reproduced a write into that
space. Both 16- and 32-node kernels now leave it intact. This was an injected
invalid index. We have no evidence that ordinary single-request batches
supplied such an index.
Changing the grid alone slowed the 48-layer comparisons by 2.7–5.2%.
[Grok](../reviews/2026-12-14-thor-snapshot-qa-grok.md) proposed
reusing work over all 128 value columns. A 16 × 128 tile with adjacent
programs on the same head won the 48-layer follow-up. The production
kernel retains the 32-position reduction and original checkpoint path.

[Kimi Code](../reviews/2026-12-14-tree-convolution-qa-kimi.md) and
[agy](../reviews/2026-12-14-tree-convolution-qa-agy.md) found that
the old convolution had no guard for a negative single-request slot, and
that batched history writes only checked the destination. A protected extra
row exposed four writes before the logical pool and four writes to an active
window from an invalid source in 16 cases. The shared implementation
clamps reads to slot zero and skips every history write with an invalid
source or destination. It still initializes the per-row output. Returning
early, as one suggestion proposed, could leave uninitialized values in the
verify input. The same probes found zero unwanted writes and all four
valid writes after the fix. The large state and projection tensors retain
their strides. Only the small linearly indexed inputs require a dense view.

Kimi proposed four nodes per convolution block. agy proposed the whole
tree per block. We measured these and intermediate group sizes. Four
nodes with 64 channels on one warp had the best geometric mean across
the eight follow-up shapes on each host. Each node retains its own history.

## Slot lifetime and graph replay

For the [integration review](../reviews/2026-12-14-tree-integration-qa-brief.md),
Kimi and agy asked whether reusing a request slot could leave stale lengths.
We checked SGLang 1.0.0's `DFlashDraftInputV2.prepare_for_decode` and
`decode_alloc_lens`. They size the reservation in current request order
with two steps of headroom. A longer reservation is permissible for the
Triton full mask because its live offsets come from the device prefix.
It cannot replace an exact CPU mirror. In `FutureMap`, publication writes
the new lengths and records an event. It does not free a request. The
scheduler relays the rest of the payload after the worker returns. The
grammar case flagged by agy takes the chain because `ax_chain.tree_round`
rejects grammar requests before selecting a candidate tree.

The prefill test now poisons two occupied physical state slots, then
runs SGLang's deferred clear and checkpoint copy using a non-identity
mapping before replay. Both graph modes matched the eager outputs and
state across six replays. The test uses the SGLang runner and state-pool
methods with synthetic storage. On Thor a slot probe substitutes for the
last FlashInfer operation. The SM100 graph stays opt-in.

The [runtime test](../../ax-engine-sglang/tests/gpu_runtime_check.py)
reuses one index tensor for three successive publications. It exercises
SGLang's real length relay with and without a CPU mirror, then compares
the device masks with exact masks. In server diagnostics the expensive
extra checks are controlled by `AX_CHECK=1`. The upstream SGLang
reservation contract still matters when those checks are off.

## What the Rust comparison tests

All four [cache reviewers](../reviews/2026-12-14-tree-core-qa-brief.md)
asked for a direct check of the loaded backend and the actual prefix hits.
SGLang's radix index tracks prefixes across requests. The AX candidate
tree proposes and verifies tokens inside a decoding round. Changing the
radix index leaves those candidate kernels intact.

The experiment selects the bundled module with compilation disabled,
checks the class printed by the server and rejects a silent fallback.
[agy](../reviews/2026-12-14-tree-core-qa-agy.md) and
[Kimi](../reviews/2026-12-14-tree-core-qa-kimi.md) asked to hold the
node count and slot count constant. Both are checked separately from cache
hits. The shared prefix is 1,024 tokens, four tracking intervals, which
leaves room for all eight requests in the 16,384-token pool.
[Muse](../reviews/2026-12-14-tree-core-qa-muse.md) recommended separate cold
and warm cases. We flush the serving cache before each group and prime
only the warm case. The host page cache is left alone. Following
[Grok](../reviews/2026-12-14-tree-core-qa-grok.md), we also check how many
tokens arrived in the first nonempty response chunk. The timing protocol
uses a fresh process per backend and a shuffled block of workloads per
repeat, with the same order on both sides of a pair.

## Retesting changed answers

The [quality review](../reviews/2026-12-14-tree-quality-qa-brief.md)
followed one newly incorrect numerical answer. The first 134 tokens
matched. The new response reported 12 years to break even. Positive
profit starts in year 13. A separate run with a higher output limit
answered this question correctly and missed a different question.
The two tests reused the same questions.

[Kimi Code](../reviews/2026-12-14-tree-quality-qa-kimi.md)
and [agy](../reviews/2026-12-14-tree-quality-qa-agy.md) asked us to inspect
the focal requests themselves. The earlier state checks on other inputs
could miss errors when requests leave a group. [Grok](../reviews/2026-12-14-tree-quality-qa-grok.md)
proposed holding the group together by ignoring EOS. We used a separate
672-token control to keep every request active through the two positions
of interest and excluded it from scoring. [Muse](../reviews/2026-12-14-tree-quality-qa-muse.md)
proposed disabling the launch changes under the same schedule. The
test switches off all three new tree options. The existing chain ring
options stay the same as in the original build. In particular,
`AX_GDN_VERIFY_TILES=0` alone would leave the three tree options enabled.

The four reviewers agreed that a changed answer does not identify a
cause. Two implementation details matter. The Triton path uses the
host reservation to allocate space, and each request's actual GPU
length determines the active mask offsets. A longer reservation can be
valid. Also, changing the output tile does not by itself prove that
reduction order or results changed. We compared actual masks, GDN
outputs and committed states. We also captured the target scores at the
first difference and compared matched request layouts across builds.

The [102 prefill orders](../reports/data/2026-12-14-thor-tree-verify/answers-focus.json)
produced identical output IDs and verification counts for all 816 requests
between builds. Both builds also reproduced the two wrong answers.
Reading full target scores during the test
[changed the observed schedules](../reports/data/2026-12-14-thor-tree-verify/answers-marked.json)
for ten of 21 concert groups. We kept the relevant rows on the GPU
and [deferred the reads](../reports/data/2026-12-14-thor-tree-verify/answers-deferred.json)
until the end. That recovered the original passive schedules on both
builds and confirmed identical score vectors within each order.

The [blinded review](../reviews/2026-12-14-tree-answers-qa-brief.md)
gave all 17 distinct open-answer pairs a tie. The
[majority](../reports/data/2026-12-14-thor-tree-verify/blind-results.json)
passed both sides of R07.
[Grok](../reviews/2026-12-14-tree-answers-qa-grok.md) identified a real
error about one-element tuples missed by
[Kimi Code](../reviews/2026-12-14-tree-answers-qa-kimi.md),
[agy](../reviews/2026-12-14-tree-answers-qa-agy.md) and
[Muse](../reviews/2026-12-14-tree-answers-qa-muse.md).
Both sides made the same error. We retained all votes and count R07
as a failure for both in our assessment.

We kept the current scope of the tree changes. The
[original scores](../reports/data/2026-12-14-thor-tree-verify/answers.json)
include all misses. A result from one schedule cannot qualify the tree
route for the verified profile. Sampled decoding needs separate evidence.

## Reviewing the measurements

The [results panel](../reviews/2026-12-14-native-results-qa-brief.md)
checked the first version of the serving and Rust reports at `6f619e6`.
All four reviewers favored keeping the current prefix index selection
on this workload. The fixed cache experiment had 768 matched outputs
and counts, with throughput changes below 0.10% in magnitude.

- [Kimi Code](../reviews/2026-12-14-native-results-qa-kimi.md) distinguished
  request verifications per second from the speed of a GPU kernel.
  We kept the primary comparison at 12 restart pairs and distinguished
  nonstreaming HTTP throughput (+7.77% at C8) from separate C8 streams
  at the same output budget (+7.08%).
- [agy](../reviews/2026-12-14-native-results-qa-agy.md) and
  [Muse](../reviews/2026-12-14-native-results-qa-muse.md) proposed
  including the initial, more dispersed automatic-sizing trials. We
  computed the [sensitivity to those trials](../reports/data/2026-12-14-thor-tree-verify/sensitivity.json).
  The estimate changes from +4.31% to +4.37% at C8. The measured pass
  order was the same as with 32 nodes. The shorter passes sent 20
  requests at concurrency above one. We corrected the recipe.
- [Grok](../reviews/2026-12-14-native-results-qa-grok.md) and Muse
  asked for the paired latency interval. For the short 20-request run,
  host-level changes in median first-token time went in opposite directions.
  We report both the pooled medians and the paired ratios. Grok also
  found that the verification counts in the 128-token shared-prefix
  test moved differently on the two hosts. We added that breakdown.

Muse proposed using only the fixed-group speedup to describe the cost of
verification. We report both submission methods. Grouping controls some
variation in outputs and counts but changes queueing and utilization.
Neither estimate isolates kernel time. Checking the timestamps also
showed that both initial fixed-group runs started the original build
first, with other trials before the integrated runs. We corrected the
initial order in the report. We repeated the same requests using
[eight balanced launch pairs](../reports/data/2026-12-14-thor-tree-verify/fixed-restarts.json).
Each pair ran back to back on one host. All 1,120 grouped outputs and
counts matched and C8 throughput rose 6.17%. The subsequent 4,800 short
independent streams per build reproduced the increase in median TTFT,
with all eight paired changes above zero.
