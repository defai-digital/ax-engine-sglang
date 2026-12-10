Read-only review complete. No files changed, no hosts contacted, no programs started.

## Verdict

The prototype is a clean separation test: ring stays size 3 for relay, admission drops to slots 0–1. I found no certain deadlock in the matched-config case, but one real hang mode under config skew, bounded late-admission and abort delays, and one product risk: the trigger has no opt-in gate, so it would silently change any PP2 spec depth-1 run, not just this lab trial.

## What the diff does in the loop

In [compact-pp-slots.diff](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/compact-pp-slots.diff:8-12), slot 2 skips `get_next_batch_to_run` and raises if its own `running_batch.reqs` or `last_batch` is non-empty. Ingest, req forwarding, output exchange, result processing, and ring order still run for slot 2. The pinned `event_loop_pp` already guards every downstream step on `mbs[mb_id] is None` (proxy recv/send, output send/recv, `d2h_event.synchronize`, result processing), so a permanently-`None` slot 2 is a supported idle shape, not a new wire state. The [feature relay](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py:96-104) is untouched: same ordered prefix, same presence checks before replay, same verifier.

Send/queue balance still holds. The last rank appends to its output queue only on launch (slots 0–1) and pops when `mbs[next_first_rank_mb_id]` is non-`None`, which for PP2/loop-3 fires on iterations 1 and 2. That is 2 sends per turn for 2 launches, with the same one-iteration send delay as the 3-slot run. Result processing lag stays 2 iterations because ring order is unchanged.

## Stall edge cases

- **Config skew hangs the ring.** The skip decision depends on `_pp_spec_relay`, `pp_loop_size == 3`, and `pp_size == 2` agreeing on both ranks. If one rank has spec relay or async depth set differently, one rank admits on slot 2 while the other idles, so proxy/output send/recv pairs mismatch and NCCL stalls. The startup log in the [diff](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/compact-pp-slots.diff:20-21) is the only agreement signal, and nothing cross-checks it. Any skew test must fail fast with a timeout, not hang.
- **A spurious raise kills one rank and hangs the other.** The `RuntimeError` escapes `event_loop_pp`, so that scheduler dies while its peer blocks in recv. The harness must capture both ranks' logs and treat raise-plus-timeout as one failure.
- **No new strand in the output queue or `d2h_event`.** Sends precede the overwrite of `mbs[mb_id]`, and the `d2h_event.synchronize()` guard already skips `None` slots. Pause, idle, and retract paths read slot 2 as empty and write nothing into it: `_retract_batches` only collects from the per-slot pairs, and `on_idle` does housekeeping without touching `running_mbs`.

## Late-request edge cases

- **Open-loop arrivals during slot 2 wait one extra iteration.** Ingest and forwarding still run on slot 2, but admission waits for slot 0 or 1. Closed-loop C1/C4 turnover is nearly unaffected because the next request arrives after its slot frees anyway, but a p99 admit-delay check is needed before generalizing beyond the bench.
- **Burst prefill parallelism drops 3→2.** With 512-token chunks and short prompts this should be small, but C4 burst TTFT distribution (not just median) must be compared, since two slots now absorb the initial burst.
- **No change to per-request result latency once admitted.** Processing lag is still 2 iterations, and capacity digests are still taken at the same per-iteration point on both ranks.

## Cancellation, abort, and pause edge cases

- **Chunked-abort processing runs 2× per turn instead of 3×.** `get_next_batch_to_run` calls `process_pending_chunked_abort()` globally, so skipping slot 2 delays abort draining by at most one iteration. Bounded and small, but add a mid-run abort test.
- **Running-request aborts keep the old cadence.** Each slot's requests are filtered on that slot's own turn, so abort latency stays up to one full ring turn. There is no slot-2 running state to abort.
- **Retract, pause, and release paths are safe for the assertion.** They never insert into `running_mbs[2]` or `last_mbs[2]`, so the raise should never fire; a soak run with aborts, finishes, and an idle→busy transition must prove that.

## Lab-only risk to fix before any wider use

The trigger is ungated: any run with spec relay, PP2, and loop size 3 takes the new path, including native EAGLE and any future PP2 spec user of this image. The disagg loops are unaffected (different planners), but EAGLE/DSpark/DFlash in `event_loop_pp` are affected. Gate it behind an explicit `AX_*` flag with the usual version anchor before any non-lab boot.

## Invariants needing test coverage if throughput improves

1. Both ranks log the reserve line with loop size 3; a skew-injection test fails fast instead of hanging.
2. Reserved slot stays empty under aborts, finishes, retracts, pause/resume, and idle→busy soak; zero raises.
3. Output-queue length stays bounded over a long run; no proxy/output type mismatch in either rank log.
4. Graph replay on both ranks with no eager fallback, plus a per-rank batch-size histogram and per-size GPU spans (size-1 vs size-2 at 34/28: 45.8/43.8 ms is only the size-2 point).
5. TTFT distributions at C1/C2/C4, burst-start TTFT, and accept counters (`spec_total_num_accept_tokens` per forward) matching the 3-slot arm.
6. Unit tests for the spare predicate: only microbatch 2, only spec + PP2 + loop-3, pause interplay, and no effect on disagg planners.

## What would falsify the batch-packing hypothesis

The hypothesis is that 2 admission slots repack C4 into size-2 verifies and that this repacking buys throughput. Falsify it with any of these on the same NIC setting:

- The trace keeps roughly 16 size-1 and 8 size-2 steps, as in the [34/28 run](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md:351-358). Packing did not change, so slots were not the lever.
- Size-2 share rises but C4 stays within the observed 6–12% boot/pass spread. Batch shape alone is then not evidence of better serving, per the brief.
- Front-rank host wait regresses from ~11 ms toward 99.5 ms. That would show the depth-1 wait gain needed 3 admission slots, not just a size-3 relay ring.
- Size-2 GPU step cost rises enough to erase the packing gain, or C1/C2 regress on admission delay while C4 is flat.

The confirming pattern is wait stays ~11 ms, size-2 share rises, per-token verify cost falls, and C4 beats the same-NIC 3-slot arm across repeated boots.

## Engine vs NIC vs quality

Run all three arms (stock, 3-slot candidate, compact prototype) on the same temporary RX-only setting, and report three separate deltas: compact vs 3-slot (the engine question), 3-slot vs stock (baseline), and one arm RX-only vs original (the NIC question). Never compare compact-on-RX-only against the [original-NIC numbers](/Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md:441-447) as an engine win. Record both ranks' socket path on the dedicated lane, restore NIC settings after, and verify. Quality gate is absolute: anything below 8/8 objective answers at any load, or a drop in accept counters, is a failure even if throughput rises. C4 text-digest mismatches are expected scheduling nondeterminism (within-route repeat agreement was already only 4/8) and stay informational.
