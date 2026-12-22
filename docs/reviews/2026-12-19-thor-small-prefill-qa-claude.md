**Recommendation:** in the chunked profile only, use `4 8 16 32 64 128 192 256 320 384 448 512 640 768 896 1024`.

**Evidence**
- Under the 2x rule, the 13 sizes miss only 1-15 tokens. Adding 4, 8 and 16 covers 2-15.
- One token still misses, as with 38 sizes.
- Page alignment, chunking and the KV pool stay unchanged.

**Untested**
- Only the first group was slow, so the cause may be a first-use eager cost, not every miss. Eight slow requests out of 72 are enough to set p95.
- I expect under 2 s of extra capture.

**A/B:** A = 13 sizes, B = 16. Run fresh eight-slot starts on one device, ABBA, with everything else identical. Don't send sub-16-token prefills during warmup.
1. Run the same 24 streams for three passes. Report the first group separately from later passes.
2. Run 24 new prompts.
3. At C1, send 1,024+r and 3,072+r tokens, r = 1, 2, 4, 5, 8, 9, 15, 16, 17. Lengths near 4,032 don't isolate small tails at C1.
4. Run `check_thor_capacity.py` and the staggered test.

**Accept B if both starts show:**
- graph hits for every 2-15-token prefill
- original-set p95 at most 450 ms, and no first-group request above 500 ms
- new-prompt p95 no worse than A
- throughput within 1% of A
- capture at most 2 s above A
- all IDs matching C1, zero retractions, and full occupancy on exact-limit groups

If A doesn't exceed 500 ms again, the latency result is inconclusive. If A's later passes miss without slowing, compare a 4-token startup warmup before adding graphs.

**Rollback**
- ID mismatch or retraction: return to 13 sizes and investigate.
- Latency failure only: use the automatic 38 sizes and accept about 10 s more capture.

Confirm four slots with one start before changing the shared launcher.
