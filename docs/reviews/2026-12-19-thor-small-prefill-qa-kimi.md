**Recommended chunked list:**
`4, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024`.

This prepends three four-token-aligned graphs to `run_tendem_thor.sh:48`. Powers of two below 32 keep padding within the runner’s 2× limit for fragments of 2–31 tokens; existing ratios do so above 32. Size 4 directly covers the observed 835 = 831 + 4 case. Three additional graphs should retain most of the measured ≥10-second capture saving and consume less capture memory than 38 graphs. Keep the 64-token pages, 1,024-token chunks, and 4,608 KV positions per slot fixed.

**Smallest decisive A/B:** compare the current 13 sizes against **13 + 4 only**, at eight slots. Use balanced **A-B-B-A cold starts**, the second prompt set, three 24-stream passes per launch, and reverse request order halfway through. This isolates the observed miss before spending capture time on 8 and 16.

Accept only if:
- Every candidate pass has p95 TTFT ≤450 ms and no repeat of the first-group >500 ms pattern.
- Logs show a graph hit for every four-token prefill; the control must reproduce the miss, otherwise the result is inconclusive.
- All streamed/fixed outputs match serial references.
- Throughput stays within the documented 0.6% gate, capture remains ≥10 seconds faster than 38 graphs, and memory leaves the KV allocation intact.
- Near-limit capacity probes pass with full occupancy, zero retractions, and zero residual KV usage.

Rollback to the known-good 38-size configuration on any latency, hash, occupancy, retraction, or memory failure.

**Evidence versus assumptions:** the logs establish the size-4 miss/hit correlation; they do not prove that adding 4 alone restores latency. Benefits from 8/16, capture support and cost, behavior on new prompts, and one-token fragments remain untested.
