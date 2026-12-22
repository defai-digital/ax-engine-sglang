## Prioritized defects

1. **Draft-width metadata is wrong.** `benchmarks/sglang/bench_thor_answers.py:91` records `"width": slots`, so an eight-slot, width-six run is labeled width eight. The server checks at `bench_thor_answers.py:82-92` also do not verify the effective draft width, draft-attention backend, or deterministic mode. Record and validate these from launch/server metadata before attributing results.

2. **Normal-EOS output tok/s is not comparable when answers diverge.** The client reports generated tokens divided by wall time at `bench_thor_answers.py:109`; configurations producing shorter answers can therefore rank differently from completion throughput. Prefer `requests_min` and total wall time, gated by output hashes and scores.

3. **Submission-pattern order needs counterbalancing.** `bench_thor_answers.py:93` runs fixed then refill unless `--reverse` is supplied. Use opposite orders on the two starts.

4. **Bare launcher defaults do not reflect the measured deterministic profile.** `benchmarks/sglang/run_qwen4_5090.sh:63-65` defaults to automatic draft attention and width eight. The explicit sweep is unaffected, but a new convenience command should select Triton explicitly.

## Measured risks

- Deterministic DFlash2 matched target-only output in **176/176** pooled requests; throughput mode matched only **24–32/176**, with differing token counts.
- At qnormal4 refill, throughput mode trails deterministic output tok/s by **2.35%**, but leads requests/min by **0.98%**.
- At qnormal8 fixed, its apparent **25.3%** output-tok/s advantage becomes **45.1%** using requests/min because it emits fewer tokens.
- Frozen-length results favor width six at four-client saturation and width four at eight-client saturation; width eight leads C1.

## Hypotheses

Normal EOS and refill scheduling may reorder width winners because shorter generations provide fewer speculative rounds and change batch composition. Two pooled starts alone cannot establish that such differences repeat independently.

## Minimum evidence and preferred defaults

Complete the 12 proposed starts with reversed pattern order, verified launch metadata, per-start dispersion, and both submission patterns. Require **88/88 target-token matches per start/pattern**, zero cap hits, and the established **86/88** deterministic scores; investigate deviations. Add paired starts if rankings conflict.

Prefer **`triton`** as the Thor deterministic default. Until normal-EOS results exist, use **width 6 at four slots and width 4 at eight slots**. If workloads disagree, choose the normal-EOS requests/min winner for the normal-EOS command, retaining frozen-length defaults separately. Keep `AX_DFLASH_MIXED_GREEDY=0`; width six is valid with the selector disabled.
