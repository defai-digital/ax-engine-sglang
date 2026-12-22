**Verdict:** the occupancy gate is sound for Tendem, but fix 1 and 2 before publishing. I ran nothing; line numbers refer to `check_thor_capacity.py`.

1. **High, false pass (151–161).** Any log growth is accepted. If the log has HTTP access lines but not scheduler warnings, retractions read as zero. Require a `Prefill batch` line after the starting offset.
2. **High, unproven detection.** The cited undersized controls cover only Tendem. Run Qwen4 at 1,792 KV positions per slot. It must peak at `slots-1` and exit 1.
3. **Medium, false pass (201–206).** Later serial references follow concurrent bursts, so persistent state corruption could affect both sides equally. The sentinel covers one prompt. Compare all ten serial digests with a fresh start.
4. **Medium, false pass.** Nothing requires an early stop. Require `length_finishes < slots` in both EOS groups' concurrent runs.
5. **Medium, false pass (139, 208).** One sample with the right request count suffices, so stray traffic could fill the missing slot. Require serial `max_num_running_reqs == 1` and `max_at_full >= slots * prompt_length`. Recorded Tendem runs satisfy both.
6. **Medium, wrong cause.** Too few recurrent slots would also look like a KV shortage. Record the resolved recurrent slot count.
7. **Low, false fail.** `--require-exact` will probably fail on throughput servers, which previously showed 90–96 differences in 192. Reject it when deterministic inference is off.

Missed samples are a low risk: passing exact-limit Tendem bursts had at least nine full samples.

**Before justifying launch settings**, for each model, slot count and page/chunk profile, I would require:

- Fresh undersized/selected/selected/undersized starts, with undersized failing on occupancy and selected passing 4/4 without retractions.
- Logs confirming target KV, draft KV and recurrent allocations.
- Matching serial digests across starts. Deterministic profiles must also pass `--require-exact`.

Then claim only that the pool was sufficient for these workloads, not that it is the minimum or bounds CUDA peak memory.
