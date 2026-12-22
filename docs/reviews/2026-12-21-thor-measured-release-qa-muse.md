Verdict: Approve the df-thor-01/02 launch advice; spot-checked rates, latencies, match counts and commands agree.

1. [README.md](../../README.md) Tendem C4/C8 mixes slot counts. It quotes 177.60/113.25 at C4 from four slots with 273.57/156.86 at C8 from eight slots in [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md), then advises `serve 8`. Eight-slot C4 there is 176.83/113.09, and final 4160-pool `serve` measures 177.29/274.18. Action: quote eight-slot C4 or label `serve 4` vs `serve 8`, and note the pool.
2. [README.md](../../README.md) “width eight reduced 88-question time 45.19→44.53s” omits protocol. Those are refill means; fixed means are 60.42→58.15s. Action: add “with continuous refill”.

Limits: read-only working tree; no reruns, servers or external logs; spot-checked profile-choice, sustained, paired-answers `after_stress` and validation only.
