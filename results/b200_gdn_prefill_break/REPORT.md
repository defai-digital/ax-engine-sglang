# B200 · Qwen3.8-27B NVFP4: FlashInfer prefill between graph segments, one-store verify conv (2026-11-29)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one B200 (SM100), a fresh pod
(2 x Xeon 6972P, 20 CPUs). SGLang 0.5.23, torch 2.14.1, FlashInfer 0.7.2, Triton 3.8.0, FlashInfer cute-dsl
FP4 GEMMs, `trtllm_mha` attention, FlashInfer autotune off, 8,192-token prefill chunks, breakable prefill
CUDA graphs on, radix cache off. AX GDN replay 8 with the launch defaults of
`results/b200_gdn_prefill_graph` (commit 46f5dcd). Stock vLLM 0.34.0rc1.dev1105+g2f170a0fe (DFlash2,
7 speculative tokens, FP32 Mamba state) on the same pod, five servers, interleaved with the AX servers.

Workload and pooling as in `results/b200_gdn_prefill_graph`: 128 greedy tokens, 8 prompts per workload at
one client and 24 at eight, two sweeps per server, the first sweep of every server dropped (both
engines); n = servers.

## Where eight-client chat time went

`results/b200_gdn_prefill_graph` left chat with the thinnest lead. Both engines were traced with the torch
profiler over 24 eight-client chat requests (3,072 output tokens; `AX_SWEEP_PROFILE=8:chat:24`,
`prof_vllm24ns.py`) and summed per kernel (`trace_tok.py`). The per-kernel time is exclusive: a kernel
launched with programmatic dependent launch starts while its predecessor runs and waits for it, so its
recorded duration overstates it (the layer norm after the verify read 43 µs per token inclusive and 6.6
exclusive).

| GPU time per output token | AX GDN replay 8 | vLLM |
|---|---:|---:|
| Busy | 492 µs | 469 µs |
| FlashInfer GDN prefill kernel | 30.9 µs (123 µs per launch) | 5.2 µs (19 µs per launch) |
| GDN verify + fold + gated norm | 72.2 + 19.5 + 6.6 = 98.3 µs | 82.1 µs (one fused CUDA kernel) |
| Verify conv | 26.9 µs | 11.5 µs |
| Norms and FP4 / FP8 quantization | 41.5 µs | 30.6 µs |
| All GEMMs | 201 µs | 229 µs |

- **The captured FlashInfer launch paid for its padding.** The prefill graph of 46f5dcd captured
  FlashInfer's chunked prefill over eight table slots. Its grid follows the sequence count and an empty
  padded sequence costs as much as a real one (the state round trip): about 36 µs per
  ⌈sequences × 48 / 148⌉ (`fi_bench.py`, `fi_bench3.py`, GPU time inside a CUDA graph: one sequence
  35 µs, two 36 µs, four 83 µs, eight slots with one real sequence 121 µs). About 60% of eight-client
  prefill steps carry one sequence, 22% two.
- **The verify conv stored every window three times.** SGLang's `_causal_conv1d_update_kernel` saves the
  K − 1 inputs after every draft token; on the deduplicated window view (draft tokens + K − 2 columns per
  channel) that is 24 stores for 10 columns, after a [state, channels] tile that rebuilds the conv state.

## Changes

- `AX_GDN_PREFILL_GRAPH_KERNEL=break` (new default of `AX_GDN_PREFILL_GRAPH`): FlashInfer's chunked
  prefill runs between two graph segments (`eager_on_graph`) over the batch's own sequences; everything
  else of the Gated-DeltaNet extend stays captured. 65 segments instead of 17, host time per prefill step
  4.8 ms instead of 2.8 ms (`fin/brk-r1/axprof`), and the launch costs 35 µs instead of 121 µs in 48
  layers. `graph` keeps the captured launch.
- `AX_GDN_VERIFY_CONV=1` (`ax_gdn_verify_conv.py`): a Triton kernel for the chain verify conv on
  deduplicated windows (K = 4): the state and each input read once, each window column stored once, the
  final state stored from registers; 21 stores for 35, SGLang's accumulation order. Outputs, conv states
  and windows were bitwise equal to SGLang's kernel for 1, 4 and 8 requests with and without bias
  (`conv_bench3.py`). Tree verify, decode, dense windows and launches of fewer than four requests keep
  SGLang's kernel.

| Verify conv, GPU time per launch (CUDA graph) | 8 requests | 4 | 1 |
|---|---:|---:|---:|
| SGLang, 256 channels / 4 warps | 11.9 µs | 8.3 µs | 5.8 µs |
| `AX_GDN_VERIFY_TILES`, 64 / 2 | 9.4 µs | 5.0 µs | 3.5 µs |
| `AX_GDN_VERIFY_CONV`, 128 / 4 | 5.0 µs | 4.0 µs | 3.3 µs |

Both are SM100 launch defaults for DFlash on Qwen3.8 GDN targets with 128-wide heads (not the tree route,
not under the parity profiles).

## Results

Output tok/s, code / math / chat. First token: p50 / p90. Request time: mean seconds from send to last
token, same order.

| Eight clients | n | tok/s | Against vLLM | First token | Tokens per verify | Request time |
|---|---:|---:|---:|---:|---:|---:|
| AX GDN replay 8, 46f5dcd defaults (FlashInfer captured) | 3 | 3,088.7 / 3,192.8 / 1,961.9 | +16.8 / +15.5 / +10.0% | 0.042 / 0.065 s | 6.10 / 5.82 / 3.13 | 0.283 / 0.295 / 0.473 s |
| + FlashInfer between segments | 6 | 3,042.2 / 3,284.4 / 1,987.2 | +15.0 / +18.8 / +11.4% | 0.036 / 0.054 s | 6.08 / 5.81 / 3.13 | 0.266 / 0.278 / 0.448 s |
| + verify conv kernel, every batch | 6 | 2,988.9 / 3,332.1 / 2,143.6 | +13.0 / +20.5 / +20.2% | 0.035 / 0.056 s | 6.00 / 5.75 / 3.17 | 0.264 / 0.277 / 0.436 s |
| **+ verify conv kernel, four requests or more (new defaults)** | 6 | 2,899.5 / **3,304.1 / 2,170.8** | **+9.6 / +19.5 / +21.7%** | **0.035 / 0.056 s** | 5.94 / 5.70 / 3.20 | **0.265 / 0.280 / 0.429 s** |
| + verify conv kernel, every batch + `AX_NORM_FP4` | 3 | 2,670.5 / 3,458.5 / 2,087.0 | +1.0 / +25.1 / +17.0% | 0.035 / 0.058 s | 5.69 / 5.79 / 3.11 | 0.271 / 0.273 / 0.438 s |
| Stock vLLM DFlash2 | 5 | 2,644.6 / 2,764.4 / 1,783.5 | | 0.080 / 0.105 s | | 0.299 / 0.340 / 0.519 s |

| One client | n | tok/s | Against vLLM | First token |
|---|---:|---:|---:|---:|
| AX GDN replay 8, 46f5dcd defaults | 3 | 813.8 / 722.8 / 451.2 | −2.2 / +4.6 / +0.7% | 0.023 / 0.024 s |
| + FlashInfer between segments | 6 | 836.3 / 741.7 / 458.0 | +0.5 / +7.3 / +2.2% | 0.019 / 0.020 s |
| + verify conv kernel, every batch | 6 | 832.1 / 737.2 / 456.0 | −0.0 / +6.7 / +1.8% | 0.019 / 0.020 s |
| **+ verify conv kernel, four requests or more (new defaults)** | 6 | **835.3 / 740.7 / 457.6** | **+0.3 / +7.2 / +2.1%** | **0.019 / 0.020 s** |
| + verify conv kernel, every batch + `AX_NORM_FP4` | 3 | 871.7 / 753.2 / 471.4 | +4.7 / +9.0 / +5.2% | 0.019 / 0.020 s |
| Stock vLLM DFlash2 | 5 | 832.5 / 691.2 / 448.1 | | 0.030 / 0.031 s |

Eight clients per server (second sweep, code / math / chat): new defaults 2,721 / 3,309 / 2,189,
2,735 / 3,286 / 2,066, 3,367 / 3,352 / 2,202, 2,734 / 3,278 / 2,175, 3,309 / 3,325 / 2,203 and
2,694 / 3,276 / 2,197; vLLM 2,636 / 2,957 / 1,801, 2,936 / 2,685 / 1,681, 2,413 / 2,828 / 1,842,
2,416 / 2,737 / 1,839 and 2,922 / 2,638 / 1,764.

- **Eight clients lead vLLM on every workload, chat now by 22%.** Every AX server beat every vLLM server
  on math and chat. A request took 11 / 17 / 17% less time than on vLLM (code / math / chat).
- **FlashInfer between segments** lowered the eight-client request time 5.2 to 5.9% on every workload
  and the first-token p50 from 42 to 36 ms, and raised one client 1.5 to 2.8% (first token 23 to 19 ms):
  one client now leads vLLM on all three workloads.
- **The verify conv kernel** lowered the eight-client request time a further 1.0 / 0.1 / 2.7% (six servers
  each way, interleaved); every server with it ran chat faster (2,108 to 2,196 tok/s) than every server
  without (1,925 to 2,033). At one client it made requests 0.4 to 0.6% slower (six servers each way), at
  every tile tried (32 / 1, 64 / 2, 128 / 4, 256 / 8; `fin/ct*`), although the launch alone measures no
  slower. Launches of fewer than four requests therefore keep SGLang's kernel, which restored one client
  (835.3 / 740.7 / 457.6 against 836.3 / 741.7 / 458.0) and kept the eight-client gain.
- **Code tok/s at eight clients depends on one request.** A sweep is 24 requests in about one second, and
  the last code request has two greedy continuations, picked by batch composition: 28 to 35 verify rounds
  in 0.25 to 0.31 s, or 55 to 60 rounds in 0.43 to 0.47 s, which it finishes alone. A sweep that takes the
  long one reads about 2,700 tok/s and one that takes the short one 3,100 to 3,400. On the second sweep
  the long one was taken by none of the three 46f5dcd servers (one on its first sweep), two of six with
  FlashInfer between segments and four of six with the new defaults; vLLM shows the same two levels
  (2,413 to 2,636 against 2,922 and 2,936, last request 0.40 to 0.50 s against 0.31 s). The request time
  does not depend on it: code requests took 0.265 s with the new defaults against 0.283 s.
- **Outputs.** All 24 one-client greedy outputs were identical to the 46f5dcd servers' on every server
  with FlashInfer between segments and with the verify conv kernel (18 servers). `AX_NORM_FP4` changed
  18 of 24, as in `results/b200_gdn_verify`.
- **`AX_NORM_FP4` stays opt-in.** It raised one client by 4 to 5% (6.92 / 5.82 / 3.45 tokens per verify
  against 6.61 / 5.72 / 3.35) and math at eight clients, but eight-client code fell to 5.69 tokens per
  verify and its request time rose from 0.264 to 0.271 s (three servers).

## Not changed

- GDN verify + fold (98 against 82 µs per token). The fold already runs near memory bandwidth (48 layers
  × 8 requests × 48 heads of 128 × 128 fp32 read and written in one launch); folding inside the next
  verify would add a state write and the accepted steps to a latency-bound launch.
- Norms and quantization (42 against 31 µs per token): `AX_NORM_FP4` is the fused kernel and changes
  outputs.

## Files

- `fin/<lane>/results/27b-nvfp4/replay8/`: passes, launch flags and server logs. `base-r*`: 46f5dcd
  defaults; `brk-r*`: FlashInfer between segments (`brk-r1/axprof`: replay timings); `cv-r*`: + verify conv
  kernel on every batch; `ct<tile>-r*`: other tiles; `mb-r*`: new defaults; `nf-r*`: + `AX_NORM_FP4`;
  `profc`: the traced chat run (traces not kept).
- `pg/results-vt/27b-nvfp4/dflash2-r*`: vLLM servers; `pg/*.txt`, `pg/queue*.sh`: lane queues.
- `trace_summary.txt`: per-kernel time of both traces (`trace_tok.py`, `pg/kdist.py`);
  `pool_final.txt`: the pooled tables above (`pg/pool.py`, `reqstat.py`, `c1eq.py`).
- `fi_bench.py`, `fi_bench3.py`: FlashInfer prefill launch time by sequence count; `conv_bench3.py`:
  verify conv launch time and bitwise check.
