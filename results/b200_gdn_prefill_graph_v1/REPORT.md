# AX prefill graph on B200 with SGLang 1.0.0

Measured 2026-12-17 on one B200 (SM100) with SGLang 1.0.0, FlashInfer 0.7.4 and
a source build of ax-engine-sglang. The target was Qwen3.8-27B NVFP4 with the
DFlash2 drafter.

`AX_GDN_PREFILL_GRAPH` is off by default. This run compares three settings:

- **off:** the default, SGLang's own prefill graphs.
- **break:** `AX_GDN_PREFILL_GRAPH=1`, FlashInfer launched between graph segments.
- **graph:** `AX_GDN_PREFILL_GRAPH=1 AX_GDN_PREFILL_GRAPH_KERNEL=graph`, FlashInfer
  captured in the graph.

Each setting ran on two server starts per route, in balanced order. All servers
used eight slots, 16,384 KV tokens, FlashInfer attention, FlashInfer CUTLASS FP4
GEMMs, an FP8 E4M3 KV cache and 128 greedy output tokens per request. Rates are
end-to-end output tok/s, averaged over the two starts.

| Route | Setting | C1 | C8 | C8 change (each start) | C8 median time to first token |
|---|---|---:|---:|---:|---:|
| Replay 8 | off | 316.42 | 1,356.07 | | 83.9 ms |
| Replay 8 | break | 326.93 | 1,591.52 | +17.4% (+22.0%, +13.2%) | 53.1 ms |
| Replay 8 | graph | 323.89 | 1,503.69 | +10.9% (+14.7%, +7.4%) | 57.6 ms |
| Tree 32 | off | 352.42 | 1,360.15 | | 85.9 ms |
| Tree 32 | break | 364.63 | 1,559.02 | +14.6% (+13.2%, +16.1%) | 69.5 ms |
| Tree 32 | graph | 361.91 | 1,525.23 | +12.1% (+9.8%, +14.5%) | 62.2 ms |

At one client, all 20 outputs matched the `off` server in every comparison. The
SM100 kernel check, `gpu_gdn_prefill_graph.py`, matched eager output and all
state slots for both `break` and `graph`, including slot reuse.

## Limits

The two `off` starts of Replay 8 differed by 9% at eight clients, so the size of
the gain is uncertain. The prompt set is small, and long prompts and longer
outputs were not tested. The default stays off until a larger run confirms the
result. Raw records are not in the repository.
