# B200 · Qwen3.8-27B NVFP4: GDN prefill in the breakable prefill graph (2026-11-28)

Qwen3.8-27B NVFP4 (ModelOpt mixed precision) with the DFlash2 drafter on one B200 (SM100), a fresh pod.
SGLang 0.5.23, torch 2.14.1, FlashInfer 0.7.2, Triton 3.8.0, FlashInfer cute-dsl FP4 GEMMs, `trtllm_mha`
attention, FlashInfer autotune off, 8,192-token prefill chunks, breakable prefill CUDA graphs on, radix
cache off. AX GDN replay 8 (`AX_GDN_CHAIN_REPLAY=1`, fp32 SSM state) with the launch defaults of
`results/b200_gdn_verify` (verify tiles and projection views). Stock vLLM 0.34.0rc1.dev1105+g2f170a0fe
(DFlash2, 7 speculative tokens, FP32 Mamba state) on the same pod, five servers.

Workload and pooling as in `results/b200_gdn_verify`: 128 greedy tokens, 8 prompts per workload at one
client and 24 at eight, two sweeps per server, the first sweep of every server dropped (both engines);
n = servers.

## Where the eight-client prefill step went

`results/b200_gdn_verify` left math 3.6% behind vLLM and traced it to prefill steps. SGLang's breakable
prefill graph replays the dense layers in captured segments and runs every attention and Gated-DeltaNet
layer eagerly between them, 64 breaks for this model. py-spy could not attach (no ptrace on the pod), so an
in-process profiler (`axprof/sitecustomize.py`, loaded through `PYTHONPATH`) wrapped
`BreakableCUDAGraph.replay` and timed each segment and break on the host:

| Per prefill step (host) | Segments | Breaks | Captured segments | Eager breaks |
|---|---:|---:|---:|---:|
| New defaults (`prof-r3`) | 65 | 64 | 1.1 ms | 22.1 ms |
| + `AX_GDN_PREFILL_POOL` (`prof-pool`) | 65 | 64 | 1.1 ms | 19.7 ms |
| + `AX_GDN_PREFILL_GRAPH` (`graph-r1`) | 17 | 16 | 0.6 ms | 2.2 ms |

A Gated-DeltaNet break took about 0.4 ms of host time and an attention break about 0.2 ms, against about
10 ms of GPU work per step: prefill steps were bound by kernel launches, and a prefill step at eight
clients stalls every running request. (With 2 ms sampling the profiler itself cost about 10% throughput;
the timings above are from runs with sampling off or at 1 s.)

## Changes

- `AX_GDN_PREFILL_POOL=1`: SGLang's `FlashInferGDNKernel.extend` gathers each request's state from the
  pool, widens indices and `cu_seqlens` to int64, runs FlashInfer into a fresh buffer and scatters it
  back. FlashInfer's `chunk_gated_delta_rule` takes the pool with `state_indices` and updates it in
  place, so the wrapper calls it that way. The Q/K/V prepare (two copies and two `l2norm_fwd` launches
  when q/k/v are strided views, as at this model's 10,240 channels) runs as one Triton launch
  (`ax_gdn_qkv_prepare.py`): 20 µs of host time against 67 µs, outputs bitwise equal for 1 to 4,096
  tokens (`prep_kernel.py`). States and outputs of the in-place call were bitwise equal to SGLang's
  (`pool_check.py`). Only the fp32 pool without state checkpoints.
- `AX_GDN_PREFILL_GRAPH=1`: SGLang already captures the KDA extend inside breakable prefill graphs through
  backend hooks (`supports_prefill_graph_extend`, `init_prefill_graph_metadata`,
  `refresh_prefill_graph_metadata`, `kda_prefill_graph.py`); its GDN backend has none. The plugin gives
  the GDN backend those hooks for the FlashInfer extend on an fp32 pool, following the KDA design: per
  bucket a static `cu_seqlens`, conv block table and slot table for up to eight sequences, refilled before
  each replay with one pinned host-to-device copy. Padded sequences are empty and point at PAD_SLOT_ID
  (conv) or the reserved slot 0 (FlashInfer); rows past the batch are zeroed. The captured chain runs the
  same kernels as the eager extend. Batches that do not fit replay no graph (SGLang's vote), and anything
  else (bf16 pool, Mamba extra buffer, target verify) keeps the eager path.

Both are now SM100 launch defaults for DFlash on Qwen3.8 GDN targets with 128-wide heads; the graph only
when prefill CUDA graphs are on. Not enabled for the tree route (one server each, below).

## Results

Output tok/s, code / math / chat. First token: p50 / p90.

| Eight clients | n | tok/s | Against vLLM | First token | Tokens per verify |
|---|---:|---:|---:|---:|---:|
| AX GDN replay 8, `b200_gdn_verify` defaults | 7 | 2,832.1 / 2,884.3 / 1,788.8 | +8.6 / +2.7 / −1.9% | 0.063 / 0.074 s | 6.05 / 5.83 / 3.13 |
| + `AX_GDN_PREFILL_POOL` (SGLang prepare) | 2 | 2,986.7 / 2,938.6 / 1,824.2 | +14.6 / +4.6 / +0.1% | 0.062 / 0.077 s | 6.22 / 5.81 / 3.14 |
| + POOL + `AX_GDN_PREFILL_GRAPH` (SGLang prepare) | 3 | 2,909.1 / 3,096.5 / 1,920.6 | +11.6 / +10.3 / +5.4% | 0.043 / 0.068 s | 6.26 / 5.90 / 3.11 |
| **+ POOL + GRAPH + one-launch prepare (new defaults)** | 4 | **3,046.9 / 3,137.7 / 1,921.6** | **+16.9 / +11.7 / +5.4%** | **0.041 / 0.067 s** | 6.09 / 5.82 / 3.14 |
| Stock vLLM DFlash2 | 5 | 2,606.8 / 2,808.5 / 1,822.7 | | 0.079 / 0.102 s | |

| One client | n | tok/s | Against vLLM | First token |
|---|---:|---:|---:|---:|
| AX GDN replay 8, `b200_gdn_verify` defaults | 7 | 771.6 / 689.1 / 439.7 | −8.9 / −0.4 / −2.0% | 0.036 / 0.038 s |
| + POOL | 2 | 784.7 / 692.7 / 443.5 | −7.3 / +0.1 / −1.2% | 0.034 / 0.036 s |
| + POOL + GRAPH | 3 | 825.7 / 735.1 / 458.5 | −2.5 / +6.2 / +2.2% | 0.023 / 0.025 s |
| **+ POOL + GRAPH + one-launch prepare (new defaults)** | 4 | **827.4 / 736.4 / 459.7** | −2.3 / **+6.4 / +2.4%** | **0.023 / 0.025 s** |
| Stock vLLM DFlash2 | 5 | **846.6** / 691.9 / 448.8 | | 0.030 / 0.031 s |

Eight clients per server (second sweep, code / math / chat): new defaults 3,137 / 3,045 / 1,856,
2,946 / 3,272 / 1,887, 2,984 / 3,042 / 2,010 and 3,130 / 3,205 / 1,941; vLLM 2,503 / 2,725 / 1,983,
2,520 / 2,901 / 1,849, 2,912 / 2,929 / 1,702, 2,831 / 2,699 / 1,804 and 2,352 / 2,803 / 1,798.

- **Eight clients now lead vLLM on every workload.** Every AX server beat every vLLM server on code and
  math; on chat the slowest AX server (1,856) sits under the fastest vLLM server (1,983), and the pooled
  lead is 5.4%. The first-token p50 fell from 63 to 41 ms (vLLM 79 ms).
- **One client.** Capturing the prefill also cut one-client first token from 36 to 23 ms and leads vLLM on
  math and chat; code stays 2.3% behind (decode-bound).
- **Outputs.** All 24 one-client greedy outputs were identical to the baseline's with POOL, with POOL +
  GRAPH, and with the one-launch prepare. Eight-client outputs depend on batch composition and the
  baseline's seven servers agreed on only 23 of 72 prompts, so they were not compared.
- **POOL and the prepare alone** moved eight clients by +5 / +2 / +2% on two servers, within the
  server-to-server spread; with the graph they remove host time the captured chain would otherwise record.

### Tree 32 (one server each, not a default)

`FC1_DFLASH_TREE` with `AX_GDN_VERIFY_TILES=1` and the harness's FlashInfer attention (not the tuned B200
tree lane with `trtllm_mha` and `AX_CHAIN_ATTN`):

| Lane | One client | Eight clients |
|---|---:|---:|
| Tree 32 | 792.6 / 701.2 / 417.0 | 2,326.6 / 2,231.4 / 1,338.0 |
| Tree 32 + POOL + GRAPH | 864.7 / 747.9 / 431.6 | 2,185.6 / 2,476.4 / 1,397.2 |

The graph is captured on the tree route too and left all 24 one-client outputs unchanged; one server per
lane is not enough to set a default.

## Review

Codex reviewed the three modules against the SGLang sources. Fixed: the graph hooks advertised support
for a bf16 state pool (SGLang runs FlashInfer on bf16 on SM100) and would have raised at capture; the
tables now size to the runner's synthetic capture batch when it holds more sequences than
`AX_GDN_PREFILL_GRAPH_SEQS`; the one-launch prepare checks devices and keeps its int32 token offsets in
range. Kept: padded sequences share slot 0 in `state_indices` although FlashInfer asks for unique ids;
slot 0 is the pool's reserved dummy row and never holds a request. graphf-r3/r4 ran the reviewed code;
the changes do not touch this launch (fp32 pool, at most two capture sequences per bucket).

## Files

- `fin/<lane>/results/27b-nvfp4/<route>/`: passes, launch flags and server logs; `fin/prof-*`,
  `fin/graph-r1/axprof`: profiler replay timings and stacks.
- `pg/results-vt/27b-nvfp4/dflash2*`: vLLM servers; `pg/ab*.txt`, `pg/queue*.sh`: lane queues.
- `axprof/`, `prof.sh`, `spy_agg.py`: the in-process host profiler and its aggregator; `pool_check.py`,
  `prep_kernel.py`: bitwise checks of the in-place call and the one-launch prepare.
