# Jetson Thor: replay chain rounds and batched trees for the tree server

Run on November 29, 2026 on two Jetson Thor hosts (Thor-01 and Thor-02), one
server per host at a time. The runs retest ax-engine-sglang 0.6.3 on SM110
and measure the launch defaults that 0.6.4 adds for it (replay
chain rounds, batched trees, and the ring verify kernels), the Triton
attention default that 0.6.5 adds and the experimental tree size by batch
that 0.6.6 adds (run on November 29 and 30).

| Item | Value |
|---|---|
| Hosts | Jetson Thor, SM110, 122 GB unified memory, 120 W power mode, driver 595.78 |
| Image | `lmsysorg/sglang:v0.5.23-cu130`, PyTorch 2.14.1+cu130 |
| Target | `RadixArk/Qwen3.8-27B-NVFP4`, drafter `incoai/Qwen3.8-27B-DFlash2` |
| FP4 GEMMs | FlashInfer CUTLASS. FlashInfer has no cute-dsl `mm_fp4` for capability 110 |
| Driver | `benchmarks/sglang/hopper_tree_sweep.py` with `AX_SWEEP_FP4_BACKEND=flashinfer_cutlass` |
| Workload | 128 output tokens, greedy, thinking off; 8 prompts per family at one client, 24 otherwise |
| Timing | Two sweeps per server, the first dropped; `n` servers pooled per lane |

Each cell is code / math / chat. Percentages are `(reference / lane − 1)` on
mean request time, so positive is faster. A second server of one launch
differed from the first by 1.0–1.6%. The two hosts agreed within 1% on the
four-slot lanes and within 2% on the eight-slot lanes, apart from code at
eight clients with the SM110 defaults (3.0%).

The default launch on SM110 is now `FC1_DFLASH_TREE` with
`AX_GDN_CHAIN_REPLAY=1` and `AX_BTREE=min(8, --max-running-requests)`. One
request gets a 32-node tree, two to eight grouped greedy requests get one
32-node tree each in one target pass, and other batches get a replay chain
round. `AX_GDN_CHAIN_REPLAY=0` and `AX_BTREE=0` restore the 0.6.3 launch.

Since 0.6.5 the launch also takes `--attention-backend triton` when it
names no attention backend; see [Triton attention](#triton-attention). The
sections before that one were measured with FlashInfer attention, the 0.6.4
launch, which `--attention-backend flashinfer` keeps.

## Eight slots (Thor-02)

Output tok/s:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 2 | 58.2 / 48.2 / 30.1 | 85.4 / 86.6 / 49.6 | 138.4 / 156.1 / 88.0 | 191.5 / 238.5 / 146.3 |
| Stock SGLang DFlash2 | 2 | 58.9 / 50.6 / 31.5 | 87.1 / 86.7 / 53.9 | 131.6 / 145.6 / 87.7 | 185.8 / 200.9 / 124.1 |
| AX tree 32, 0.6.3 default | 1 | 89.4 / 75.8 / 41.8 | 98.5 / 89.9 / 51.5 | 141.2 / 145.8 / 86.6 | 203.7 / 215.5 / 128.8 |
| AX tree 32, replay chain rounds | 1 | 90.1 / 76.3 / 42.2 | 105.5 / 96.6 / 55.9 | 158.6 / 165.1 / 99.9 | 236.7 / 260.2 / 157.9 |
| AX tree 32, replay and `AX_BTREE=4` | 1 | 91.1 / 77.0 / 42.6 | 124.7 / 122.2 / 66.4 | 214.9 / 201.4 / 104.4 | 234.7 / 267.5 / 158.8 |
| AX tree 32, SM110 defaults (`AX_BTREE=8`) | 3 | 90.6 / 76.6 / 42.4 | 124.3 / 122.0 / 65.5 | 214.3 / 200.8 / 104.1 | 313.5 / 313.6 / 161.8 |

Mean request time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock vLLM DFlash2 | 2 | 2,201.8 / 2,658.2 / 4,255.1 | 2,786.8 / 2,884.4 / 5,113.6 | 3,063.7 / 3,155.5 / 5,536.8 | 3,744.7 / 3,900.1 / 6,591.2 |
| Stock SGLang DFlash2 | 2 | 2,173.2 / 2,529.2 / 4,064.1 | 2,709.3 / 2,828.5 / 4,735.1 | 3,205.8 / 3,382.4 / 5,500.8 | 4,061.2 / 4,375.7 / 7,196.3 |
| AX tree 32, 0.6.3 default | 1 | 1,431.8 / 1,689.2 / 3,061.4 | 2,505.3 / 2,785.2 / 4,961.6 | 3,162.3 / 3,401.5 / 5,564.4 | 3,988.0 / 4,345.5 / 7,198.0 |
| AX tree 32, replay chain rounds | 1 | 1,419.8 / 1,676.9 / 3,034.7 | 2,334.3 / 2,587.9 / 4,564.0 | 2,788.4 / 2,995.4 / 4,812.6 | 3,350.6 / 3,598.8 / 5,804.9 |
| AX tree 32, replay and `AX_BTREE=4` | 1 | 1,405.1 / 1,661.1 / 3,004.5 | 1,918.2 / 2,032.1 / 3,831.6 | 2,187.0 / 2,463.9 / 4,536.2 | 3,325.2 / 3,558.4 / 5,760.2 |
| AX tree 32, SM110 defaults (`AX_BTREE=8`) | 3 | 1,413.1 / 1,671.4 / 3,015.3 | 1,925.2 / 2,035.4 / 3,885.1 | 2,193.1 / 2,471.6 / 4,550.8 | 2,738.4 / 3,070.1 / 5,667.2 |

Against stock vLLM DFlash2 on the same host:

| Lane | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Stock SGLang DFlash2 | +1.3 / +5.1 / +4.7% | +2.9 / +2.0 / +8.0% | −4.4 / −6.7 / +0.7% | −7.8 / −10.9 / −8.4% |
| AX tree 32, 0.6.3 default | +53.8 / +57.4 / +39.0% | +11.2 / +3.6 / +3.1% | −3.1 / −7.2 / −0.5% | −6.1 / −10.3 / −8.4% |
| AX tree 32, SM110 defaults | +55.8 / +59.0 / +41.1% | +44.8 / +41.7 / +31.6% | +39.7 / +27.7 / +21.7% | +36.8 / +27.0 / +16.3% |

vLLM is `0.34.0rc1.dev1105+g2f170a0fe` in the same image, with
`{"method": "dflash", "num_speculative_tokens": 7}`, `--max-num-seqs 8`, the
same checkpoints, prompts and client, and two servers. Its second server
was 3.9–4.8% faster than the first at one client and within 1.3% elsewhere,
except code at eight clients (−4.8%). Mean first-token time at one client
was 246 / 247 / 243 ms on vLLM, 182 / 164 / 166 ms on stock SGLang and
204 / 198 / 177 ms on the tree server.

Against stock SGLang DFlash2:

| Lane | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| AX tree 32, 0.6.3 default | +51.8 / +49.7 / +32.8% | +8.1 / +1.6 / −4.6% | +1.4 / −0.6 / −1.1% | +1.8 / +0.7 / −0.0% |
| AX tree 32, SM110 defaults | +53.8 / +51.3 / +34.8% | +40.7 / +39.0 / +21.9% | +46.2 / +36.9 / +20.9% | +48.3 / +42.5 / +27.0% |

Against the 0.6.3 default:

| Lane | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Replay chain rounds | +0.8 / +0.7 / +0.9% | +7.3 / +7.6 / +8.7% | +13.4 / +13.6 / +15.6% | +19.0 / +20.7 / +24.0% |
| Replay and `AX_BTREE=4` | +1.9 / +1.7 / +1.9% | +30.6 / +37.1 / +29.5% | +44.6 / +38.1 / +22.7% | +19.9 / +22.1 / +25.0% |
| SM110 defaults (`AX_BTREE=8`) | +1.3 / +1.1 / +1.5% | +30.1 / +36.8 / +27.7% | +44.2 / +37.6 / +22.3% | +45.6 / +41.5 / +27.0% |

Batched trees against replay chain rounds: +21.3 / +27.1 / +17.5% at two
clients, +27.1 / +21.2 / +5.8% at four and +22.4 / +17.2 / +2.4% at eight.
With `AX_BTREE=4` eight clients are within noise of replay chain rounds
(+0.8 / +1.1 / +0.8%), so the default takes the cap of eight. One-client outputs were identical to the
0.6.3 default on 24 of 24 prompts for every lane.

Thor-01 repeated the eight-slot lanes with one server each: stock SGLang
DFlash2 59.1 / 50.7 / 31.6 at one client and 185.7 / 201.3 / 123.9 at
eight, the 0.6.3 default 90.8 / 77.0 / 42.5 and 206.0 / 217.8 / 130.2, the
SM110 defaults 90.4 / 76.7 / 42.3 and 304.1 / 311.6 / 162.0, and AX GDN
replay 8 60.9 / 52.3 / 32.7 and 208.5 / 252.9 / 151.1. These cells are
within 2% of Thor-02, apart from code at eight clients with the SM110
defaults (304.1 against 313.5 tok/s).

The lowest `MemAvailable` during a lane was 74.1 GB with the 0.6.3 default
and 82.8–84.1 GB with replay chain rounds, with or without batched trees
(75.7–75.8 GB under stock SGLang DFlash2).

## Four slots (Thor-01)

| Lane | n | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|---:|
| AX tree 32, 0.6.3 default, tok/s | 2 | 91.9 / 77.8 / 43.0 | 101.1 / 92.1 / 52.8 | 145.0 / 149.7 / 89.0 |
| AX tree 32, replay chain rounds, tok/s | 2 | 91.1 / 77.1 / 42.6 | 105.7 / 96.8 / 56.0 | 157.6 / 165.0 / 99.3 |
| Replay chain rounds against the 0.6.3 default | 2 | −0.9 / −0.9 / −0.9% | +4.8 / +5.3 / +6.1% | +9.7 / +10.5 / +11.9% |
| SM110 defaults (`AX_BTREE=4`) against the 0.6.3 default | 4 | −0.9 / −0.9 / −0.9% | +27.5 / +34.4 / +25.0% | +41.5 / +35.0 / +20.2% |
| SM110 defaults against replay chain rounds | 4 | −0.1 / +0.0 / +0.0% | +21.7 / +27.6 / +17.8% | +29.0 / +22.2 / +7.4% |

Two of the four default servers set the flags by hand and two took them
from the launch defaults; the two pairs agree within 1%. One-client outputs
were identical to the 0.6.3 default on 24 of 24 prompts. `AX_BTREE=2` at
four slots matched `AX_BTREE=4` at two clients and replay chain rounds at
four. The lowest `MemAvailable` was 75.1–80.2 GB with the 0.6.3 default and
85.5–86.1 GB with replay.

On Thor-02 with four slots, the 0.6.3 tree server against stock SGLang
DFlash2 was +54.3 / +52.1 / +35.2% at one client, +9.7 / +3.3 / −2.8% at two
and +3.3 / +1.4 / +1.1% at four.

## One request at a time, 512 tokens (Thor-02)

The workload of the earlier Thor tables: 12 prompts per family, a 512-token
limit, one request at a time, `benchmarks/baselines/bench_speed.py`, two
passes per server (the second is shown; the two differ by at most 1.1%).
Every row was measured on November 29 on Thor-02.

| Route | Code | Math | Chat | First token, ms |
|---|---:|---:|---:|---:|
| Stock SGLang DFlash2 chain 8 | 65.4 | 59.0 | 31.3 | 207 / 202 / 191 |
| Stock SGLang DFlash2 chain 16 | 93.7 | 73.5 | 30.8 | 214 / 208 / 199 |
| TensorRT Edge-LLM 0.12.0 DFlash2 chain 8 | 71.3 | 62.8 | 35.1 | 133 / 125 / 121 |
| TensorRT Edge-LLM 0.12.0 DDTree 32 (`draft_top_k` 4) | 70.6 | 68.7 | 43.7 | 132 / 123 / 120 |
| AX tree 32, FlashInfer attention (0.6.4 defaults), two servers | 108.8 | 93.8 | 44.3 | 206 / 201 / 190 |
| AX tree 32, Triton attention (0.6.5 defaults), three servers | 113.2 | 94.7 | 47.5 | 205 / 201 / 191 |
| AX tree 64 | 104.6 | 93.5 | 46.3 | 214 / 209 / 197 |

The two FlashInfer tree 32 servers measured 109.4 / 94.0 / 44.4 and 108.1 /
93.6 / 44.2. The three Triton servers measured 112.2 / 93.8 / 47.0 (the
flag given by hand, in the same session as the other rows) and 113.9 / 95.4
/ 47.8 and 113.4 / 95.0 / 47.6 (two servers that took it from the 0.6.5
default, about four hours later, with no FlashInfer server beside them).
The other rows are one server each.

Against Edge-LLM DDTree 32 the tree 32 is 1.54 / 1.37 / 1.01 times as fast
on code / math / chat with FlashInfer attention and 1.60 / 1.38 / 1.09
times with Triton attention. The 1.4% on chat with FlashInfer attention is
no larger than the difference between two servers of one launch; every
tree server measured above Edge-LLM's 43.7.
Edge-LLM returns the first token 70–80 ms earlier. On November 19 and 25 the same
workload gave 106.1 / 92.1 / 43.1 for tree 32, 93.0 / 73.5 / 30.6 for stock
chain 16, 71.4 / 68.8 / 44.2 for DDTree 32 and 73.0 / 65.7 / 34.5 for
Edge-LLM chain 8. The Edge-LLM engines for DDTree 32 were rebuilt for this
run (891 s to ready).

## Triton attention

Since 0.6.5 the Qwen3.8-27B NVFP4 tree server on SM110 starts with
`--attention-backend triton` when the launch names no attention backend
(`--attention-backend`, `--decode-attention-backend` or
`--prefill-attention-backend`). SGLang gives the DFlash2 drafter the
target's backend unless `--speculative-draft-attention-backend` names one,
so the drafter runs Triton attention too. `--attention-backend flashinfer`
keeps the 0.6.4 launch. The default stands aside with `FC1_TREE_N` other
than 32, `AX_CHAIN_ATTN`, `--enable-mis`, a parity profile and
`AX_AUTO_DEFAULTS=0`, none of which was measured with Triton attention. With
two or more slots it applies only when the launch has replay chain rounds
and batched trees, from the defaults or set by hand: `AX_GDN_CHAIN_REPLAY=0`,
`AX_BTREE=0` or a launch the replay rules refuse keeps FlashInfer
attention, because the 0.6.3 chain rounds
[measured mixed](#not-made-a-default-on-sm110). With one slot every round
is a tree round and the default applies.

Eight slots on Thor-02: two servers that took Triton attention from the
default against two FlashInfer servers, the four run in turn in one
evening. The vLLM and stock SGLang rows compare with the servers of the
[eight-slot section](#eight-slots-thor-02), run earlier that day.

| | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| FlashInfer attention, tok/s | 91.0 / 77.0 / 42.5 | 124.9 / 123.0 / 65.7 | 215.6 / 202.1 / 104.8 | 304.8 / 313.8 / 163.2 |
| Triton attention, tok/s | 94.3 / 75.7 / 45.9 | 120.6 / 126.5 / 70.4 | 186.1 / 208.3 / 112.3 | 323.4 / 311.5 / 167.6 |
| Triton attention, mean request time, ms | 1,357.8 / 1,691.7 / 2,789.6 | 1,971.2 / 1,983.2 / 3,618.3 | 2,248.2 / 2,389.2 / 4,238.9 | 2,751.0 / 2,990.8 / 5,413.6 |
| Against FlashInfer attention | +3.6 / −1.7 / +7.9% | −2.8 / +1.8 / +7.0% | −3.0 / +2.8 / +6.6% | +1.8 / +2.0 / +3.8% |
| The three families together, 95% interval | +4.1% [+0.4, +8.1] | +3.1% [−0.0, +6.1] | +3.1% [−0.5, +6.5] | +2.8% [−0.4, +6.1] |
| Against stock vLLM DFlash2 | +62.2 / +57.1 / +52.5% | +41.4 / +45.4 / +41.3% | +36.3 / +32.1 / +30.6% | +36.1 / +30.4 / +21.8% |
| Against stock SGLang DFlash2 | +60.0 / +49.5 / +45.7% | +37.4 / +42.6 / +30.9% | +42.6 / +41.6 / +29.8% | +47.6 / +46.3 / +32.9% |

Thor-01 had measured the flag earlier in the day, two Triton servers
against one FlashInfer server: +4.2 / −1.3 / +8.4% at one client, −1.8 /
+2.7 / +8.0% at two, −2.6 / +3.0 / +7.1% at four and +1.9 / +0.5 / +3.9% at
eight. With four slots on Thor-02 (one server each) the default was +3.6 /
−1.8 / +7.8% at one client, −2.3 / +2.1 / +7.3% at two and −2.7 / +3.3 /
+7.1% at four. Both hosts serve the same prompts and decode the same
outputs, so their agreement says nothing about other prompts.

One-client outputs equal the FlashInfer server's on 7 of 24 prompts, and
two servers of one launch agree on 24 of 24. The two launches decode
different token sequences, and the rounds per request differ with them.
Where the rounds are equal the request is shorter: one client decoded the
eight code prompts in 92 rounds on both and was 3.6% faster, and a round
took 101.5 ms against 104.6 ms. The 24 code prompts took 8.3% more rounds
at two clients and 12.3% more at four; chat took 4.3–4.6% fewer rounds at
one to four clients.

The interval is a paired bootstrap over prompts (10,000 resamples of the
per-prompt request times, servers of a launch averaged). Per family, with 8
or 24 prompts, only chat at one, two and four clients excludes zero (+7.9%
[+2.0, +14.4], +7.0% [+2.4, +11.6], +6.6% [+2.5, +10.8]); code at two and
four clients is −2.8% [−8.7, +3.4] and −3.0% [−12.7, +5.7]. The shorter
round is measured. The split by workload belongs to these prompts: the
[120-prompt run](#120-prompts-per-family) does not repeat the code deficit.

Mean first-token time at one client was 191 / 185 / 175 ms against 204 /
198 / 177 ms. The lowest `MemAvailable` during a lane was 84.5–84.8 GB
against 82.8–83.4 GB.

An earlier version of this report said that Triton attention for the
drafter as well changed nothing. The two lanes it compared were the same
launch: with `--attention-backend triton` the drafter already ran Triton
attention. A FlashInfer drafter under a Triton target was not measured.

### 120 prompts per family

One server of each launch on each Thor with eight slots, Triton attention
first on Thor-02 and FlashInfer attention first on Thor-01.
`AX_SWEEP_PROMPTS=120` measured the first 120 prompts of each family at
every client count (HumanEval, GSM8K, and the 16 chat prompts filled up
from UltraChat; the first 24 of each family are the prompts of the tables
above), 128 output tokens per request. Mean request time of Triton
attention against FlashInfer attention, the two hosts averaged per prompt,
with the same paired bootstrap:

| | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Code | −0.9% [−3.6, +2.0] | +6.4% [+2.2, +10.8] | −0.5% [−4.9, +4.1] | +0.6% [−3.2, +4.6] |
| Math | +2.7% [+0.7, +4.8] | +3.5% [+1.5, +5.5] | +2.0% [−0.1, +4.0] | +0.9% [−1.1, +3.0] |
| Chat | +5.3% [+3.2, +7.4] | +4.9% [+2.7, +7.2] | +2.4% [+0.4, +4.6] | +1.8% [−0.4, +4.1] |
| The three families together | +3.2% [+1.8, +4.6] | +4.9% [+3.3, +6.4] | +1.6% [+0.0, +3.2] | +1.3% [−0.3, +2.9] |
| Thor-02 alone, together | +3.4% | +5.1% | +1.7% | +1.4% |
| Thor-01 alone, together | +3.0% | +4.6% | +1.6% | +1.1% |

The interval covers the choice of prompts, not the difference between two
starts of one launch, which was about 1% in the table above. Over the three
families Triton attention is ahead at one and two clients; at four and
eight the gain is 1.3–1.6% and the interval reaches zero. No family is
behind with an interval that excludes zero. Code is level except at two
clients: on the first 24 prompts it was −1.4% at two clients and −5.0% at
four, on the other 96 it was +8.8% and +0.8%. One-client outputs equal the
FlashInfer server's on 84 code, 14 math and 1 chat prompt of 120. Code took
4.4% more rounds at one client and 3.9% more at four, and chat 2.1% fewer
at one. A round took 100.2 ms against 103.3 ms at one client; at eight
clients the rounds were level (code 207.4 against 207.0 ms, math 198.4
against 195.8, chat 182.9 against 184.2).

### Teacher-forced check

The two launches write different text, so each one's tokens were scored by
plain SGLang on Thor-01: 40 prompts per family, 128 tokens, each sent alone
and with eight clients (15,360 tokens per cell). A server without the
plugin and without speculative decoding reads prompt + output in one
prefill, as `benchmarks/sglang/sglang_teacher_check.py` does, and a token
counts when the reference prefers another token by more than 0.5 nats.
NVFP4 has a floor here: a fresh prefill disagrees with plain decoding
itself, so stock SGLang outputs are the control, and both attention
backends served as the reference.

| Outputs | FlashInfer reference | Triton reference |
|---|---:|---:|
| AX tree 32, FlashInfer attention | 1.01 / 1.15% | 1.22 / 1.24% |
| Stock SGLang DFlash2 chain 8, FlashInfer attention | 1.13 / 1.05% | 1.36 / 1.39% |
| Plain decoding, FlashInfer attention | 1.02% | 1.21% |
| AX tree 32, Triton attention | 1.29 / 1.43% | 1.07 / 1.13% |
| Stock SGLang DFlash2 chain 8, Triton attention | 1.37 / 1.46% | 1.19 / 1.22% |
| Plain decoding, Triton attention | 1.39% | 1.25% |

Cells are one client / eight clients; plain decoding ran with eight clients
only. Outputs score 1.0–1.25% under a reference of their own backend and
1.2–1.5% under the other, plain decoding included. Under both references
the Triton tree is at or below stock SGLang with Triton attention. The
FlashInfer tree is 0.10 points above the stock FlashInfer chain in one cell
(eight clients, FlashInfer reference) and below it in the other three. All
mismatches, near-ties included, were 2.6–3.4% in every cell. Of the 34 and
31 tokens with a regret over 7 nats, 23 and 28 involve the chat template's
turn tokens and the rest fall late in code outputs: the requests set
`ignore_eos`, so an output runs past the model's own end. Stock lanes have
them too.

The check has no higher-precision reference for NVFP4. It shows that the
Triton tree follows the target as closely as stock SGLang with Triton
attention does, not which backend is closer to the unquantized model.

## One tree round at one client

A torch-profiler trace of two code requests on Thor-01 (21 tree rounds,
FlashInfer attention):

| Part of a round | GPU time |
|---|---:|
| Target FP4 GEMMs, 128 per forward | about 42 ms |
| Target FP8 GEMMs, 128 per forward | about 34 ms |
| Vocabulary projection (FP4), one for the drafter and one for the verify | 2.8 ms each |
| cuBLAS BF16 GEMMs (the drafter) | about 15 ms |
| Tree kernels, state snapshot, the rest | about 6 ms |

The GPU was busy 93.7% of the trace with FlashInfer attention and 99.6%
with Triton attention; kernel time per step was 53.6 ms against 54.1 ms.
The idle time under FlashInfer falls while the host plans the next
attention call (`init_forward_metadata_out_graph`, `flashinfer plan`). The
profiler slows host code, so the trace can overstate those gaps. Without
the profiler a round was 3.1 ms shorter with Triton attention.

A compact drafter vocabulary can save part of one 2.8 ms projection per
round. The [earlier draft vocabulary run](../../docs/performance.md#dflash2-draft-vocabulary)
measured 0.8–0.9% of a round on Thor-01 and no throughput gain.

## Ring verify kernels

`AX_GDN_VERIFY_TILES`, `AX_GDN_VERIFY_VIEWS` and `AX_GDN_VERIFY_CONV` replace
kernels of the ReplaySSM ring verify, which chain rounds use. They were
gated to SM100 and SM120. On Thor-01, AX GDN replay 8 with four slots, two
servers with the three kernels against two without:

| | 1 client | 2 clients | 4 clients |
|---|---:|---:|---:|
| Replay 8, tok/s | 61.5 / 52.9 / 33.0 | 92.4 / 92.2 / 57.8 | 145.6 / 162.6 / 98.8 |
| With the ring verify kernels | +1.1 / +1.1 / +1.4% | +1.5 / +1.7 / +1.7% | +1.9 / +2.2 / +2.4% |

One-client outputs were identical on 24 of 24 prompts. The gate now accepts
SM110, and a replay launch there takes the three kernels by default. The
servers in the tables above ran without them: a launch with
`AX_BTREE=min(8, slots)` reaches a chain round only for a batch that is not
all greedy.

## Tree size by batch (`AX_BTREE_NODES_BY_BATCH`, experimental)

0.6.6 adds `AX_BTREE_NODES_BY_BATCH`, a table of `requests:nodes` entries
that chooses the node count of the batched trees from the number of
requests in the round. It is off by default: the launch defaults keep one
32-node tree per request at every batch size. With `2:32,3:16`, one or two
requests keep 32 nodes and three to eight requests take 16 each.

Eight slots on Thor-02 with the 0.6.5 defaults (Triton attention), three
servers with `AX_BTREE_NODES_BY_BATCH=2:32,3:16` against three default
servers, started in turn. Mean request time with a 95% bootstrap interval
over prompts:

| Clients | Code | Math | Chat | The three workloads together |
|---:|---:|---:|---:|---:|
| 1 | −0.8% [−1.3, −0.2] | −0.7% [−1.3, −0.3] | −0.8% [−1.1, −0.5] | −0.8% [−1.0, −0.6] |
| 2 | −0.1% [−0.4, +0.2] | −0.2% [−0.4, +0.1] | +0.1% [−0.1, +0.3] | −0.0% [−0.2, +0.1] |
| 4 | +9.9% [+1.4, +22.5] | +0.9% [−2.9, +5.5] | −4.2% [−7.5, −0.9] | +0.5% [−2.6, +4.2] |
| 8 | +10.8% [+7.1, +15.0] | +3.6% [+0.2, +7.3] | +5.1% [+0.6, +9.9] | +6.0% [+3.4, +8.8] |

A 16-node round is shorter and accepts fewer tokens. At four clients a
round took 128.7 / 129.5 / 123.4 ms against 134.9 / 144.0 / 136.1 ms, and
the 24 prompts needed 5.6% fewer rounds on code, 10.8% more on math and
15.7% more on chat. At eight clients a round took 150.4 / 157.3 / 147.7 ms
against 180.9 / 187.4 / 173.9 ms, with 6.5% / 16.1% / 12.1% more rounds.

One and two clients run the same 32-node rounds as the default launch: the
round counts and the outputs were identical (24 of 24 and 72 of 72). The
three server pairs measured +0.2%, −1.4% and −1.3% at one client, and
servers of one launch differ by 1.0–1.6% on these hosts, so the one-client
row is not separable from the spread between servers.

**Greedy outputs change at four and eight clients**: 17 of 72 and 20 of 72
outputs equal those of the 32-node launch. The node count follows the
number of requests in a round, so the outputs depend on which requests
share a round: servers of the table launch agreed with each other on 72 of
72 outputs at four clients and on 62 and 71 of 72 at eight.

The three pairs ran `c2079d8` and two revisions of its fixes (`62f9a5b`).
The default launch gave the outputs of 0.6.5 with each: 24 of 24 at one
client, 72 of 72 at two and four, and 72, 72 and 71 of 72 at eight, where
the sweeps of one 0.6.5 server already differ on up to 5 of 72.

The table is static: it is read at launch and does not look at acceptance
or round time. The code and chat rows at four clients point the other way
from each other, which a table keyed on batch size alone cannot follow.

Other tables, four slots and other GPU families were not measured, and the
[teacher-forced check](#teacher-forced-check) was not run with the table,
so nothing here says how closely the 16-node batched trees follow the
target.

## `main` against the release batched-tree code

`main` at `f761bea` reads the sampler's lattice buffers in place in the
batched tree builder (`010cf8e`) and takes the ring verify kernels by
default. Eight slots on Thor-01, two servers of `main` against one server
of the 0.6.3 code with the SM110 defaults: +1.0 / +1.0 / +1.1% at one
client, +1.2 / +1.4 / +1.2% at two, +1.0 / +0.8 / +0.8% at four and +0.4 /
−0.2 / +1.0% at eight. One client does not run the changed code and moved
as much, and the two `main` servers differed from each other by 0.7–1.6%,
so the change is not measurable here. One-client outputs were identical on
24 of 24 prompts.

## Validation

The checks ran on servers that took every setting from the launch
defaults.

- Mixed and stress (`AX_BTREE` rounds, sampled requests, aborts): 600
  requests, 0 errors, 66 aborts, references identical before and after, at
  eight slots on Thor-02; the same check passed at four slots on Thor-01.
- The same mixed and stress check passed on `main` at `f761bea` with eight
  slots on Thor-01 (600 requests, 0 errors, 65 aborts, references
  identical).
- Radix cache on, eight slots (`benchmarks/sglang/radix_multiturn.py`):
  48 of 48 expected state checkpoints served at one, two and eight clients.
  The first token of a warm request matched the cold request on 47 of 48, with a
  largest probability gap of 0.30; NVFP4 greedy outputs are not repeatable
  with the cache on, on stock SGLang as well. With four slots on Thor-01,
  48 of 48 were served at one, two and four clients (first token equal on
  47 of 48, largest probability gap 0.34).
- On a server that took Triton attention from the 0.6.5 default, eight
  slots on Thor-02: the mixed and stress check passed (600 requests, 0
  errors, 66 aborts sent and 65 seen, references identical), and with the
  radix cache on 48 of 48 checkpoints were served at one, two and eight
  clients (first token equal on 46 of 48, largest probability gap 0.24).
- The 0.6.5 code as released, one server with eight slots on Thor-02: the
  launch resolved to Triton attention for the target and the drafter,
  one-client outputs were identical to the two default servers of the
  [Triton attention](#triton-attention) table on 24 of 24 prompts, and mean
  request time was within 0.2–1.2% of theirs. A four-slot launch with
  `AX_BTREE=0` kept FlashInfer attention. Called on the host without a
  server, the default chose Triton attention for the eight-slot, four-slot
  and one-slot launches and stood aside for `AX_BTREE=0`,
  `AX_GDN_CHAIN_REPLAY=0`, a launch without `AX_SSM_POSITIONS`,
  `FC1_TREE_N=64` and `AX_AUTO_DEFAULTS=0`.
- With `AX_BTREE_NODES_BY_BATCH=2:32,3:16` and no `AX_BTREE` in the
  environment, eight slots on Thor-02: the launch took `AX_BTREE=8` from the
  defaults, the mixed and stress check passed (600 requests, 0 errors, 65
  aborts, references identical), and with the radix cache on 48 of 48
  checkpoints were served at one, two and eight clients (first token equal
  on 44 of 48, largest probability gap 0.24). The checks ran on the first
  revision of the fixes. The changes after it do not alter a round of this
  launch: a decode graph list without batch size 1 is refused at capture.
- With `--attention-backend triton` and eight slots on Thor-01: the mixed
  and stress check passed (600 requests, 0 errors, 64 aborts, references
  identical), and with the radix cache on 48 of 48 checkpoints were served
  at one, two and eight clients (first token equal on 46 of 48, largest
  probability gap 0.20).

## Not made a default on SM110

| Candidate | Result |
|---|---|
| cute-dsl FP4 GEMMs | FlashInfer refuses `mm_fp4` with `cute-dsl` on capability 110 |
| 16-node tree at one client | +1.8 / −8.4 / −0.7% against 32 nodes |
| 16-node batched trees for three to eight requests (`AX_BTREE_NODES_BY_BATCH=2:32,3:16`) | +6.0% [+3.4, +8.8] at eight clients, but chat −4.2% [−7.5, −0.9] at four, and the outputs change at four and eight clients; see [Tree size by batch](#tree-size-by-batch-ax_btree_nodes_by_batch-experimental) |
| 64-node tree at one client | +1.0 / +1.6 / +3.3%, first token 6 ms later; with 512-token outputs 104.6 / 93.5 / 46.3 tok/s against 108.8 / 93.8 / 44.3 |
| `--attention-backend triton` with the 0.6.3 launch (chain rounds, no replay), four slots, one server | +5.2 / −0.5 / +9.2% at one client, −4.3 / −1.0 / +2.3% at two, −0.5 / −0.7 / −6.0% at four. The 0.6.5 default applies only to the launch with replay and batched trees; see [Triton attention](#triton-attention) |
| 16-node batched trees | +32.0 / +32.6 / +22.3% at four clients against the 0.6.3 default, −10.3% on math at one client; no better than 32-node trees |

At one client a 32-node tree round took 104 ms and accepted 11.04 / 9.07 /
4.68 tokens. A stock DFlash2 chain round took 103.5 ms and accepted 6.60 /
5.55 / 3.36 tokens.
