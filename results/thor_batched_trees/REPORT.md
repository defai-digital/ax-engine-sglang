# Jetson Thor: replay chain rounds and batched trees for the tree server

Run on November 29, 2026 on two Jetson Thor hosts (Thor-01 and Thor-02), one
server per host at a time. The runs retest ax-engine-sglang 0.6.3 on SM110
and measure the launch defaults that 0.6.4 adds for it (replay
chain rounds, batched trees, and the ring verify kernels), the Triton
attention default that 0.6.5 adds, the experimental tree size by batch
that 0.6.6 adds, the measured tree size that 0.6.7 adds and the table that
0.7.0 takes as a launch default (run on November 29 and 30).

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

The [teacher-forced check](#teacher-forced-check) was repeated for the
table on Thor-02 at `e5d326f`: 40 prompts per family, 128 tokens, with four
and with eight clients (15,360 tokens per cell), scored by a plain SGLang
server under each attention backend. The share of tokens the reference
ranks more than 0.5 nats below its own choice:

| Outputs | Triton reference | FlashInfer reference |
|---|---:|---:|
| Table `2:32,3:16`: 16 nodes per request | 1.20 / 1.04% | 1.31 / 1.22% |
| Default launch: 32 nodes per request | 1.14 / 1.13% | 1.12 / 1.43% |
| Stock SGLang DFlash2 chain 8, Triton attention | 1.14 / 1.22% | 1.37 / 1.46% |
| Plain decoding, Triton attention | 1.24% | 1.37% |

Cells are four clients / eight clients; plain decoding ran with eight
clients only. The 16-node rounds score inside the range of the default
launch, the stock chain and plain decoding in all four cells: above the
default launch at four clients (by 0.06 and 0.19 points) and below it at
eight. All mismatches, near-ties included, were 2.7–3.4% in every cell,
and the table launch had 22–25 tokens with a regret over 2 nats against
28–33 for the default launch and 27–32 for the stock chain. By workload the
cells hold 5,120 tokens and move more: chat 1.86–2.42% for the table,
1.89–2.77% for the default launch and 2.01–2.73% for the stock chain.

### 16 nodes at every batch size

`AX_BTREE_NODES_BY_BATCH=2:16` gives every batched round 16 nodes per
request. One server on each Thor against that host's default servers,
eight slots, a development build with the 0.6.6 table code; 24 prompts per
workload at four and eight clients and 8 at two:

| Clients | Host | Code | Math | Chat | The three workloads together |
|---:|---|---:|---:|---:|---:|
| 2 | Thor-01 | +7.2% [+3.0, +12.6] | −5.0% [−10.4, +0.3] | −6.3% [−12.6, +0.8] | −2.9% [−7.2, +1.5] |
| 2 | Thor-02 | +8.6% [+4.2, +13.9] | −1.5% [−6.0, +2.5] | −5.3% [−11.8, +1.9] | −1.1% [−5.3, +3.3] |
| 4 | Thor-01 | +11.7% [+3.4, +23.2] | +3.4% [−1.3, +8.4] | −4.4% [−7.6, −1.1] | +1.4% [−1.9, +5.2] |
| 4 | Thor-02 | +12.3% [+3.9, +23.9] | +3.5% [−1.3, +8.5] | −3.9% [−7.1, −0.7] | +1.8% [−1.5, +5.7] |
| 8 | Thor-01 | +7.7% [+2.9, +13.4] | +3.7% [+0.3, +7.6] | +5.1% [+0.6, +9.8] | +5.3% [+2.6, +8.2] |
| 8 | Thor-02 | +12.7% [+6.5, +20.2] | +3.7% [+0.3, +7.5] | +5.3% [+0.7, +10.0] | +6.6% [+3.7, +9.8] |

A 16-node round is 6–7% shorter than a 32-node round at two clients
(116.6 / 116.5 / 113.8 ms against 108.5 / 109.3 / 107.2 ms on Thor-01), 5–10%
at four and 14–16% at eight, and math and chat need 8–16% more rounds at
every client count. Only eight clients gain on all three workloads.

The code rows at two and four clients are not a tree-size effect alone.
The 16-node tree is the best 15 nodes of the 32-node tree
(`test_the_small_tree_is_the_best_nodes_of_the_large_tree`), so on the same
text it cannot commit more tokens in a round. At four clients the 16-node
launch still needed 7.1% fewer rounds on code (339 against 315): 14 of 24
outputs equal those of the default launch, and the other ten are different
code that took fewer rounds to write. The intervals on those rows are the
widest in the table.

### A table that keeps 32 nodes up to four requests

`AX_BTREE_NODES_BY_BATCH=2:32,5:16` changes only rounds of five to eight
requests. Two servers against two default servers on Thor-02, started in
turn, eight slots, the same development build:

| Clients | Code | Math | Chat | The three workloads together |
|---:|---:|---:|---:|---:|
| 1 | −1.0% [−1.6, −0.4] | −1.0% [−1.5, −0.5] | −1.1% [−1.4, −0.8] | −1.1% [−1.3, −0.8] |
| 2 | −0.3% [−0.6, −0.0] | −0.4% [−0.6, −0.1] | −0.2% [−0.4, +0.0] | −0.3% [−0.4, −0.1] |
| 4 | −0.1% [−0.3, +0.0] | +0.2% [−0.0, +0.5] | +0.1% [−0.0, +0.2] | +0.1% [−0.0, +0.2] |
| 6 | +12.6% [+9.1, +16.5] | +4.1% [−0.4, +8.8] | +2.7% [−0.1, +5.7] | +5.4% [+3.1, +7.8] |
| 8 | +13.7% [+9.5, +18.2] | +3.8% [+0.5, +7.6] | +6.0% [+1.9, +10.1] | +7.2% [+4.7, +9.9] |

At one, two and four clients the rounds and the outputs are those of the
default launch (8 of 8, 24 of 24 and 24 of 24 on every workload). At six
clients a round took 142.2 / 145.4 / 136.3 ms against 159.3 / 167.5 /
156.7 ms, with −0.9% / +10.7% / +12.4% rounds; at eight 151.5 / 158.1 /
150.5 ms against 176.9 / 187.6 / 174.2 ms, with +0.3% / +15.5% / +9.5%.
Outputs equal those of the default launch on 16, 5 and 0 of 24 at six
clients and 17, 3 and 0 of 24 at eight.

With 72 prompts per workload on Thor-01 (one server each, the build with
the read below removed): +0.1% [+0.1, +0.2] at two clients, +0.3%
[+0.3, +0.3] at four, both with 72 of 72 outputs equal on every workload,
and +8.7% [+6.5, +11.1] at eight (+10.8% / +5.7% / +9.5%).

### A tensor read in every round of the table launches

The 0.6.6 table code read one GPU tensor on the host in every tree round
(`ax_btree_graph.select_metadata_buffers`), which makes the host wait for
the GPU work queued so far. It now reads the tensor once per buffer. With
the read, five table servers measured −1.6% to +0.2% against their default
servers at one client, on identical rounds; without it two measured +1.2%
and +1.7% at one client and +0.6% and +1.8% at two. Servers of one launch
differ by 1.0–1.6% here, so the table is level with the default launch at
one and two clients; the earlier rows were not re-measured.

### Tree size from measurements (`AX_BTREE_NODES_BY_BATCH=adaptive`)

0.6.7 adds a setting that derives the table while the server runs. It is
experimental and off by default. For each batch-size group (two requests,
three to four, five to eight) it runs the batched trees at 32
nodes on the main graph runner or at 16 on a private one (0.39–0.44 GB at
eight slots), whichever commits more tokens per second:

- The 16-node tree is the best 15 nodes of the 32-node tree, so a 32-node
  round also gives the tokens a 16-node round would have committed: the
  accepted path up to its first node outside the best 15. The share kept
  needs no 16-node round. The sums reach the host through a non-blocking
  copy: a first version read them on the host in every round, which made
  the host wait for the GPU, lengthened the 32-node rounds by 3.6–4.2% and
  made 16 nodes look better than it is.
- The round time of the other node count comes from probes of four rounds
  in a row, as a ratio to the current node count's last rounds at the same
  batch size.
- The gain of 16 nodes is the share kept divided by the round-time ratio.
  A group moves to 16 nodes when the gain less two standard errors exceeds
  1.03, and back when the gain is below 1/1.03.

What a per-round trace of the adaptive servers showed, eight slots, both
hosts:

| Requests in the round | 32 nodes | 16 nodes | Ratio |
|---:|---:|---:|---:|
| 2 | 113.4–115.8 ms | 105.5–107.5 ms | 1.07–1.08 |
| 4 | 130.8–133.6 ms | 117.3–119.7 ms | 1.11–1.12 |
| 8 | 168.2–170.0 ms | 140.2–142.7 ms | 1.19–1.20 |

- Rounds at one node count and batch size differ by 0.5–1.0% (standard
  deviation over the median).
- The time the host measures for a round is the GPU work of the round
  before it: the first interval after a change of node count is the other
  node count's round time, so a round is timed only when the round before
  it ran the same node count and batch size.
- In about one round in 200 the host waits for the GPU once more. That
  interval is about 1.8 round times and the next about 0.2 (303 ms and
  33 ms where a round takes 167 ms). A filter that drops only the long one
  or only the short one biases the ratio by several percent, more than the
  margin. A round time now counts only when it agrees within 10% with the
  round before it.
- The share kept was 0.88–0.95 by workload and scatters far more than the
  round time, so it carries most of the standard error of the gain
  (0.9–2.4% at the end of a run).

At the end of a run the servers had measured a gain of 16 nodes of
0.97–0.99 for two requests, 1.02–1.05 for three to four and 1.06–1.09 for
five to eight.

Mean request time against the two default servers of the same host, 72
prompts per workload, eight slots, the three workloads together. The two
default servers differ by +0.1% / −0.1% / −0.3% on Thor-02 and by −0.9% /
−0.7% / −0.6% on Thor-01 at two, four and eight clients. One figure per
server; the pooled rows have a 95% interval over prompts.

| Host | Launch | 2 clients | 4 clients | 8 clients |
|---|---|---:|---:|---:|
| Thor-02 | table `2:32,5:16`, two servers | +0.1%, +0.3% | +0.5%, +0.6% | +7.3%, +8.3% |
| Thor-02 | adaptive, three servers before the last changes | −2.2%, −0.1%, +0.4% | +0.8%, +3.4%, +2.5% | +5.4%, +7.2%, +7.1% |
| Thor-02 | adaptive as merged, two servers | −0.9%, +0.3% | +1.7%, +2.0% | +5.7%, +7.3% |
| Thor-02 | the five adaptive servers | −0.5% [−0.9, −0.2] | +2.1% [+0.2, +4.1] | +6.5% [+4.7, +8.4] |
| Thor-01 | table `2:32,5:16`, one server | −0.4% | −0.5% | +7.5% |
| Thor-01 | adaptive, two servers before the last changes | −1.0%, −2.5% | +1.8%, +1.7% | +6.7%, +6.6% |
| Thor-01 | adaptive as merged, one server | −1.6% | +1.9% | +6.0% |
| Thor-01 | the three adaptive servers | −1.7% [−2.4, −1.1] | +1.8% [−0.0, +3.7] | +6.4% [+4.6, +8.2] |

The last changes are how a finished probe and the spread of the share kept
are counted, and counting tokens in part of a settled group's rounds. They
came from code review and do not change the rule above.

- All eight servers made the same decisions. The two-request group stayed
  on 32 nodes (gain 0.97–0.99 at the end of a run), and the other two
  groups moved to 16 nodes once. In the five servers that wrote a per-round
  trace, the group of five to eight moved after 86–94 of its rounds and the
  group of three to four after 228–244 of its rounds.
- Eight clients: +6.5% and +6.4%, about one point behind the table. The
  group runs 32 nodes until it has measured both sizes, and four rounds in
  every 32 to 34 after that.
- Four clients: +2.1% and +1.8%, where the table keeps 32 nodes. The gain
  the servers measured for this group after the move was 1.02–1.05.
- Two clients: −2.5% to +0.4% by server, −0.5% and −1.7% by host. The
  group keeps 32 nodes, so the setting only measures here, and measuring
  costs. On prompts whose output equalled the default launch's (168–201 of
  216) the servers measured −1.8% to +0.4%, on the others −5.4% to +1.1%.
  Probes ran 16 nodes in 3.5–5.2% of the group's rounds in the second half
  of a run. Counting the tokens of a round takes 0.4 ms of host time,
  measured apart from a server. The 32-node rounds of two requests took
  113.7, 114.2 and 115.8 ms in three servers of one build on Thor-02:
  servers of one build differ by more than probes and counting cost, and
  what sets that was not found.
- Outputs follow the node count of each round, probes included: at two
  clients 15–48 of 216 outputs differed from the first default server's,
  at four and eight 150–160 of 216.

Two servers on Thor-01 ran a build that counted tokens in one round of
eight before a group had settled. Their group of three to four stayed on
32 nodes (gain 1.05 with a standard error of 1.5%), and they measured
−0.9% and −0.6% at two clients, +0.7% and +1.1% at four and +6.2% and
+7.1% at eight. The merged code counts every round until a group has
settled on 32 nodes.

Earlier rules did not decide the same way twice. Of six servers, one never
moved the group of five to eight (+0.2% at eight clients), two moved it
after more than 500 of its rounds (+3.1% and +1.5%), and two moved the
two-request group to 16 nodes (−0.9% and −1.3% at two clients). Those
rules dropped long round times but kept the short ones that follow them,
counted each round of a probe as a sample, or switched when the estimate
crossed the margin. A simulation with the round-time scatter and the rate
of long rounds measured here gives the present rule no switch in 200 runs
at a true gain of 0.96 and 0.99, a switch in all 200 at 1.03 and above
(the median run after 84–465 rounds), and a switch in 12% of runs at 1.016.

A server as merged that saw one and two clients only, against a default
server started after it on Thor-02 (24 prompts per workload): +0.2%
[+0.1, +0.2] at one client, with the rounds and outputs of the default
launch on 24 of 24, and +0.7% [+0.1, +1.6] at two clients with 69 of 72
outputs equal. Its two-request group stayed on 32 nodes (gain 0.98 after
17 probes).

A workload that changes while the server runs was not measured (simulation
only). Four slots and other GPU families were not measured.

### The table `2:32,5:16` as the launch default

0.7.0 starts the Qwen3.8-27B NVFP4 tree server on SM110 with
`AX_BTREE_NODES_BY_BATCH=2:32,5:16`: batches of five to eight requests take
16-node trees, and one to four requests keep 32. The default applies where
the launch takes Triton attention from the defaults (32-node trees, replay
chain rounds, batched trees), has five or more slots and an `AX_BTREE` of
five or more, and runs four requests on a decode graph of their own size.
SGLang captures every decode graph size up to eight; a launch that lists
other sizes without size 4 (`--cuda-graph-bs-decode`), or caps the largest
below five, keeps 32 nodes, because the table is read at the size of the
graph a round replays. `AX_BTREE_NODES_BY_BATCH=0` keeps 32 nodes at every
batch size.

Why this table and not another setting measured above:

- A 32-node round takes 1.07–1.08 times a 16-node round at two requests,
  1.11–1.12 at four and 1.19–1.20 at eight, and a 16-node round keeps
  0.88–0.95 of the tokens. The shorter round outweighs the lost tokens
  from five requests up.
- `2:32,3:16` lost 4.2% on chat at four clients, and 16 nodes at every
  batch size lost on math and chat at two.
- The measured tree size (`adaptive`) reached +6.5% and +6.4% at eight
  clients, about one point less, and cost 0.5–1.7% at two clients.

The default launch against the same launch with
`AX_BTREE_NODES_BY_BATCH=0`, eight slots, 72 prompts per workload, servers
started in turn: two against two on Thor-02 and three against three on
Thor-01. Mean request time, code / math / chat and the three workloads
together with a 95% interval over prompts:

| Clients | Thor-02 by workload | Thor-02 together | Thor-01 by workload | Thor-01 together |
|---:|---:|---:|---:|---:|
| 1 | +0.6 / +0.6 / +0.7% | +0.7% [+0.6, +0.7] | −0.2 / −0.2 / −0.3% | −0.2% [−0.3, −0.2] |
| 2 | +0.0 / +0.2 / +0.0% | +0.1% [+0.1, +0.1] | −0.4 / −0.3 / −0.3% | −0.3% [−0.4, −0.3] |
| 4 | −0.1 / −0.0 / −0.2% | −0.1% [−0.1, −0.1] | −0.3 / −0.2 / −0.4% | −0.3% [−0.3, −0.3] |
| 6 | +4.4 / +3.6 / +6.2% | +5.0% [+2.8, +7.3] | +5.1 / +3.0 / +5.6% | +4.8% [+2.5, +7.1] |
| 8 | +10.5 / +4.8 / +9.3% | +8.3% [+6.0, +10.7] | +10.2 / +4.4 / +9.0% | +8.0% [+5.7, +10.3] |

- One, two and four clients ran the same number of rounds and wrote the
  same outputs as the launch with the table off, on 72 of 72 prompts of
  every workload on both hosts. Their differences are inside the spread
  between servers of one launch: two servers with the table off differed
  by up to 0.9%, two default servers by up to 1.6% (one client, Thor-02).
- Six clients: +5.0% and +4.8%, with 7.7–8.9% / 9.1% / 9.4% more rounds
  (code / math / chat). Eight clients: +8.3% and +8.0%, with 7.8% / 13.9%
  / 9.2% more rounds.
- Outputs from five requests up differ from the 32-node launch: 50–51, 14
  and 0 of 72 equal at six clients and 52, 9 and 0 of 72 at eight. No tree
  launch claims exact outputs. The teacher-forced check of 16-node batched
  trees is under [Tree size by batch](#tree-size-by-batch-ax_btree_nodes_by_batch-experimental).
- The tree size of a round follows the number of requests in it, and that
  number depends on when requests arrive and finish. Servers of the default
  launch wrote the same outputs on 72 of 72 prompts of every workload at
  one, two and four clients. At six and eight clients the three servers on
  Thor-01 agreed on every output, the two on Thor-02 differed on 12 of 72
  code outputs at six clients, and the 0.7.0 server below differed from
  them on 40 of 72 math outputs at eight. With the table off, two servers
  differed on at most 2 of 72 outputs of a workload at six and eight
  clients.
- The single servers measured +7.8% to +8.5% at eight clients and +4.6% to
  +5.2% at six.

The third pair on Thor-01 ran the code as merged, which adds the rules on
slots and decode graph sizes; they do not change this launch. Its default
server against its server with the table off: −0.3% / −0.0% / −0.0% at
one, two and four clients, +4.6% [+2.3, +6.9] at six and +7.8%
[+5.5, +10.1] at eight.

Six slots on Thor-02 (`AX_BTREE=6` from the defaults, decode graphs of
sizes one to six), one default server against one with the table off:
+0.1% at two clients and −0.0% at four, with the same rounds and outputs
on 72 of 72, and +5.3% [+3.0, +7.6] at six (+5.5 / +3.5 / +6.2%).

Five and seven slots, other targets and other GPU families were not
measured. The default is not taken with fewer than five slots, where no
batch reaches five.

### The table with FlashInfer attention

Run on December 24, 2026 on both hosts with SGLang 1.0.1 and the code after
1.1.0, which keeps SGLang's FlashInfer attention on SM110 because
[Triton is slower with long contexts](../../ax-engine-sglang/README.md#attention-backend-on-jetson-thor).
The rows above measured the table with Triton attention only. 1.1.1 takes
`2:32,5:16` as the default with either backend.

Each host started five servers in turn, eight slots, radix cache on: 32 nodes,
table, table with Triton attention (the launch of 1.1.0), table, 32 nodes.
Requests are greedy with 128 output tokens in a closed loop. "Short" is 200
held-out prompts of 23 to 151 tokens (100 at four clients), in three orders at
eight clients, with the cache flushed before each pass. "24K cached" puts each
prompt behind one of eight loaded contexts of 24,576 tokens of Python source:
160 requests in two orders at eight clients, 80 at four. Every such request read
at least 90% of its context from the cache. Mean request time with a 95%
interval over prompts, positive is faster:

| Workload | Table against 32 nodes, Thor-01 | Thor-02 | Table: FlashInfer against Triton, Thor-01 | Thor-02 |
|---|---:|---:|---:|---:|
| Short, 4 clients | −0.1% [−0.1, −0.1] | +0.2% [−1.1, +1.4] | −1.3% [−6.1, +3.8] | −4.6% [−9.1, +0.1] |
| Short, 6 clients | +1.6% [−1.6, +4.5] | +1.6% [−1.6, +4.6] | −2.4% [−5.3, +0.7] | −3.9% [−6.7, −0.9] |
| Short, 8 clients | +4.3% [+2.4, +6.3] | +5.0% [+3.3, +6.8] | +0.3% [−1.6, +2.5] | −1.8% [−3.6, +0.0] |
| 24K cached, 4 clients | +2.1% [−0.1, +4.6] | −0.4% [−2.8, +1.8] | +19.4% [+14.0, +25.1] | +18.1% [+12.5, +24.2] |
| 24K cached, 8 clients | +14.1% [+12.4, +15.8] | +14.4% [+12.5, +16.2] | +64.7% [+60.7, +68.7] | +62.1% [+58.1, +66.0] |

- Two servers of one launch differed by at most 1.1%.
- Six clients: the interval includes zero, so no gain is claimed there.
- Four clients run 32-node trees in both launches, so that comparison shows the
  noise of the run.
- The gain at eight clients was larger with 24K of context. Every verified
  node reads the whole context, which would explain it; no profile was taken.
- FlashInfer and Triton attention are close at eight clients with short prompts
  and far apart at 24K. The Triton columns rest on one server per host.
- One output length, one drafter (DFlash2) and greedy requests only. Five and
  seven clients, and contexts above 24K at several clients, were not measured.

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
- With `AX_BTREE_NODES_BY_BATCH=adaptive` as merged, eight slots on
  Thor-01: the mixed and stress check passed (600 requests, 0 errors, 61
  aborts sent and 60 seen, references identical; the group of five to
  eight ran 16 nodes after one switch), and with the radix cache on 48 of
  48 checkpoints were served at one, two and eight clients (first token
  equal on 47 of 48, largest probability gap 0.31). The node policy's unit
  tests, with the one that guards against a blocking read of the token
  sums, passed on the Thor GPU (26 tests).
- With the table `2:32,5:16` from the launch defaults (0.7.0), eight slots on Thor-02: the mixed and stress check passed (600
  requests, 0 errors, 61 aborts sent and 60 seen, references identical),
  and with the radix cache on 48 of 48 checkpoints were served at one, two
  and eight clients (first token equal on 46 of 48, largest probability
  gap 0.24).
- The 0.7.0 code, default launch, eight slots, one server on Thor-02. The
  launch log shows Triton attention and the table, both from the defaults.
  Against the two default servers measured above it ran the same number of
  rounds and wrote the same outputs on 72 of 72 prompts of every workload
  at one, two and four clients, and its mean request time was within
  −0.7% to +1.0% at every client count. At six clients its outputs equal
  those of one of the two servers on 72 / 72 / 72 and of the other on
  60 / 72 / 72; at eight they equal both on 72 / 32 / 72 (code / math /
  chat) with the same number of rounds. Against the two servers with the
  table off: +5.3% [+3.0, +7.6] at six clients and +7.6% [+5.3, +9.9] at
  eight. The mixed and stress check passed (600 requests, 0 errors, 61
  aborts sent and 60 seen, references identical), and with the radix
  cache on 48 of 48 checkpoints were served (first token equal on 46 of
  48, largest probability gap 0.24).
- The default launch of the 0.6.7 code against three default servers of
  the 0.6.6 code, eight slots on Thor-02: the same greedy outputs and the
  same number of rounds on 24 of 24 prompts at one client and on 72 of 72
  at two, in both sweeps. Four and eight clients were not compared on one
  prompt set.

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
