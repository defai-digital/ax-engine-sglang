# Jetson Thor: replay chain rounds and batched trees for the tree server

Run on November 29, 2026 on two Jetson Thor hosts (Thor-01 and Thor-02), one
server per host at a time. The runs retest ax-engine-sglang 0.6.3 on SM110
and measure the launch defaults that `main` adds for it after 0.6.3: replay
chain rounds, batched trees, and the ring verify kernels.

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
differed from the first by 1.0–1.6%, and the two hosts agreed within 1%.

The default launch on SM110 is now `FC1_DFLASH_TREE` with
`AX_GDN_CHAIN_REPLAY=1` and `AX_BTREE=min(8, --max-running-requests)`. One
request gets a 32-node tree, two to eight grouped greedy requests get one
32-node tree each in one target pass, and other batches get a replay chain
round. `AX_GDN_CHAIN_REPLAY=0` and `AX_BTREE=0` restore the 0.6.3 launch.

## Eight slots (Thor-02)

Output tok/s:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 2 | 58.9 / 50.6 / 31.5 | 87.1 / 86.7 / 53.9 | 131.6 / 145.6 / 87.7 | 185.8 / 200.9 / 124.1 |
| AX tree 32, 0.6.3 default | 1 | 89.4 / 75.8 / 41.8 | 98.5 / 89.9 / 51.5 | 141.2 / 145.8 / 86.6 | 203.7 / 215.5 / 128.8 |
| AX tree 32, replay chain rounds | 1 | 90.1 / 76.3 / 42.2 | 105.5 / 96.6 / 55.9 | 158.6 / 165.1 / 99.9 | 236.7 / 260.2 / 157.9 |
| AX tree 32, replay and `AX_BTREE=4` | 1 | 91.1 / 77.0 / 42.6 | 124.7 / 122.2 / 66.4 | 214.9 / 201.4 / 104.4 | 234.7 / 267.5 / 158.8 |
| AX tree 32, SM110 defaults (`AX_BTREE=8`) | 3 | 90.6 / 76.6 / 42.4 | 124.3 / 122.0 / 65.5 | 214.3 / 200.8 / 104.1 | 313.5 / 313.6 / 161.8 |

Mean request time, ms:

| Lane | n | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|---:|
| Stock SGLang DFlash2 | 2 | 2,173.2 / 2,529.2 / 4,064.1 | 2,709.3 / 2,828.5 / 4,735.1 | 3,205.8 / 3,382.4 / 5,500.8 | 4,061.2 / 4,375.7 / 7,196.3 |
| AX tree 32, 0.6.3 default | 1 | 1,431.8 / 1,689.2 / 3,061.4 | 2,505.3 / 2,785.2 / 4,961.6 | 3,162.3 / 3,401.5 / 5,564.4 | 3,988.0 / 4,345.5 / 7,198.0 |
| AX tree 32, replay chain rounds | 1 | 1,419.8 / 1,676.9 / 3,034.7 | 2,334.3 / 2,587.9 / 4,564.0 | 2,788.4 / 2,995.4 / 4,812.6 | 3,350.6 / 3,598.8 / 5,804.9 |
| AX tree 32, replay and `AX_BTREE=4` | 1 | 1,405.1 / 1,661.1 / 3,004.5 | 1,918.2 / 2,032.1 / 3,831.6 | 2,187.0 / 2,463.9 / 4,536.2 | 3,325.2 / 3,558.4 / 5,760.2 |
| AX tree 32, SM110 defaults (`AX_BTREE=8`) | 3 | 1,413.1 / 1,671.4 / 3,015.3 | 1,925.2 / 2,035.4 / 3,885.1 | 2,193.1 / 2,471.6 / 4,550.8 | 2,738.4 / 3,070.1 / 5,667.2 |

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
With `AX_BTREE=4` the eight-client gain is +0.8 / +1.1 / +0.8%, so the
default takes the cap of eight. One-client outputs were identical to the
0.6.3 default on 24 of 24 prompts for every lane.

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

## Validation

Both checks ran on servers that took every setting from the launch
defaults.

- Mixed and stress (`AX_BTREE` rounds, sampled requests, aborts): 600
  requests, 0 errors, 66 aborts, references identical before and after, at
  eight slots on Thor-02; the same check passed at four slots on Thor-01.
- Radix cache on, eight slots (`benchmarks/sglang/radix_multiturn.py`):
  48 of 48 expected state checkpoints served at one, two and eight clients.
  The first token of a warm request matched the cold request on 47 of 48, with a
  largest probability gap of 0.30; NVFP4 greedy outputs are not repeatable
  with the cache on, on stock SGLang as well.

## Rejected on SM110

| Candidate | Result |
|---|---|
| cute-dsl FP4 GEMMs | FlashInfer refuses `mm_fp4` with `cute-dsl` on capability 110 |
| 16-node tree at one client | +1.8 / −8.4 / −0.7% against 32 nodes |
| 64-node tree at one client | +1.0 / +1.6 / +3.3%, first token 6 ms later |
| `--attention-backend triton` | +5.2 / −0.5 / +9.2% at one client, −4.3 / −1.0 / +2.3% at two, −0.5 / −0.7 / −6.0% at four; one-client outputs equal on 7 of 24 prompts |
| 16-node batched trees | +32.0 / +32.6 / +22.3% at four clients against the 0.6.3 default, −10.3% on math at one client; no better than 32-node trees |

At one client a 32-node tree round took 104 ms and accepted 11.04 / 9.07 /
4.68 tokens. A stock DFlash2 chain round took 103.5 ms and accepted 6.60 /
5.55 / 3.36 tokens.
