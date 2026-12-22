# ax-engine-sglang 1.0.1 launch checks

Run on 2026-12-22 with SGLang 1.0.0 and FlashInfer 0.7.4. The target was
`RadixArk/Qwen3.8-27B-NVFP4`. The drafters were `incoai/Qwen3.8-27B-DFlash2`
and `AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4`.

These runs check that a server starts and answers. They do not measure
throughput, output quality or exact-output parity.

## What was checked

- The batched tree kernels against the one-request kernels, with 16 and 32 nodes.
- `ax-engine-sglang serve MODEL --ax-auto` with each drafter: one request, eight
  requests in one batch (both greedy, 128 tokens) and two sampled requests
  (64 tokens). Each request had to return its full token count and use
  speculative verification. The log had to be free of scheduler, graph-capture
  and memory-access errors.
- On B200 and H200, a third server with explicit settings and `AX_CHAIN_ATTN`.
  Its round records had to show 32-node trees for two requests, 16-node trees
  for three and chain rounds for sampled requests.

## Results

| GPU | `--ax-auto` with DFlash2 | `--ax-auto` with Tendem | Explicit launch | Slots |
|---|---|---|---|---:|
| B200 (SM100) | passed | passed | passed, `AX_CHAIN_ATTN=trtllm_mha` | 8 |
| H200 SXM (SM90) | passed | passed | passed, `AX_CHAIN_ATTN=fa3` | 8 |
| RTX PRO 6000 (SM120) | passed | passed | not run | 8 |
| RTX 5090 (SM120, 32 GB) | out of memory with the defaults; passed with [memory flags](#memory-on-a-32-gb-rtx-5090) | out of memory with the defaults; passed with memory flags | not run | 2 (DFlash2), 4 (Tendem) |
| Jetson Thor (SM110), two hosts | passed on both | passed on both | not run | 8 |

The batched kernel checks passed on every GPU.

## Startup time

Seconds the scheduler needed before the server was ready, one start each. The
first start compiled kernels into empty caches. The second reused them.

| GPU | First start | Second start |
|---|---:|---:|
| B200 | 1,902 (DFlash2) | 237 (Tendem) |
| H200 SXM | 826 (DFlash2) | 73 (Tendem) |
| RTX PRO 6000 | 703 (DFlash2) | 46 (Tendem) |
| Jetson Thor (df-thor-02), default memory fraction | 690 (Tendem) | 181 (DFlash2) |

The RTX 5090 launches took 40 to 43 seconds once the kernels were compiled. Its
first compile was spread over launches that ran out of memory, so it has no
comparable first-start time.

On the B200, one FlashInfer kernel file (`cub_topk`) took about 17 minutes to
compile.

## Memory on a Jetson Thor

A Thor shares its memory between the CPU and the GPU. SGLang's default memory
fraction was 0.826 there.

| Host | Drafter | Fraction | Free after start | Result |
|---|---|---:|---:|---|
| df-thor-01 | DFlash2 | 0.826 | n/a | stalled for over ten minutes after allocating the target KV cache; stopped by hand |
| df-thor-02 | Tendem | 0.826 | 10.2 GB | passed |
| df-thor-02 | DFlash2 | 0.826 | 9.8 GB | passed |
| df-thor-01 | DFlash2 | 0.70 | 25.2 GB | passed |
| df-thor-01 | Tendem | 0.70 | 25.9 GB | passed |
| df-thor-02 | Tendem | 0.70 | 25.1 GB | passed |
| df-thor-02 | DFlash2 | 0.70 | 24.7 GB | passed |

During the stall the scheduler was in a disk wait inside the kernel's file
read-ahead, with about 0.5 GB of page cache left. That points to file pages
being evicted and read again. The GPU driver logged failed allocations during
starts at both settings; the starts at 0.70 logged fewer. `--ax-auto` now sets
0.70 on a Thor for an NVFP4 target. For BF16 it sets 0.80, the value the
package README already recommended, which this run did not test.

## Memory on a 32 GB RTX 5090

`--ax-auto` without memory flags ran out of memory on this card. DFlash2 failed
with 8, 4, 2 and 1 slots, and Tendem with 8, 4 and 2. Tendem with one slot was
not finished.

The next launches added `--chunked-prefill-size 512 --disable-radix-cache` and
the flags below.

| Drafter | Slots | `--mem-fraction-static` | `--max-total-tokens` | Result |
|---|---:|---:|---:|---|
| DFlash2 | 8 | 0.94 | 16,384 | out of memory during startup |
| DFlash2 | 4 | 0.94 | 16,384 | out of memory during startup |
| DFlash2 | 4 | 0.90 | 8,192 | started, then out of memory while serving |
| DFlash2 | 2 | 0.94 | 8,192 | answered every request; the final health check timed out after 20 seconds |
| DFlash2 | 2 | 0.90 | 8,192 | passed, 30,942 MiB in use |
| Tendem | 8 | 0.94 | 16,384 | out of memory during startup |
| Tendem | 4 | 0.94 | 16,384 | passed, 30,866 MiB in use |

The timed-out health check did not recur in the next launch, whose kernels were
already compiled. A kernel compiling while the server was running would explain
it, but the cause was not confirmed.

The Tendem NVFP4 drafter took 1.95 GB once loaded and the BF16 DFlash2 drafter
3.72 GB. With the same flags, Tendem ran four slots where DFlash2 ran out of
memory. `--max-total-tokens` is the token pool shared by all running requests,
so these launches suit short prompts and replies. Each passing setting was
started once.

## Packages under test

| GPU | Build |
|---|---|
| B200, H200 | wheel built at `dd9e0f3`, SHA-256 `19ab74ea…597d` |
| Thor, default fraction and df-thor-01 at 0.70 | wheel built at `c0b00c9` |
| Thor, df-thor-02 at 0.70 | wheel built at `7369a1f` |
| RTX PRO 6000, RTX 5090 | `scripts/install.sh` from the public `v1.0.1` tag |

The commits between `dd9e0f3` and the `v1.0.1` tag changed argument handling in
`--ax-auto`, the smoke script and documentation. The B200 and H200 command lines
and environment are identical under the released code.

Drivers were 595.112.07 on the B200, H200 and RTX PRO 6000, and
595.112.13 on the RTX 5090. The scripts are
[`gpu_wheel_smoke.sh`](../../benchmarks/sglang/gpu_wheel_smoke.sh) and
[`gpu_wheel_smoke.py`](../../benchmarks/sglang/gpu_wheel_smoke.py). Raw logs are
not in the repository.
