# RTX 5090 · Qwen4-35B-A3B NVFP4 DFlash2 commit audit

This is an instrumented, same-forward correctness diagnostic. It does
not measure throughput or establish token parity against autoregressive
decoding, AX ReplaySSM, a separate server, or a different engine.

## Observed results

All five requests finished at their expected lengths, returning 152 output
tokens total. The worker, scheduler, GDN and draft-KV checks passed for all
20 recorded verify rounds in the full launch. Every round replayed the
target CUDA graph. Three requests reached their output limit before the
end of the worker's final block. The scheduler correctly trimmed four
tokens in total.

| Actual requests in the verify batch | Rounds | Target graph replays | Rejected KV rows before counting layers |
|---:|---:|---:|---:|
| 1 | 8 | 8 | 7 |
| 2 | 1 | 1 | 5 |
| 4 | 11 | 11 | 53 |
| **Total** | **20** | **20** | **65** |

Across the 54 per-request verify decisions, the observed commit lengths 1,
2, 3 and 4 occurred 11, 10, 12 and 21 times. These lengths include the
anchor. There were 40 exact, finite GDN comparisons (20 temporal and 20
convolution) and 200 exact, finite draft K/V comparisons across 100 layer
writes. All 325 rejected layer-rows were unchanged. The preliminary
single-request launch, used to verify the hook call sites, is not included
in these counts. The full JSONL capture has SHA-256
`38940422e67bc9beb7f44d6a9e58e57cc4273caad97041e9e908ae5dc7e40da1`.

## Runtime and scope

- One GeForce RTX 5090 with driver 595.112.07, Python 3.12.3,
  PyTorch 2.14.1+cu130, FlashInfer 0.7.4 with its SM120f cache, and
  SGLang source `cd1dc2840977f9a39c731442f09fcee9cabd2225`
  (`0.5.24.dev1+gcd1dc28`). The editable SGLang install omits optional
  Rust extensions. Only the diagnostic SGLang plugin is enabled.
- The [NVFP4 target](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7)
  and [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
  have eleven and one weight shards, respectively. All twelve local weight
  files match the SHA-256 published in the corresponding revision's LFS
  records. The target and draft config files have SHA-256
  `a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7`
  and `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f`.
- One GPU rank, four request slots, a 1,792-token context cap, 8,192 KV
  pool tokens, width-four block verification, BF16 target/draft KV, and
  native Triton GDN snapshots. Non-overlapped scheduling and the eager
  target-hidden draft KV writer allow readback. Radix cache and draft KV
  ring are off. The target captured full decode graphs at batches 1–4
  and breakable prefill graphs at token buckets 32, 64, 128 and 256. The
  draft also captured full verify graphs at batches 1–4. Only replay of the
  target graph was verified for each recorded round.

## What the probe checks

| Boundary | Reference and actual observation |
|---|---|
| Greedy acceptance | Compare the worker's token IDs, accepted prefix and published sequence length against the host oracle using that forward's actual candidates and target winners. |
| GDN state | Check the source row by batch order, the destination slot against the request pool, and the selected step against the oracle. Read back temporal and convolution state and compare it to that step's snapshot. |
| Draft KV | Derive the physical destinations from the request token table. Read back accepted K/V and compare to the projected writer inputs. Verify that every rejected row is bit-identical before and after target-hidden materialization. The earlier draft forward can temporarily populate those scratch rows. |
| Scheduler | Reconcile the expected request IDs and output budgets. Check visible tokens after budget trimming and continuity of the next anchor and sequence length. The final token count is also checked at the HTTP boundary. |

This only verifies copying and publishing the native path's own snapshots
and projected draft KV, not the numerical correctness of the snapshot
producer, projection, or target logits. In particular it does not prove that
the next target forward consumes the same state as an independent reference.
EOS, sampled requests, cancellations, overlap, longer contexts, tree paths,
and the AX production plugin's state kernels are out of scope.

## Reproduce

In an isolated Python environment with the runtime above, expose the
diagnostic's module and register it as a SGLang general plugin. Set
`RUN_DIR` to a fresh directory and `MODEL` and `DRAFT` to the local snapshots.
Run the server from the repository root.

```bash
meta="$RUN_DIR/qwen4commit-0.0.0.dist-info"
mkdir -p "$meta"
printf 'Name: qwen4commit\nVersion: 0.0.0\n' > "$meta/METADATA"
printf '[sglang.srt.plugins]\nqwen4commit = qwen4_commit_probe:register\n' > "$meta/entry_points.txt"
export PYTHONPATH="$RUN_DIR:$PWD/benchmarks/sglang:$PWD/ax-engine-sglang${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_PLUGINS=qwen4commit HF_HUB_OFFLINE=1
export SGLANG_OPT_DFLASH_AUX_GRAPH=0 SGLANG_OPT_DFLASH_AUX_OVERLAP=0
export AX_QWEN4_COMMIT_PROBE="$RUN_DIR/rounds.jsonl" AX_QWEN4_COMMIT_ROUNDS=192
python -m sglang.launch_server --model-path "$MODEL" --speculative-draft-model-path "$DRAFT" \
  --host 127.0.0.1 --port 31995 --served-model-name qwen --trust-remote-code --tp-size 1 \
  --max-running-requests 4 --context-length 1792 --mem-fraction-static 0.94 --max-total-tokens 8192 \
  --disable-radix-cache --disable-flashinfer-autotune --skip-server-warmup --random-seed 42 \
  --kv-cache-dtype bf16 --speculative-draft-kv-cache-dtype bf16 --speculative-algorithm DFLASH \
  --speculative-dflash-block-size 4 --speculative-use-block-verification --disable-overlap-schedule \
  --cuda-graph-max-bs-decode 4 --cuda-graph-bs-prefill 32 64 128 256
```

Submit one 24-token request with ID `single-0`, then a native
`/generate` batch with IDs `batch-0` through `batch-3` and 32 tokens per
request. In both cases set `temperature=0` and `ignore_eos=true`.
Use these prompts in order for the batch. The single request uses the first
prompt.

1. Write a small Python function to add two integers. Output code only.
2. Complete this Python snippet with code only: def reverse_words(sentence):
3. In one clear paragraph, explain why ice floats.
4. Count forward from one through ten, spelling each number.

From the client, write the JSON map of those request IDs to their expected
token budgets to `$RUN_DIR/requests.json`. Confirm that all five responses
have the requested completion counts before checking the receipt:

```bash
python benchmarks/sglang/qwen4_commit_probe.py "$RUN_DIR/rounds.jsonl" \
  --requests "$RUN_DIR/requests.json" --require-graph --require-batch-size 4
```

The flags require actual target graph replay and rejected-row coverage in an
observed four-request verification batch. Four submitted requests on their own
are not evidence that the four-request batch was exercised.

## Review and next gate

Independent CLI reviews converged on two plausible false passes. The
initial reader had no way to detect a request omitted from the entire
capture, and the tensor hooks could use the same wrong addresses as the
write they were checking. The full diagnostic reconciles the client
manifest, fails on missing scheduler rows and capture-limit overflow,
checks the KV addresses against the request token table, and refuses
non-positional GDN scratch rows. CPU tests reject receipts with omitted
requests, unchecked mappings, corrupt tensors, and four-way coverage
claimed without actual rejection at that size.

Next, compare a fixed accepted prefix and its next target forward against
a separate reference, starting from identical pre-verify recurrent and
KV state. Compare GDN and KV payloads before logits so a target-side
numerical difference is not incorrectly blamed on acceptance or commit.
Keep performance runs separate from the synchronizing readback hooks.
