### 1. Supported versions

**Pin the next AX release to SGLang 1.0.1 after qualification.** Keep the published AX wheel as the 1.0.0 rollback. I’d defer the switch if Thor cannot run the new stack or a required route regresses. Support both in one release only if users need new AX fixes on 1.0.0 and both stacks can be qualified independently. `ax-engine-sglang/pyproject.toml:13`

### 2. Tree worker integration

**Use the registered worker subclass and upstream a hook before verification binds its rows.** Reuse `_propose_selector_block` and `_maybe_build_draft_sampler` for proposals and `_observe_acceptance` for accounting where its dispatch applies. `_plan_verify` and `_run_compact_verify` handle chain layouts after block binding. The DMTP hooks (`_fill_draft_block`, `_condition_draft_embeds`, `_split_target_hidden`, `_after_target_prefill`, `_after_target_verify`) don’t replace tree verification. `DFlashRuntime.decode_round`, `draft_sampler`, and `draft_graph_tail_hook` sit behind the megakernel binding. Until the tree dispatch hook lands, keep one version-pinned, fail-closed edit there. `ax-engine-sglang/ax_engine_sglang/plugin.py:84` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:2135` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:4008` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:4288` · `upstream/1.0.1/sglang/srt/kernel_plugins/nvidia/kimi_k31_dflash_binding.py:83`

### 3. GDN replay

**Try upstream compact replay first for chains.** Compare it, lossless tuple replay, and AX’s raw fold against full-state snapshots and subsequent AR tokens. Force partial accepts, radix checkpoint reuse, and chain/tree alternation. Choose by parity first, then memory per slot and warmed latency on each shipped architecture. Keep AX’s fold only if it earns its maintenance cost. Compact replay is chain-only, and tuple replay requires top-k 1 and excludes ReplaySSM. `upstream/1.0.1/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:2042` · `upstream/1.0.1/sglang/srt/mem_cache/memory_pool.py:174`

### 4. Silent token failures

**Test slot identity, sampling order, and committed lengths first.** Old graphs stage parameters by batch row. New graphs resolve by request slot. A stale slot can silently assign another request’s temperature or greedy mode. Old verify masks logits and unpacks a tuple. New verify needs the overlap barrier for pending grammar and processor history, and `commit` can shorten the accept. Using its input lengths for KV or GDN can corrupt the next round. These are inferred failure modes, unconfirmed at runtime. `upstream/1.0.0/sglang/srt/speculative/dflash_worker_v2.py:420` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:426` · `upstream/1.0.0/sglang/srt/speculative/dflash_worker_v2.py:4413` · `upstream/1.0.1/sglang/srt/sampling/sampling_pipeline.py:206` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:4183`

### 5. GPU release gate

**Start on Thor, then rent for distinct paths.** After static and CPU checks, prove clean aarch64 install, kernel launches, then eager and graph correctness with mixed sampling, grammar, cancellation, and slot reuse. Thor cu134 viability is unconfirmed. Rent B200 for SM100 replay and fused selection, then RTX 5090 for SM120 and graph capacity. Add PRO 6000 or H200 for claims requiring their memory or kernels. Require short and long greedy parity against same-version serialized AR and sampled distribution checks. Time stock and AX 1.0.1 with matched graph buckets, then smoke shipped defaults. Skip broad sweeps and unclaimed routes. `upstream/1.0.1/sglang/srt/layers/attention/linear/gdn_backend.py:766` · `upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:1061` · `upstream/1.0.1/sglang/srt/arg_groups/memory_hook.py:134`

### 6. Installation

**Have the installer select a pinned, hash-verified cu134 torch wheel by architecture and Python ABI**, then resolve AX and its dependencies together. Wheel availability and upstream dependency pins are unconfirmed from the source trees. Have `doctor` report resolved versions, `torch.version.cuda`, driver, and GPU capability. Require CUDA allocation, synchronization, and representative FlashInfer and sglang-kernel launches. The current installer uses plain pip. `scripts/install.sh:38`

### 7. First decision

**Prove the exact release stack on Thor before porting the worker.** Decide which model, GPU, and route claims must survive, and what blocks release. Reconcile the qualification premise first. The local table is keyed to **0.5.23** and records long-output tree divergence. `ax-engine-sglang/ax_engine_sglang/qualification.py:53`
