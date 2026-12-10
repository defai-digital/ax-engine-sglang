# MiniMax PP2 EAGLE3 design review

Read-only review. Do not modify files, launch a model, or change host state.

## Reading order

1. `results/minimax_thor_speed/REPORT.md` for the hardware, eager baseline and native graph controls.
2. `ax-engine-sglang/ax_engine_sglang/compat.py` and `plugin.py` for transactional, version-checked patches.
3. From the pinned SGLang 1.0.0 source at `/tmp/ax-minimax-win-20261210/source`, read `arg_groups/validation_hook.py`, `models/minimax_m2.py`, `models/llama_eagle3.py`, `managers/scheduler_pp_mixin.py`, and `speculative/eagle_worker_v2.py`.
4. In that same source directory, read `model_executor/runner_utils/buffers.py`, `model_executor/runner/base_runner.py`, `model_executor/runner/decode_cuda_graph_runner.py`, `model_executor/model_runner_components/misc_utils.py`, and `layers/aux_hidden_states.py`.

## Proposed experiment

Use one pinned MiniMax M2.7 NVFP4 target and a matching single-layer EAGLE3 draft with stock target verification, not a changed target checkpoint or sampling policy. The trial is explicitly gated, with TP1/PP2, top-k 1, no attention data/context parallelism or prefill/decode disaggregation, and no adaptive width. Retain the native PP validation, enabling EAGLE3 only for this narrow case.

MiniMax's native EAGLE3 setter only enables capture at the tail, so the early layer requested by the drafter is lost in PP2. Preserve native capture numbering. Capture on rank 0 and send the ordered prefix of auxiliary features with the existing PP proxy tensor transport. The tail prepends those features to its own list before target logits and the draft step. Use the existing `dspark_hidden_states` wire slot and native speculative PP graph input buffers, with corresponding dummy buffers. It remains an EAGLE3 algorithm and uses neither DSpark nor DFlash verification. Do not invent zero-filled values for live requests if a real prefix is missing.

The draft snapshot has local `config.json` plus `safetensors` only. The card documents one Llama-style EAGLE3 layer, a 3,072-wide hidden state, the full 200,064-token target vocabulary and a fixed linear 3-step tree. We will validate an actual C1/4 Thor run and compare complete answers before attributing any speed change to the plugin.

## Requested feedback

Identify the most likely hard blockers in the PP worker, hidden-state row order, graph shape/lifetime, sampling, and prefill-to-verify transition. Cite exact source sites and suggest a constrained test or correction. In particular, distinguish using a native PP relay extension from changing target verification or accepting draft output unchecked.
