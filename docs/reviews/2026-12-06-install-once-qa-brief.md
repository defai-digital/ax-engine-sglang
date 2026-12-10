# QA brief: install-once boundary

Read-only review. Do not modify files, do not run commands that write, and do not propose a rewrite of `plugin._install_fixes`.

## Question

Did centralizing patch-module install flags in `already_installed` / `mark_installed` keep the old rollback contract, and are the new guards safe?

## Contract

`ax_engine_sglang.compat.already_installed(module, flag="_installed")` is `bool(getattr(module, flag, False))`.

`mark_installed(module, flag="_installed")` calls `patch_attribute`, so an active `installation()` rolls the flag back with the other patches. A failed install must leave the flag false so a later call can retry. A second successful call must not wrap the same upstream function again.

Not-applicable returns stay before `mark_installed`:
- `ax_state_cap.install` returns when `POS` is 0 without marking installed.
- `ax_dflash_activity.install` returns when `activity is None` without marking installed.
- `ax_lattice.install` is unchanged. It still assigns the flag through its own `patch_attribute`, because that name falls back to `setattr` when the file is copied outside the package.
- `ax_nvfp4_verify.install(rows)` is unchanged. Tests call it again with a different `rows` inside a fresh `installation()` scope.

## What changed

Existing `_installed` / `_tree_installed` boilerplate now calls the helpers. These installers gained a first-time guard because a second call wrapped the upstream function again: `ax_gdn_recurrent.install`, `ax_gdn_recurrent.install_value_tile` (`_value_tile_installed`), `ax_btree_graph.install`, `fc1_plan.install`, `ax_dflash_activity.install`, `ax_verify_attention.install`, `ax_qwen4_stable_hc.install`, `ax_draft.install`, `ax_dflash_draft_vocab.install`, `fc1_fused.install`, `fc1_conv.install`.

`fc1_fused.install` calls `ax_btree_graph.install` and marks itself only after that returns.

Measured locally after the change: `python -m unittest discover -s ax-engine-sglang/tests` — 618 tests, 8 skipped, OK. `python -m compileall -q ax-engine-sglang/ax_engine_sglang` OK. `python scripts/check_engine_contracts.py --validate-schema` OK.

## Reading order

1. `compat.py` helpers in the diff.
2. `plugin.py` `_install_tree`.
3. `ax_state_cap.py` and `ax_nxt_debug.py` (failure must not stick).
4. `ax_gdn_chain_replay.py` (two flags).
5. `ax_gdn_recurrent.py`, `fc1_fused.py` (new guards, fused calls btree).
6. The new test below.

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Each finding: severity (blocker / major / minor), file, what observable behavior changed, and the smallest fix. If none, write "None."

### Missed risks
One short paragraph.

## Diff

```diff
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_btree_graph.py b/ax-engine-sglang/ax_engine_sglang/ax_btree_graph.py
index b890bf5..b7be023 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_btree_graph.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_btree_graph.py
@@ -1,5 +1,7 @@
 """Select per-node-count GDN tree metadata during graph capture and replay."""
-from ax_engine_sglang.compat import patch_attribute
+import sys
+
+from ax_engine_sglang.compat import already_installed, mark_installed, patch_attribute
 from ax_engine_sglang.config import get_config
 from ax_engine_sglang.runtime import current_runtime
 
@@ -40,6 +42,8 @@ def select_metadata_buffers(backend, spec_info):
 
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
 
     original = GDNAttnBackend.init_forward_metadata_out_graph
@@ -50,3 +54,4 @@ def install():
         return original(self, forward_batch, in_capture=in_capture)
 
     patch_attribute(GDNAttnBackend, "init_forward_metadata_out_graph", metadata)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_dflash_activity.py b/ax-engine-sglang/ax_engine_sglang/ax_dflash_activity.py
index 2e6ce9d..92fbd33 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_dflash_activity.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_dflash_activity.py
@@ -3,8 +3,9 @@
 from collections import Counter, defaultdict
 from functools import wraps
 import os
+import sys
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 
 class Activity:
@@ -107,7 +108,7 @@ activity = Activity() if os.environ.get("AX_DFLASH_BENCH_ACTIVITY") == "1" else
 
 
 def install():
-    if activity is None:
+    if activity is None or already_installed(sys.modules[__name__]):
         return
     from sglang.srt.managers.scheduler_components.internal_state import SchedulerInternalStateController
     from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
@@ -118,3 +119,4 @@ def install():
     patch_attribute(SchedulerInternalStateController, "get_internal_state",
                     activity.wrap_state(SchedulerInternalStateController.get_internal_state))
     patch_attribute(DecodeCudaGraphRunner, "execute", activity.wrap_graph(DecodeCudaGraphRunner.execute))
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py b/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py
index e4c4ff8..4872125 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py
@@ -3,11 +3,12 @@
 from contextvars import ContextVar
 from functools import wraps
 import logging
+import sys
 import time
 from types import SimpleNamespace
 
 from .ax_dflash_activity import activity
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 
 FEATURE = "AX_DFLASH_DRAFT_VOCAB"
@@ -118,6 +119,8 @@ def pack_nvfp4_head(head):
 
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     import torch
     from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
     from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
@@ -257,3 +260,4 @@ def install():
     patch_attribute(DecodeCudaGraphRunner, "capture_one_shape", capture)
     patch_attribute(DecodeCudaGraphRunner, "_make_graph_key", key)
     patch_attribute(DecodeCudaGraphRunner, "execute", replay)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py b/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py
index 7f67fe9..432a1ff 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py
@@ -10,7 +10,7 @@ import triton
 import triton.language as tl
 
 from .ax_dflash_activity import activity
-from .compat import installation, patch_attribute, rebuild_function
+from .compat import already_installed, installation, mark_installed, patch_attribute, rebuild_function
 
 
 FEATURE = "AX_DFLASH_KV_DIRECT"
@@ -125,7 +125,7 @@ def _wrap_append(original, pool_type):
 
 
 def install():
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     from sglang.kernels.ops.speculative.fused_kv_materialize import FusedKVMaterializeHelper
     from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
@@ -146,4 +146,4 @@ def install():
     with installation():
         patch_attribute(FusedKVMaterializeHelper, "materialize", materialize)
         patch_attribute(DFlashWorkerV2, name, _wrap_append(getattr(DFlashWorkerV2, name), MHATokenToKVPool))
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_graph.py b/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_graph.py
index 4c04d43..6c40372 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_graph.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_graph.py
@@ -6,7 +6,7 @@ import logging
 import sys
 
 from .ax_dflash_activity import activity
-from .compat import installation, patch_attribute
+from .compat import already_installed, installation, mark_installed, patch_attribute
 
 
 MAX_BATCH_SIZE = 16
@@ -140,7 +140,7 @@ def _try_replay(worker, inputs, cache_loc, torch, pool_type, draft_tp_context):
 
 
 def install():
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
 
     import torch
@@ -152,4 +152,4 @@ def install():
     original = getattr(DFlashWorkerV2, name)
     with installation():
         patch_attribute(DFlashWorkerV2, name, _wrap_append(original, torch, MHATokenToKVPool, draft_tp_context))
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_dflash_plan.py b/ax-engine-sglang/ax_engine_sglang/ax_dflash_plan.py
index d005b9e..3edf1a7 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_dflash_plan.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_dflash_plan.py
@@ -4,7 +4,7 @@ import logging
 import sys
 
 from .ax_dflash_activity import activity
-from .compat import installation, patch_attribute, rebuild_function
+from .compat import already_installed, installation, mark_installed, patch_attribute, rebuild_function
 
 
 FEATURE = "AX_DFLASH_PLAN_REUSE"
@@ -37,7 +37,7 @@ def _graph_inputs(wrapper, spec, rows, total_prefix, device):
 
 
 def install():
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
 
     from sglang.srt.layers.attention import flashinfer_backend as fi
@@ -112,4 +112,4 @@ def install():
         patch_attribute(fi.FlashInferIndicesUpdaterPrefill, "call_begin_forward", updater)
         patch_attribute(DFlashVerifyInput, "generate_attn_arg_prefill", generate)
         patch_attribute(DFlashWorkerV2, "forward_batch_generation", worker)
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_draft.py b/ax-engine-sglang/ax_engine_sglang/ax_draft.py
index 9d7af15..8e7e2de 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_draft.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_draft.py
@@ -3,9 +3,10 @@
 import inspect
 import json
 from pathlib import Path
+import sys
 import textwrap
 
-from .compat import check_sglang, patch_attribute, rebuild_function
+from .compat import already_installed, check_sglang, mark_installed, patch_attribute, rebuild_function
 from .config import get_config
 from .defaults import AX_DRAFT_VERIFY_WIDTHS
 
@@ -109,6 +110,8 @@ def _forward(native):
 
 
 def install(directory):
+    if already_installed(sys.modules[__name__]):
+        return
     if check_sglang(get_config()).split("+")[0] != "0.5.23":
         raise RuntimeError("AX Draft requires SGLang 0.5.23")
     import torch
@@ -199,3 +202,4 @@ def install(directory):
     AutoConfig.register("ax_draft", AxDraftConfig, exist_ok=True)
     patch_attribute(spec_aux_hidden_state, "_resolve_dflash_aux_hidden_state", resolve_aux)
     patch_attribute(native, "DFlashWorkerV2", AxDraftWorker)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py
index 98b457b..95353fa 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py
@@ -4,7 +4,7 @@ from functools import wraps
 import sys
 
 from .ax_dflash_activity import activity
-from .compat import check_sglang, installation, patch_attribute, rebuild_function
+from .compat import already_installed, check_sglang, installation, mark_installed, patch_attribute, rebuild_function
 from .config import get_config
 from .runtime import current_runtime
 
@@ -107,8 +107,7 @@ def _tree_round_verify(original, nodes):
 def install_tree(worker, nodes):
     """Chain rounds of the tree worker (FC1_DFLASH_TREE) commit by the replay fold; tree rounds keep the
     fused tree verify. `worker` is the generated DFlashTreeWorkerV2."""
-    global _tree_installed
-    if _tree_installed:
+    if already_installed(sys.modules[__name__], "_tree_installed"):
         return
     from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
         commit_gdn_replayssm_fold_after_verify,
@@ -119,12 +118,12 @@ def install_tree(worker, nodes):
         patch_attribute(worker, COMMIT, _replay_commit(getattr(worker, COMMIT), commit_gdn_replayssm_fold_after_verify))
         patch_attribute(GDNAttnBackend, "_replayssm_fold_target_verify",
                         _tree_round_verify(GDNAttnBackend._replayssm_fold_target_verify, nodes))
-        patch_attribute(sys.modules[__name__], "_tree_installed", True)
+        mark_installed(sys.modules[__name__], "_tree_installed")
     print(f"ax-engine-sglang: tree worker chain rounds commit by GDN replay ({FEATURE}=1)", flush=True)
 
 
 def install():
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     if check_sglang(get_config()).split("+")[0] != "0.5.23":
         raise RuntimeError(f"{FEATURE} requires SGLang 0.5.23")
@@ -158,4 +157,4 @@ def install():
         patch_attribute(MambaPool, "__init__", pool_init)
         patch_attribute(KVCacheConfigurator, "_build_hybrid_req_pool", build_pool)
         patch_attribute(DFlashWorkerV2, COMMIT, commit)
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py
index 80a8978..447cd9e 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py
@@ -31,7 +31,7 @@ negative slot and reads but does not change an empty sequence's state; slot 0 ne
 import sys
 from functools import wraps
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 FEATURE = "AX_GDN_PREFILL_GRAPH"
 _installed = False
@@ -170,8 +170,7 @@ def extend_in_graph(backend, layer, meta, mixed_qkv, a, b, output, deps):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     import numpy as np
     import torch
@@ -263,7 +262,7 @@ def install():
                         ("init_forward_metadata", init_forward_metadata),
                         ("forward_extend", forward_extend)):
         patch_attribute(cls, name, value)
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     where = "FlashInfer launched between segments" if kernel_mode == "break" else "FlashInfer captured"
     print(f"ax-engine-sglang: Gated-DeltaNet prefill captured in the breakable prefill graph, up to {max_seqs} "
           f"sequences per bucket, {where} ({FEATURE}=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py
index 9879425..9ae0c85 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py
@@ -18,7 +18,7 @@ Used only for the fp32 state pool without state checkpoints and with a caller ou
 import sys
 from functools import wraps
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 FEATURE = "AX_GDN_PREFILL_POOL"
 _installed = False
@@ -58,8 +58,7 @@ def _wrap_extend(original, prepare, torch):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     import torch
     from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
@@ -71,5 +70,5 @@ def install():
     from .ax_gdn_qkv_prepare import make_prepare
 
     patch_attribute(cls, "extend", _wrap_extend(cls.extend, make_prepare(gdn_prefill_qkv_prepare_fwd), torch))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print(f"ax-engine-sglang: FlashInfer GDN prefill in place on the fp32 state pool ({FEATURE}=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py
index c5d6e53..12464eb 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py
@@ -13,7 +13,9 @@ tree has candidates. A tree round verifies one request, and snapshots live only
 that round commits, so the round uses the whole buffer as one long row (`one_row`).
 """
 
-from .compat import patch_attribute, patch_item
+import sys
+
+from .compat import already_installed, mark_installed, patch_attribute, patch_item
 
 
 # Value columns per program in SGLang's recurrent GDN kernel under the parity profile.
@@ -21,6 +23,8 @@ from .compat import patch_attribute, patch_item
 # the programs. Tiles of 8, 16 and 32 gave the same bits in FP32 and BF16 state, so
 # AR outputs do not change; 4 changed bits.
 PARITY_VALUE_TILE = 8
+_installed = False
+_value_tile_installed = False
 
 
 def install_value_tile():
@@ -30,6 +34,8 @@ def install_value_tile():
     verification window keep one tile shape. Other GPUs, KDA and other head sizes
     keep SGLang's choice.
     """
+    if already_installed(sys.modules[__name__], "_value_tile_installed"):
+        return
     from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent as kernels
 
     native = kernels._select_recurrent_launch_config
@@ -45,6 +51,7 @@ def install_value_tile():
         return native(n, h, hv, k, v, is_kda, target_verify, cache_steps=cache_steps)
 
     patch_item(vars(kernels), "_select_recurrent_launch_config", select)
+    mark_installed(sys.modules[__name__], "_value_tile_installed")
 
 
 def one_row(snapshots, layers=0):
@@ -123,6 +130,8 @@ def replay(decode, scatter, A_log, dt_bias, q, k, v, a, b, *,
 
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     from functools import partial
 
     from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
@@ -148,3 +157,4 @@ def install():
         return scatter(mamba_caches, state_indices, last_correct_step_indices, *args, **kwargs)
 
     patch_item(vars(backend), "scatter_mamba_states_after_mtp_verify", scatter_accepted)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_conv.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_conv.py
index 6f65cf7..910de30 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_conv.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_conv.py
@@ -28,7 +28,7 @@ launch alone measures no slower. At eight clients it lowered the mean request ti
 
 import sys
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 FEATURE = "AX_GDN_VERIFY_CONV"
 TILE = {"BLOCK_N": 128, "num_warps": 4}
@@ -176,8 +176,7 @@ class ChainVerifyConv:
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     import torch
     from sglang.kernels.ops.mamba import causal_conv1d_triton as conv
@@ -189,5 +188,5 @@ def install():
     if missing:
         raise RuntimeError(f"{FEATURE}: SGLang's _causal_conv1d_update_kernel has no argument {missing}")
     patch_attribute(conv, "_causal_conv1d_update_kernel", ChainVerifyConv(kernel, kernel.arg_names, build_kernel()))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print(f"ax-engine-sglang: DFlash chain verify conv stores each window column once ({FEATURE}=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py
index 01fbe70..85e7e51 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py
@@ -22,7 +22,7 @@ from contextvars import ContextVar
 from functools import wraps
 import sys
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 FEATURE = "AX_GDN_VERIFY_TILES"
 RING_BLOCK_V = 16
@@ -83,8 +83,7 @@ class ConvUpdateKernel:
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     import torch
     from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent as recurrent
@@ -97,6 +96,6 @@ def install():
     patch_attribute(recurrent, "fused_sigmoid_gating_delta_rule_update",
                     _wrap_ring(recurrent.fused_sigmoid_gating_delta_rule_update, torch))
     patch_attribute(conv, "_causal_conv1d_update_kernel", ConvUpdateKernel(conv._causal_conv1d_update_kernel))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print(f"ax-engine-sglang: GDN verify on a {RING_BLOCK_V}-wide ring tile and a {CONV_TILE['BLOCK_N']}-channel "
           f"conv tile ({FEATURE}=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py
index aed3f00..96d3b5a 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_views.py
@@ -18,7 +18,7 @@ GDN ReplaySSM fold with an fp32 state (the CuTe DSL fold, bf16, assumes packed i
 
 import sys
 
-from .compat import patch_attribute, rebuild_function
+from .compat import already_installed, mark_installed, patch_attribute, rebuild_function
 
 FEATURE = "AX_GDN_VERIFY_VIEWS"
 _installed = False
@@ -58,8 +58,7 @@ def _verify_views(get_attn_backend, torch):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     import torch
     from sglang.srt.layers.attention.linear import gdn_backend
@@ -71,5 +70,5 @@ def install():
     patch_attribute(qwen3_5, "_ax_gdn_verify_views", _verify_views(get_attn_backend, torch))
     patch_attribute(qwen3_5.Qwen3_5GatedDeltaNet, "forward", forward)
     patch_attribute(gdn_backend.GDNAttnBackend, "forward_extend", forward_extend)
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print(f"ax-engine-sglang: fp32 GDN ReplaySSM verify reads projection views ({FEATURE}=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py b/ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py
index 6e91dd8..5a12733 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py
@@ -14,7 +14,7 @@ when it is handed that very tensor, and otherwise quantizes as before.
 from functools import wraps
 import sys
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 FEATURE = "AX_NORM_FP4"
 STASH = "_ax_norm_fp4"
@@ -163,8 +163,7 @@ def _layer_init(original, fp4_method, counter):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
     from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod
@@ -175,6 +174,6 @@ def install():
     for cls in (qwen3_5.Qwen3_5LinearDecoderLayer, qwen3_5.Qwen3_5AttentionDecoderLayer):
         patch_attribute(cls, "__init__", _layer_init(cls.__init__, ModelOptFp4LinearMethod, counter))
     patch_attribute(ModelOptFp4LinearMethod, "apply", _apply(ModelOptFp4LinearMethod.apply, is_marlin))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print(f"ax-engine-sglang: post-attention norm fused with the NVFP4 gate_up quantization ({FEATURE}=1)",
           flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_b12x.py b/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_b12x.py
index 4215bf7..a1bfd0b 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_b12x.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_b12x.py
@@ -3,7 +3,7 @@
 from functools import wraps
 import sys
 
-from .compat import check_sglang, patch_attribute
+from .compat import already_installed, check_sglang, mark_installed, patch_attribute
 from .config import get_config
 
 FEATURE = "AX_NVFP4_B12X_DOWN128"
@@ -28,8 +28,7 @@ def _route(original, direct, backend):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     if check_sglang(get_config()).split("+")[0] != "0.5.23":
         raise RuntimeError(f"{FEATURE} requires SGLang 0.5.23")
@@ -38,5 +37,5 @@ def install():
 
     patch_attribute(modelopt_quant, "fp4_gemm", _route(
         modelopt_quant.fp4_gemm, modelopt_quant.flashinfer_fp4_gemm, get_fp4_gemm_runner_backend))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print("ax-engine-sglang: b12x enabled only for the 27B NVFP4 down projection at 128 rows", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py b/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py
index 09e0a22..0e30932 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py
@@ -18,7 +18,7 @@ from functools import wraps
 import json
 import sys
 
-from .compat import check_sglang, patch_attribute
+from .compat import already_installed, check_sglang, mark_installed, patch_attribute
 from .config import get_config
 
 FEATURE = "AX_NVFP4_HUMMING"
@@ -125,8 +125,7 @@ def _cached(factory):
 
 
 def install():
-    global _installed
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     if check_sglang(get_config()).split("+")[0] != "0.5.23":
         raise RuntimeError(f"{FEATURE} requires SGLang 0.5.23")
@@ -145,5 +144,5 @@ def install():
     patch_attribute(ModelOptFp4LinearMethod, "process_weights_after_loading",
                     _process(ModelOptFp4LinearMethod.process_weights_after_loading, get_fp4_gemm_runner_backend, ops))
     patch_attribute(ModelOptFp4LinearMethod, "apply", _apply(ModelOptFp4LinearMethod.apply, ops))
-    patch_attribute(sys.modules[__name__], "_installed", True)
+    mark_installed(sys.modules[__name__])
     print("ax-engine-sglang: Humming runs the NVFP4 linears in place of Marlin (AX_NVFP4_HUMMING=1)", flush=True)
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_nxt_debug.py b/ax-engine-sglang/ax_engine_sglang/ax_nxt_debug.py
index 370a825..dd06b04 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_nxt_debug.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_nxt_debug.py
@@ -13,7 +13,7 @@ import collections
 import sys
 import traceback
 
-from ax_engine_sglang.compat import installation, patch_attribute
+from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute
 
 _LOG = collections.deque(maxlen=64)
 _installed = False
@@ -30,11 +30,11 @@ def _f(x):
 
 
 def install(worker_cls):
-    if _installed:
+    if already_installed(sys.modules[__name__]):
         return
     with installation():
         _install(worker_cls)
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
 
 
 def _install(worker_cls):
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_qwen4_stable_hc.py b/ax-engine-sglang/ax_engine_sglang/ax_qwen4_stable_hc.py
index 0312428..a7e82eb 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_qwen4_stable_hc.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_qwen4_stable_hc.py
@@ -2,8 +2,9 @@
 
 from functools import wraps
 import logging
+import sys
 
-from .compat import installation, patch_attribute, rebuild_function
+from .compat import already_installed, installation, mark_installed, patch_attribute, rebuild_function
 
 FEATURE = "AX_QWEN4_STABLE_HC"
 MARK = "_ax_qwen4_stable_hc"
@@ -52,6 +53,8 @@ def mark_target(model, model_type, hc_type):
 
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     try:
         import torch
         from sglang.srt.layers.hyperconnection import GatedResidual
@@ -101,3 +104,4 @@ def install():
         patch_attribute(GatedResidual, "mix", mix)
         patch_attribute(ModelRunner, "load_model", load)
         patch_attribute(ModelRunner, "update_model_fields", update)
+        mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_state_cap.py b/ax-engine-sglang/ax_engine_sglang/ax_state_cap.py
index f837a9e..71b63c3 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_state_cap.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_state_cap.py
@@ -18,7 +18,7 @@ from __future__ import annotations
 from functools import partial
 import sys
 from ax_engine_sglang.config import get_config
-from ax_engine_sglang.compat import installation, patch_attribute, patch_item, rebuild_function
+from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute, patch_item, rebuild_function
 
 _rebuild = partial(rebuild_function, feature="AX_SSM_POSITIONS")
 
@@ -86,7 +86,7 @@ def guard_verify(native):
 
 
 def install():
-    if _installed or not POS:
+    if already_installed(sys.modules[__name__]) or not POS:
         return
     from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
     from sglang.srt.mem_cache.memory_pool import MambaPool
@@ -115,7 +115,7 @@ def install():
             patch_attribute(KVCacheConfigurator, "_handle_max_mamba_cache", budget)
         patch_attribute(TritonGDNKernel, "target_verify", guard_verify(TritonGDNKernel.target_verify))
         patch_attribute(BaseRunner, "_dummy_run", mark_dummy_run(BaseRunner._dummy_run))
-        patch_attribute(sys.modules[__name__], "_installed", True)
+        mark_installed(sys.modules[__name__])
     print(f"[ax_state_cap] intermediate SSM cache capped at {POS} draft positions per slot", flush=True)
 
 
diff --git a/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py b/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py
index 80af6ad..99470fb 100644
--- a/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py
+++ b/ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py
@@ -1,7 +1,8 @@
 """Run FlashInfer target verification as one paged decode per proposed history."""
 from functools import wraps
+import sys
 
-from .compat import patch_attribute
+from .compat import already_installed, mark_installed, patch_attribute
 
 
 def branch_pages(indices, kv_bounds, width, mask):
@@ -31,6 +32,8 @@ def branch_pages(indices, kv_bounds, width, mask):
 
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     import torch
     from flashinfer import BatchDecodeWithPagedKVCacheWrapper
     from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend, KVWriteLoc
@@ -136,3 +139,4 @@ def install():
     patch_attribute(cls, "init_forward_metadata", eager)
     patch_attribute(cls, "init_forward_metadata_out_graph", graph_plan)
     patch_attribute(cls, "forward_extend", extend)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/compat.py b/ax-engine-sglang/ax_engine_sglang/compat.py
index 6e2bb25..c69e079 100644
--- a/ax-engine-sglang/ax_engine_sglang/compat.py
+++ b/ax-engine-sglang/ax_engine_sglang/compat.py
@@ -74,6 +74,21 @@ def patch_item(target, name, value):
         patches.item(target, name, value)
 
 
+def already_installed(module, flag="_installed"):
+    """Whether this patch module finished install() and kept that flag."""
+    return bool(getattr(module, flag, False))
+
+
+def mark_installed(module, flag="_installed"):
+    """Record a finished install on the active patch set.
+
+    ``installation()`` rollback clears the flag, so a failed startup can retry.
+    Call this only after the install body has succeeded. A return that means
+    "not applicable" must happen before this call.
+    """
+    patch_attribute(module, flag, True)
+
+
 def check_sglang(config):
     version = getattr(importlib.import_module("sglang"), "__version__", "?")
     if version.split("+")[0] not in TESTED_SGLANG and not config.allow_untested_sglang:
diff --git a/ax-engine-sglang/ax_engine_sglang/fc1_conv.py b/ax-engine-sglang/ax_engine_sglang/fc1_conv.py
index e565ead..fb6fd55 100644
--- a/ax-engine-sglang/ax_engine_sglang/fc1_conv.py
+++ b/ax-engine-sglang/ax_engine_sglang/fc1_conv.py
@@ -1,9 +1,11 @@
-from ax_engine_sglang.compat import patch_attribute
 # SPDX-License-Identifier: Apache-2.0
 # See NOTICE for upstream attribution.
+import sys
+
 import torch, triton
 import triton.language as tl
 import fc1_fused as F
+from ax_engine_sglang.compat import already_installed, mark_installed, patch_attribute
 
 @triton.jit
 def conv(CS, X, W, B, CI, Slot, ISlot, IW, Y, C: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr, I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr, I3: tl.constexpr, BIAS: tl.constexpr, BC: tl.constexpr):
@@ -28,6 +30,8 @@ def conv(CS, X, W, B, CI, Slot, ISlot, IW, Y, C: tl.constexpr, CS0: tl.constexpr
     tl.store(Y + n * C + c, acc / (1 + tl.exp(-acc)), mask=m)
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     from sglang.srt.layers.attention.linear import gdn_backend as backend
     original = backend.causal_conv1d_update
 
@@ -56,3 +60,4 @@ def install():
         F.context().current_mixed = out[0]
         return out.transpose(1, 2)
     patch_attribute(backend, 'causal_conv1d_update', call)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/fc1_fused.py b/ax-engine-sglang/ax_engine_sglang/fc1_fused.py
index 0121221..25371c1 100644
--- a/ax-engine-sglang/ax_engine_sglang/fc1_fused.py
+++ b/ax-engine-sglang/ax_engine_sglang/fc1_fused.py
@@ -1,8 +1,9 @@
 # SPDX-License-Identifier: Apache-2.0
 # See NOTICE for upstream attribution.
 import os
+import sys
 from ax_engine_sglang.runtime import current_runtime
-from ax_engine_sglang.compat import patch_attribute
+from ax_engine_sglang.compat import already_installed, mark_installed, patch_attribute
 from ax_engine_sglang.config import get_config
 
 NN = get_config().tree_nodes
@@ -118,6 +119,8 @@ def snapshots(S, K, V, G, A, Path, Ends, Slot, InterSlot, Out, NN: tl.constexpr,
     tl.store(Out + l * OS0 + dst * OS1 + tl.maximum(u, 0) * OS2 + h * OS3 + iv[None, :] * OS4 + ik[:, None] * OS5, new, mask=u >= 0)
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
 
     from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
     from sglang.srt.speculative import eagle_worker_common as common
@@ -326,4 +329,5 @@ def install():
     if get_config().btree_nodes_table:
         from ax_engine_sglang.ax_btree_graph import install as install_btree_graph
         install_btree_graph()
+    mark_installed(sys.modules[__name__])
 
diff --git a/ax-engine-sglang/ax_engine_sglang/fc1_plan.py b/ax-engine-sglang/ax_engine_sglang/fc1_plan.py
index d05f77f..6020cff 100644
--- a/ax-engine-sglang/ax_engine_sglang/fc1_plan.py
+++ b/ax-engine-sglang/ax_engine_sglang/fc1_plan.py
@@ -1,12 +1,15 @@
 # SPDX-License-Identifier: Apache-2.0
 # See NOTICE for upstream attribution.
 """Our-only, single-request tree plan using known host lengths, no GPU readback."""
-from ax_engine_sglang.compat import patch_attribute
+from ax_engine_sglang.compat import already_installed, mark_installed, patch_attribute
 import inspect
+import sys
 import torch
 from ax_engine_sglang.runtime import current_runtime
 
 def install():
+    if already_installed(sys.modules[__name__]):
+        return
     import flashinfer
     from sglang.srt.layers.attention.flashinfer_backend import fast_prefill_plan
     cls = flashinfer.BatchPrefillWithPagedKVCacheWrapper
@@ -42,3 +45,4 @@ def install():
         return fast_prefill_plan(self, **vals)
     patch_attribute(cls, 'plan', plan)
     patch_attribute(cls, 'begin_forward', plan)
+    mark_installed(sys.modules[__name__])
diff --git a/ax-engine-sglang/ax_engine_sglang/plugin.py b/ax-engine-sglang/ax_engine_sglang/plugin.py
index 3c6e2ee..1585242 100644
--- a/ax-engine-sglang/ax_engine_sglang/plugin.py
+++ b/ax-engine-sglang/ax_engine_sglang/plugin.py
@@ -7,7 +7,10 @@ from types import MethodType
 from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
 from sglang.srt.speculative.spec_registry import CustomSpecAlgo
 from .config import fa3_tree_error, get_config, server_args_error, startup_config
-from .compat import check_sglang, installation, patch_attribute, patch_item, rebuild_function
+from .compat import (
+    already_installed, check_sglang, installation, mark_installed, patch_attribute, patch_item,
+    rebuild_function,
+)
 from .runtime import current_runtime
 _registered = False
 _tree_installed = False
@@ -135,14 +138,14 @@ def _install_fixes(config):
 
 
 def _install_tree():
-    global _tree_installed
-    if _tree_installed:
+    module = __import__("sys").modules[__name__]
+    if already_installed(module, "_tree_installed"):
         return
     config = get_config()
     check_sglang(config)
     with installation():
         _install_tree_hooks(config)
-        patch_attribute(__import__('sys').modules[__name__], '_tree_installed', True)
+        mark_installed(module, "_tree_installed")
 
 
 def _verify_attention_backend(runner, spec):
```

## New test

```python
"""One rollback contract for patch modules that install once."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute


class InstallOnceTests(unittest.TestCase):
    def test_a_failed_install_can_be_retried_and_a_second_success_is_a_no_op(self):
        module = ModuleType("ax_install_once_probe")
        module._installed = False
        calls = []
        target = SimpleNamespace(value=0)

        def install():
            if already_installed(module):
                return
            with installation():
                calls.append("run")
                patch_attribute(target, "value", target.value + 1)
                if len(calls) == 1:
                    raise RuntimeError("boom")
                mark_installed(module)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            install()
        self.assertEqual(target.value, 0)
        self.assertFalse(already_installed(module))
        install()
        self.assertEqual(target.value, 1)
        self.assertTrue(module._installed)
        install()
        self.assertEqual(calls, ["run", "run"])
        self.assertEqual(target.value, 1)

    def test_the_flag_rolls_back_with_the_patch_set(self):
        module = ModuleType("ax_install_flag_probe")
        module._installed = False
        target = SimpleNamespace(value="original")
        with self.assertRaisesRegex(RuntimeError, "later"):
            with installation():
                patch_attribute(target, "value", "patched")
                mark_installed(module)
                raise RuntimeError("later")
        self.assertFalse(module._installed)
        self.assertEqual(target.value, "original")

    def test_a_named_flag_does_not_count_as_the_default_install(self):
        module = ModuleType("ax_install_named_probe")
        module._installed = False
        module._tree_installed = False
        mark_installed(module, "_tree_installed")
        self.assertFalse(already_installed(module))
        self.assertTrue(already_installed(module, "_tree_installed"))


if __name__ == "__main__":
    unittest.main()
```
