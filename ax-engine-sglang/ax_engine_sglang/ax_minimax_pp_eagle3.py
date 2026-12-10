"""Send MiniMax EAGLE3's early layer features through the native PP2 proxy.

The target verifier and tail draft worker are still SGLang's. Only the
transport of features that the single-rank MiniMax model already captures
changes. The wire slot is named after DSpark in SGLang 1.0.0, but is just a
BF16 tensor buffer and is unused by the other algorithms in this trial.
"""

import json
from functools import wraps
from pathlib import Path
import sys

from .compat import already_installed, mark_installed, patch_attribute, patch_item, rebuild_function

FEATURE = "AX_MINIMAX_PP_EAGLE3"
PROXY_KEY = "dspark_hidden_states"
_installed = False


def _checkpoint_config(model_path):
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{FEATURE} requires a readable local checkpoint config in {model_path!r}") from error
    if not isinstance(config, dict):
        raise ValueError(f"{FEATURE} requires a JSON object in {model_path!r}/config.json")
    return config


def _accept_pp_eagle3(cfg, enabled):
    if cfg.speculative_algorithm.upper() != "EAGLE3":
        return False
    if not enabled or (cfg.tp_size, cfg.pp_size, cfg.dp_size, cfg.attn_cp_size) != (1, 2, 1, 1):
        raise ValueError(f"{FEATURE} requires TP1/PP2, no DP or CP, and SGLANG_ENABLE_PP_SPEC=1")
    if cfg.device != "cuda" or cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        raise ValueError(f"{FEATURE} requires CUDA and non-overlapped MoE batches")
    if (cfg.speculative_eagle_topk != 1
            or cfg.speculative_num_steps not in (1, 2, 3)
            or cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1):
        raise ValueError(f"{FEATURE} requires a linear EAGLE3 proposal of one to three steps")
    target = _checkpoint_config(cfg.model_path)
    draft = _checkpoint_config(cfg.speculative_draft_model_path)
    if (target.get("model_type"), target.get("hidden_size"), target.get("num_hidden_layers"),
            target.get("vocab_size")) != ("minimax_m2", 3072, 62, 200064):
        raise ValueError(f"{FEATURE} requires the MiniMax M2.7 target architecture")
    if (draft.get("architectures") != ["LlamaForCausalLMEagle3"]
            or draft.get("hidden_size") != target["hidden_size"]
            or draft.get("target_hidden_size", target["hidden_size"]) != target["hidden_size"]
            or draft.get("num_hidden_layers") != 1
            or draft.get("vocab_size") != target["vocab_size"]
            or draft.get("draft_vocab_size") not in (32000, target["vocab_size"])):
        raise ValueError(f"{FEATURE} requires a matching 32K or full-vocabulary MiniMax EAGLE3 draft")
    eagle = draft.get("eagle_config", {})
    if not isinstance(eagle, dict) or not eagle.get("use_aux_hidden_state", True):
        raise ValueError(f"{FEATURE} requires a draft that consumes target auxiliary features")
    return True


def _capture_plan(num_layers, start, end, layer_ids):
    # The native setter shifts explicit EAGLE3 layer numbers to the residual
    # stream at the beginning of the following layer. Default indices are
    # already expressed in that convention.
    layers = [2, num_layers // 2, num_layers - 3] if layer_ids is None else [i + 1 for i in layer_ids]
    if len(layers) != 3 or layers != sorted(set(layers)) or not all(0 <= i < num_layers for i in layers):
        raise ValueError(f"{FEATURE} requires three ascending, distinct in-range capture layers")
    return [i for i in layers if start <= i < end], sum(i < start for i in layers)


def _set_capture(native):
    @wraps(native)
    def set_eagle3_layers_to_capture(self, layer_ids=None):
        if self.pp_group.world_size != 2:
            return native(self, layer_ids)
        part = self.model
        local, prefix_count = _capture_plan(self.config.num_hidden_layers, part.start_layer, part.end_layer, layer_ids)
        native(self, layer_ids)
        part.layers_to_capture = local
        part._ax_eagle3_prefix_width = prefix_count * self.config.hidden_size

    return set_eagle3_layers_to_capture


def _validated_prefix(incoming, expected_width, hidden=None):
    if incoming is None:
        raise RuntimeError(f"{FEATURE}: no PP proxy was received at the feature consumer")
    if hidden is None:
        hidden = incoming.tensors.get("hidden_states")
    prefix = incoming.tensors.get(PROXY_KEY)
    if (hidden is None or prefix is None or prefix.shape != (hidden.shape[0], expected_width)
            or prefix.dtype != hidden.dtype or prefix.device != hidden.device):
        raise RuntimeError(f"{FEATURE}: missing or incompatible auxiliary features from the earlier stage")
    return prefix


def _prepend_prefix(aux, incoming, expected_width, hidden):
    if expected_width:
        aux.append(_validated_prefix(incoming, expected_width, hidden))


def _return_proxy(proxy, aux, prefix_enabled, cat):
    if prefix_enabled and aux:
        proxy.tensors[PROXY_KEY] = aux[0].contiguous() if len(aux) == 1 else cat(aux, dim=-1)
    return proxy


def _get_proxy_width(self):
    # Structural protocol used by SGLang's native decode and prefill graph
    # runners to size the existing auxiliary PP input buffer.
    return getattr(self.model, "_ax_eagle3_prefix_width", 0)


def _dummy_buffers(native):
    @wraps(native)
    def alloc(self, *args, **kwargs):
        buffers = native(self, *args, **kwargs)
        width = self.model_runner.get_pp_proxy_dspark_hidden_size()
        if (width and buffers.pp_proxy_tensors is not None
                and getattr(self.model_runner.model, "_ax_minimax_pp_eagle3", False)):
            hidden = buffers.pp_proxy_tensors["hidden_states"]
            buffers.pp_proxy_tensors[PROXY_KEY] = hidden.new_zeros((hidden.shape[0], width))
        return buffers

    return alloc


def _checked_forward(native):
    @wraps(native)
    def forward(self, forward_batch, skip_attn_backend_init=None, pp_proxy_tensors=None):
        if getattr(self.model, "_ax_minimax_pp_eagle3", False):
            width = _get_proxy_width(self.model)
            if width:
                # Check before replay copies proxy input. A missing key would
                # otherwise leave stale captured rows from an earlier request.
                _validated_prefix(pp_proxy_tensors, width)
        return native(self, forward_batch, skip_attn_backend_init, pp_proxy_tensors)

    return forward


def install():
    if already_installed(sys.modules[__name__]):
        return
    import sglang
    from sglang.srt.arg_groups import validation_hook
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    from sglang.srt.models import minimax_m2

    if sglang.__version__.split("+")[0] != "1.0.0":
        raise RuntimeError(f"{FEATURE} requires SGLang 1.0.0")
    if not envs.SGLANG_ENABLE_PP_SPEC.get():
        raise ValueError(f"{FEATURE} requires SGLANG_ENABLE_PP_SPEC=1 on both ranks")
    check = rebuild_function(validation_hook, "check_pipeline_parallel_compat", [
        ('cfg.speculative_algorithm.upper() == "EAGLE"',
         '(cfg.speculative_algorithm.upper() == "EAGLE" or _ax_accept_minimax_pp_eagle3(cfg))', 1),
    ], feature=FEATURE)
    forward = rebuild_function(minimax_m2.MiniMaxM2Model, "forward", [
        ("    aux_hidden_states = AuxHiddenStateList()\n",
         "    aux_hidden_states = AuxHiddenStateList()\n"
         "    _ax_prepend_minimax_prefix(aux_hidden_states, pp_proxy_tensors,\n"
         "                               getattr(self, '_ax_eagle3_prefix_width', 0), hidden_states)\n", 1),
        ("        return residual_batch.to_pp(hidden_states, forward_batch)\n",
         "        return _ax_return_minimax_proxy(residual_batch.to_pp(hidden_states, forward_batch),\n"
         "                                        aux_hidden_states, hasattr(self, '_ax_eagle3_prefix_width'), torch.cat)\n", 1),
    ], feature=FEATURE)
    patch_item(check.__globals__, "_ax_accept_minimax_pp_eagle3", lambda cfg: _accept_pp_eagle3(
        cfg, envs.SGLANG_ENABLE_PP_SPEC.get()))
    patch_item(forward.__globals__, "_ax_prepend_minimax_prefix", _prepend_prefix)
    patch_item(forward.__globals__, "_ax_return_minimax_proxy", _return_proxy)
    patch_attribute(validation_hook, "check_pipeline_parallel_compat", check)
    patch_attribute(minimax_m2.MiniMaxM2Model, "forward", forward)
    cls = minimax_m2.MiniMaxM2ForCausalLM
    patch_attribute(cls, "set_eagle3_layers_to_capture", _set_capture(cls.set_eagle3_layers_to_capture))
    patch_attribute(cls, "get_pp_proxy_dspark_hidden_size", _get_proxy_width)
    patch_attribute(cls, "_ax_minimax_pp_eagle3", True)
    patch_attribute(BaseRunner, "_alloc_dummy_decode_buffers", _dummy_buffers(BaseRunner._alloc_dummy_decode_buffers))
    patch_attribute(ModelRunner, "forward", _checked_forward(ModelRunner.forward))
    mark_installed(sys.modules[__name__])
