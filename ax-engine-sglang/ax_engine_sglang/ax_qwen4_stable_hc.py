"""Opt-in Qwen4 target HC without the persistent split-K atomic sum."""

from functools import wraps
import logging
import sys

from .compat import already_installed, installation, mark_installed, patch_attribute, rebuild_function

FEATURE = "AX_QWEN4_STABLE_HC"
MARK = "_ax_qwen4_stable_hc"
_installed = False
logger = logging.getLogger(__name__)


def launch_error(args, capability, is_qwen4):
    if not is_qwen4:
        return f"{FEATURE}=1 requires a Qwen4 MoE target"
    if getattr(args, "device", None) not in (None, "cuda") or capability not in (None, (11, 0), (12, 0)):
        return f"{FEATURE}=1 requires CUDA SM110 or SM120"
    if any(getattr(args, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size")):
        return f"{FEATURE}=1 currently requires TP1, PP1 and DP1"
    return None


def stable_mix(hc_type):
    # Preserve upstream normalization, dtype, alternative mix implementations
    # and the combine tail. Do not intercept the module-global predicate.
    return rebuild_function(hc_type, "mix", [
        ("elif fused_hc_mix_supported(",
         f'elif not getattr(self, "{MARK}", False) and fused_hc_mix_supported(', 1),
    ], feature=FEATURE)


def mark_target(model, model_type, hc_type):
    if type(model) is not model_type:
        raise RuntimeError(f"{FEATURE}=1 requires the native SGLang Qwen4 MoE model")
    text = model.model
    layers = text.layers
    if not layers or len(layers) != text.config.num_hidden_layers:
        raise RuntimeError(f"{FEATURE}=1 could not identify every target decoder layer")
    mixers = [mixer for layer in layers for mixer in (
        getattr(layer, "attn_hyper_connection", None), getattr(layer, "mlp_hyper_connection", None)
    )] + [getattr(text, "hyper_connection_mixer", None)]
    if (len({id(mixer) for mixer in mixers}) != len(mixers)
            or any(type(mixer) is not hc_type or not callable(getattr(mixer, "_mix_compute", None))
                   for mixer in mixers)
            or {id(mixer) for mixer in mixers} != {
                id(module) for module in model.modules() if isinstance(module, hc_type)
            }):
        raise RuntimeError(f"{FEATURE}=1 could not identify all Qwen4 target HC mixers")
    for mixer in mixers:
        setattr(mixer, MARK, True)
    return len(mixers)


def install():
    if already_installed(sys.modules[__name__]):
        return
    try:
        import torch
        from sglang.srt.layers.hyperconnection import GatedResidual
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
    except ImportError as error:
        raise RuntimeError(f"{FEATURE}=1 needs a compatible SGLang Qwen4 build") from error
    if not callable(getattr(ModelRunner, "load_model", None)) or not callable(
        getattr(ModelRunner, "update_model_fields", None)
    ):
        raise RuntimeError(f"{FEATURE}=1 cannot identify model-load and weight-update hooks")
    mix = stable_mix(GatedResidual)
    native_load, native_update = ModelRunner.load_model, ModelRunner.update_model_fields

    def mark(model):
        if GatedResidual.mix is not mix:
            raise RuntimeError(f"{FEATURE}=1 lost the Qwen4 HC mixer patch")
        return mark_target(model, Qwen4ExpForConditionalGeneration, GatedResidual)

    @wraps(native_load)
    def load(runner):
        if runner.is_draft_worker:
            return native_load(runner)
        capability = torch.cuda.get_device_capability(runner.gpu_id) if runner.device == "cuda" else None
        if error := launch_error(runner.server_args, capability, True):
            raise RuntimeError(error)
        if capability is None:
            raise RuntimeError(f"{FEATURE}=1 requires a CUDA worker")
        model_archs = getattr(runner.model_config.hf_config, "architectures", None) or ()
        if set(model_archs).isdisjoint(("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration")):
            raise RuntimeError(f"{FEATURE}=1 requires a Qwen4 MoE target")
        # The pinned Qwen4 load hook precompiles GEMM tactics, not model
        # forwards. ModelRunner captures the actual prefill/decode graphs
        # after load_model returns.
        result = native_load(runner)
        count = mark(runner.model)
        logger.info("%s=1 selected non-atomic HC mix for %d target mixers", FEATURE, count)
        return result

    @wraps(native_update)
    def update(runner, new_model, *args, **kwargs):
        if not runner.is_draft_worker:
            mark(new_model)
        return native_update(runner, new_model, *args, **kwargs)

    with installation():
        patch_attribute(GatedResidual, "mix", mix)
        patch_attribute(ModelRunner, "load_model", load)
        patch_attribute(ModelRunner, "update_model_fields", update)
        mark_installed(sys.modules[__name__])
