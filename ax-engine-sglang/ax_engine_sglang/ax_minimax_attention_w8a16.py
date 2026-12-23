"""Optional small-row MiniMax projections using signed INT8 weights and BF16 input."""

from functools import lru_cache, wraps
import logging
import sys

from .compat import SGLANG_RELEASE, already_installed, mark_installed, patch_attribute


FEATURE = "AX_MINIMAX_ATTN_W8A16"
GROUP_SIZE = 64
MAX_ROWS = 8
PROJECTION_SHAPES = ((8192, 3072), (3072, 6144))
ONLINE_UPDATE_ERROR = (
    f"Online weight updates are incompatible with {FEATURE}=1. "
    "Restart to rebuild the packed attention weights, or disable the option."
)
logger = logging.getLogger(__name__)
_installed = False


def pack_attention_weight(weight, group_size=GROUP_SIZE):
    """Pack symmetric INT8 groups and BF16 scales for the native Marlin kernel."""
    import torch
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
    from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales

    n, k = weight.shape
    group = k if group_size == -1 else group_size
    blocks = weight.view(n, k // group, group).float()
    scales = (blocks.abs().amax(dim=-1) / 127).clamp_min(1e-12).to(torch.bfloat16)
    values = (blocks / scales.float().unsqueeze(2)).round().clamp(-127, 127).to(torch.int16) + 128
    values = values.reshape(n, k).T.contiguous().view(k // 4, 4, n).to(torch.int32)
    word = values[:, 0] | (values[:, 1] << 8) | (values[:, 2] << 16) | (values[:, 3] << 24)
    repacked = gptq_marlin_repack(
        b_q_weight=word, perm=torch.empty(0, dtype=torch.int32, device=weight.device),
        size_k=k, size_n=n, num_bits=8,
    )
    return repacked, marlin_permute_scales(scales.T.contiguous(), k, n, group_size), n, k


def apply_attention_weight(x, packed, workspace, scalar_type):
    from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm

    weight, scales, n, k = packed
    return gptq_marlin_gemm(
        a=x.contiguous(), c=None, b_q_weight=weight, b_scales=scales, global_scale=None,
        b_zeros=None, g_idx=None, perm=None, workspace=workspace, b_q_type=scalar_type,
        size_m=x.shape[0], size_n=n, size_k=k, use_atomic_add=False, use_fp32_reduce=True,
    )


def _eligible(config, parallel, algorithm, is_nvfp4):
    signature = tuple(getattr(config, key, None) for key in (
        "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "num_local_experts", "vocab_size",
    ))
    return (is_nvfp4 and signature == ("minimax_m2", 3072, 62, 48, 8, 256, 200064)
            and (parallel.tp_size, parallel.pp_size, parallel.attn_tp_size) == (1, 2, 1)
            and not parallel.attn_dp_enabled and parallel.attn_cp_size == 1
            and algorithm in (None, "NONE"))


def _fits_input(x, packed, dtype):
    return (packed is not None and x.is_cuda and x.ndim == 2 and x.dtype == dtype
            and 0 < x.shape[0] <= MAX_ROWS and x.shape[1] == packed[3]
            and x.device == packed[0].device)


@lru_cache(maxsize=None)
def _report_fallback(reason):
    logger.warning("%s inactive for %s", FEATURE, reason)


@lru_cache(maxsize=1)
def _report_enabled():
    logger.info("%s enabled for group-%d attention projections with up to %d rows",
                FEATURE, GROUP_SIZE, MAX_ROWS)


def install():
    if already_installed(sys.modules[__name__]):
        return
    import sglang
    import torch
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.layers.quantization.utils import get_scalar_types
    from sglang.srt.models.minimax_m2 import MiniMaxM2Attention
    from sglang.srt.runtime_context import get_parallel, get_spec

    if sglang.__version__.split("+")[0] != SGLANG_RELEASE:
        raise RuntimeError(f"{FEATURE} requires SGLang {SGLANG_RELEASE}")
    _, scalar_types = get_scalar_types()

    class AttentionW8A16Method(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer):
            super().process_weights_after_loading(layer)
            self.packed = self.workspace = None
            weight = layer.weight
            if (not weight.is_cuda or weight.dtype != torch.bfloat16
                    or tuple(weight.shape) not in PROJECTION_SHAPES
                    or torch.cuda.get_device_capability(weight.device) != (11, 0)):
                _report_fallback("a projection without the supported Thor BF16 layout")
                return
            with torch.no_grad():
                self.packed = pack_attention_weight(weight)
                self.workspace = marlin_make_workspace(weight.device)

        def apply(self, layer, x, bias=None):
            packed = getattr(self, "packed", None)
            if bias is None and _fits_input(x, packed, torch.bfloat16):
                _report_enabled()
                return apply_attention_weight(x, packed, self.workspace, scalar_types.uint8b128)
            return super().apply(layer, x, bias)

    native = MiniMaxM2Attention.__init__

    @wraps(native)
    def initialize(self, config, layer_id=0, quant_config=None, prefix=""):
        native(self, config, layer_id, quant_config, prefix)
        is_nvfp4 = (isinstance(quant_config, ModelOptFp4Config)
                    and quant_config.is_checkpoint_nvfp4_serialized)
        if not _eligible(config, get_parallel(), get_spec().speculative_algorithm, is_nvfp4):
            _report_fallback("a profile other than MiniMax M2.7 NVFP4 AR with PP2/TP1")
            return
        # SGLang checks this before online writes. Set it at construction on
        # every rank, independent of per-shard weights or CUDA graph capture.
        self._derived_weight_cache_error = ONLINE_UPDATE_ERROR
        projections = (self.qkv_proj, self.o_proj)
        if not all(type(projection.quant_method) is UnquantizedLinearMethod for projection in projections):
            _report_fallback("attention projections that are already quantized")
            return
        for projection in projections:
            projection.quant_method = AttentionW8A16Method()

    patch_attribute(MiniMaxM2Attention, "__init__", initialize)
    mark_installed(sys.modules[__name__])
