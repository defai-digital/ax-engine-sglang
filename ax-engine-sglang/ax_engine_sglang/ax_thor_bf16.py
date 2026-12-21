"""Use smaller output tiles for measured SM110 batch-invariant BF16 products."""

from functools import wraps
import hashlib
import inspect
import logging
import sys

from .compat import installation, patch_attribute, rebuild_function


FEATURE = "AX_THOR_BF16_TILES"
TENDEM_FEATURE = "AX_TENDEM_BF16_TILES"
_installed = None
_SOURCE = {
    "_matmul_persistent_triton": "807330dad232fda8fc44c44188c28c08a006de74f8e805682af10d1fd2574eaa",
    "_matmul_persistent_configs": "9100f606d3dc965368c0301ef59b5b99e6b32d50a1544f95109e27bf2bb6e773",
    "matmul_kernel_persistent": "0305d4216b3ecb5bb735f939c11ca446cef5e03ad1b407cedb133b183a87b8cc",
    "_compute_pid": "e6a9961d7ca791bb62db633d1534c145527bbb5c9f5a9ad3fcdbbe2c99734c43",
}


def qwen4_tiles(m, n, k):
    """Return (tile M, tile N, warps) or keep SGLang's launch."""
    if not 1 <= m <= 64:
        return None
    if n == 256 and k in (2048, 8192):
        # The 128-column default dispatches just two blocks to 20 SMs.
        if m <= 16:
            return 16, 32, 2
        return (32, 16, 2) if m <= 32 else (64, 32, 4)
    if n in (512, 640) and k == 2048:
        return (32, 64, 2) if m <= 32 else (64, 64, 4)
    if ((n, k) in ((1024, 2048), (8192, 256)) or
            (n == 2048 and k in (512, 2048, 4096, 6144))):
        return (32, 128, 4) if m <= 32 else (64, 128, 4)
    return None


def tendem_tiles(m, n, k):
    """Tendem 27B and its mixed NVFP4 draft on the 32-node tree route."""
    if k != 5120 or not 1 <= m <= 256:
        return None
    if n == 96:
        # The 48 GDN layers use just one block for up to 128 rows.
        return (16, 32, 2) if m <= 64 else (64, 32, 4)
    if n == 256 and m <= 128:
        return (32, 32, 2) if m <= 64 else (64, 32, 4)
    if n == 1280 and m <= 64:
        return 32, 128, 4
    return None


def _choose_config(tiles, device, dtype, feature=FEATURE):
    announced = False

    def choose(configs, a, b, out_dtype, bias):
        nonlocal announced
        if (bias is not None or a.dtype != dtype or b.dtype != dtype or out_dtype != dtype
                or a.device != device or b.device != device):
            return configs
        m, k = a.shape
        selected = tiles(m, b.shape[1], k)
        if (selected is None or a.stride() != (k, 1) or b.stride() != (1, k)
                or a.data_ptr() % 16 or b.data_ptr() % 16):
            return configs
        bm, bn, warps = selected
        if not announced:
            logging.getLogger(__name__).info("%s selected %s on %s", feature, tiles.__name__, device)
            announced = True
        # Leave K, accumulator order, bias handling and the grid calculation
        # with the installed kernel. Never change a shared launch dictionary.
        return {**configs, dtype: dict(configs[dtype], BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, num_warps=warps)}

    return choose


def _check_backend(ops, feature=FEATURE):
    if getattr(ops, "_ENABLE_MM_DEEPGEMM", True) or getattr(ops, "_ENABLE_MM_FALLBACK_VARIANT", True):
        raise RuntimeError(f"{feature} requires SGLang's batch-invariant Triton matmul")
    for name, expected in _SOURCE.items():
        obj = getattr(ops, name, None)
        try:
            source = inspect.getsource(getattr(obj, "fn", obj))
        except (TypeError, OSError) as exc:
            raise RuntimeError(f"{feature} cannot inspect {name}") from exc
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise RuntimeError(f"{feature} requires the tested SGLang implementation of {name}")


def _install_backend(ops, device, *, tendem=False):
    feature = TENDEM_FEATURE if tendem else FEATURE
    installed = getattr(ops, "_ax_thor_tiles_installed", None)
    if installed is not None:
        if installed != (feature, device):
            raise RuntimeError(f"{feature} cannot switch BF16 tile policies or devices in a worker")
        return
    _check_backend(ops, feature)
    replacement = rebuild_function(ops, "_matmul_persistent_triton", [
        ("configs = _matmul_persistent_configs()",
         "configs = _ax_thor_configs(_matmul_persistent_configs(), a, b, out_dtype, bias)", 1),
    ], feature=feature)
    tiles = tendem_tiles if tendem else qwen4_tiles
    with installation():
        patch_attribute(ops, "_ax_thor_configs", _choose_config(tiles, device, ops.torch.bfloat16, feature))
        patch_attribute(ops, "_matmul_persistent_triton", replacement)
        patch_attribute(ops, "_ax_thor_tiles_installed", (feature, device))


def install(*, tendem=False):
    feature = TENDEM_FEATURE if tendem else FEATURE
    if _installed:
        if _installed != feature:
            raise RuntimeError(f"{feature} cannot switch BF16 tile policies in a worker")
        return
    import torch
    import triton
    from sglang.srt.model_executor.model_runner import ModelRunner

    if torch.__version__ != "2.14.1+cu130" or triton.__version__ != "3.8.0":
        raise RuntimeError(f"{feature} requires PyTorch 2.14.1+cu130 and Triton 3.8.0")
    load_model = ModelRunner.load_model

    @wraps(load_model)
    def load(runner):
        if getattr(runner.server_args, "_ax_bf16_tiles", None) != feature:
            raise RuntimeError(f"{feature} requires the matching AX launch resolution before loading weights")
        if runner.device != "cuda" or not runner.server_args.enable_deterministic_inference:
            raise RuntimeError(f"{feature} requires deterministic CUDA inference")
        if tendem and not runner.server_args.disable_radix_cache:
            raise RuntimeError(f"{feature} requires --disable-radix-cache")
        device = torch.device("cuda", runner.gpu_id)
        gpu = torch.cuda.get_device_properties(device)
        if (gpu.major, gpu.minor, gpu.multi_processor_count) != (11, 0, 20):
            raise RuntimeError(f"{feature} requires a 20-SM Jetson Thor")
        # Import only after the worker has inherited the resolved DeepGEMM
        # setting. Check the exact implementation before loading weights.
        from sglang.srt.batch_invariant_ops import batch_invariant_ops
        with installation():
            _install_backend(batch_invariant_ops, device, tendem=tendem)
            return load_model(runner)

    with installation():
        patch_attribute(ModelRunner, "load_model", load)
        patch_attribute(sys.modules[__name__], "_installed", feature)
