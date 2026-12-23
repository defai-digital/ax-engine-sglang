"""Chain verify attention: launch the kernel that joins prefix and draft on four warps (AX_VERIFY_COMBINE).

SGLang verifies a DFlash chain with two Triton kernels: a split-KV pass over the shared prefix, and one program
per request and head that joins the prefix parts with the draft tokens' own attention (_verify_combine_stage2).
The second runs one warp per program, which unrolls every draft token: 113 KiB of machine code for eight draft
tokens and 497 KiB for sixteen. In a server other kernels run between its launches, so each launch also loads
that code again. On four warps the same source is 54 KiB and 128 KiB.

Only the split of the work over threads changes. The sums run in another order, so outputs can differ in the last
bits, as they do between any two launch shapes of this kernel.
"""
import sys

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_VERIFY_COMBINE"
WARPS = 4
MEASURED_TOKENS = (4, 8, 16)   # L_EXT: draft tokens per request, rounded up to a power of two
_installed = False


class CombineKernel:
    """Stands in for _verify_combine_stage2: launches of a measured length run on WARPS warps."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            if kwargs.get("L_EXT") in MEASURED_TOKENS:
                kwargs = {**kwargs, "num_warps": WARPS}
            return launch(*args, **kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self.kernel, name)


def install():
    if already_installed(sys.modules[__name__]):
        return
    import torch
    from sglang.kernels.ops.attention import verify_splitkv

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError(f"{FEATURE} is measured on SM100 only")
    patch_attribute(verify_splitkv, "_verify_combine_stage2", CombineKernel(verify_splitkv._verify_combine_stage2))
    mark_installed(sys.modules[__name__])
    print(f"ax-engine-sglang: chain verify attention joins prefix and draft on {WARPS} warps ({FEATURE}=1)", flush=True)
