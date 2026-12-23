"""Match the FlashInfer AR target distribution in DFlash2 chain verification."""
from functools import wraps

from .ax_eagle_sampling import joint_probs
from .compat import QWEN4_DAY0_SGLANG, patch_attribute


def install():
    import sglang
    import torch
    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.srt.runtime_context import get_exec, get_spec
    from sglang.srt.speculative import dflash_utils, spec_sampling_mask

    day0 = sglang.__version__ == QWEN4_DAY0_SGLANG
    original = dflash_utils.build_speculative_verify_target_probs
    if getattr(original, "_ax_joint_sampling", False):
        return

    consumers = (dflash_utils, dspark_accept, spec_sampling_mask)
    if not day0:
        from sglang.srt.layers.sampling_renorm import request_top_p_renorm
        from sglang.srt.speculative import uno_utils
        from sglang.srt.speculative.dspark_components import dspark_verify

        consumers += (uno_utils, dspark_verify)

    def joint_filter(sampling_info):
        if day0:
            return (sampling_info.need_top_k_sampling and sampling_info.need_top_p_sampling
                    and not sampling_info.need_min_p_sampling)
        facts = sampling_info.facts
        # AR leaves FlashInfer's joint sampler for a seeded batch.
        return (facts.need_top_k and facts.need_top_p and not facts.need_min_p
                and sampling_info.sampling_seeds is None)

    def top_p_renorm(sampling_info):
        renorm = dflash_utils._dflash_top_p_renorm_prob
        if day0:
            return renorm
        # Rows with their own request filter (watermarks) keep the whole nucleus, as in AR.
        return lambda probs, top_ps: request_top_p_renorm(probs, top_ps, sampling_info, renorm)

    @wraps(original)
    def build(*, next_token_logits, sampling_info, draft_token_num, bs, **kwargs):
        # The draft proposal q is left intact. Rejection and support capture both need the same AR
        # target p, including when the target has ties: SGLang's sparse top-k keeps exactly k entries,
        # AR keeps every token tied at the cutoff.
        if (next_token_logits.is_cuda
                and get_spec().speculative_algorithm == "FC1_DFLASH_TREE"
                and get_exec().kernel.sampling_backend == "flashinfer"
                and joint_filter(sampling_info)):
            def repeat(values):
                return torch.repeat_interleave(values, draft_token_num, dim=0)

            probs = torch.softmax(next_token_logits / repeat(sampling_info.temperatures), dim=-1)
            filtered = joint_probs(
                probs, repeat(sampling_info.top_ks), repeat(sampling_info.top_ps),
                dflash_utils._dflash_top_k_renorm_prob, top_p_renorm(sampling_info),
            )
            return filtered.view(bs, draft_token_num, -1).contiguous()
        return original(next_token_logits=next_token_logits, sampling_info=sampling_info,
                        draft_token_num=draft_token_num, bs=bs, **kwargs)

    build._ax_joint_sampling = True
    for module in consumers:
        if module.build_speculative_verify_target_probs is not original:
            raise RuntimeError(f"ax-engine-sglang: unexpected target filter in {module.__name__}")
    for module in consumers:
        patch_attribute(module, "build_speculative_verify_target_probs", build)
