"""Give greedy rows the same tie rule in a mixed DFlash2 selector batch."""

from functools import wraps
from inspect import signature
import logging
import sys

from .compat import QWEN4_DAY0_SGLANG, already_installed, installation, mark_installed, patch_attribute

_installed = False


def wrap_selector(original, *, day0=False):
    import torch
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy, SelectMixedAccept

    params = signature(original).parameters
    if (tuple(params) != ("self", "candidates", "next_token_logits", "candidate_ids", "q_rows",
                          "sampling_info", "draft_input", "cutoff_verify_lens")
            or any(p.kind != p.KEYWORD_ONLY for name, p in params.items() if name != "self")
            or params["cutoff_verify_lens"].default is not None):
        raise RuntimeError("Unexpected DFlash2 selector signature for AX_DFLASH_MIXED_GREEDY")

    announced = False

    @wraps(original)
    def accept(worker, *, candidates, next_token_logits, sampling_info, **kwargs):
        nonlocal announced
        if day0:
            mixed = sampling_info.is_any_greedy and not sampling_info.is_all_greedy
        else:
            mixed = sampling_info.facts.any_greedy and not sampling_info.facts.all_greedy
        if mixed:
            # Only inspect metadata here. A device reduction on the current
            # top-k values would serialize every step on the host.
            top_ks = sampling_info.top_ks
            if (candidates.ndim != 2 or candidates.shape[1] not in (4, 8)
                    or candidates.dtype not in (torch.int32, torch.int64)
                    or next_token_logits.ndim != 2 or next_token_logits.shape[0] != candidates.numel()
                    or not next_token_logits.shape[1] or not next_token_logits.is_floating_point()
                    or top_ks.shape != (candidates.shape[0],) or top_ks.dtype != torch.int32
                    or top_ks.device != candidates.device or next_token_logits.device != candidates.device):
                raise RuntimeError("Unexpected DFlash2 selector inputs for AX_DFLASH_MIXED_GREEDY")
        # Preserve the original random draws and the finally block that
        # clears the worker's sparse writes into the dense proposal buffer.
        sampled = original(worker, candidates=candidates, next_token_logits=next_token_logits,
                           sampling_info=sampling_info, **kwargs)
        if not mixed:
            return sampled

        # Radix top-k can break equal-maximum ties differently from the
        # all-greedy path. Use its argmax on the same processed logits.
        bs, width = candidates.shape
        if (len(sampled) != 3
                or any(t.shape != (bs,) or t.device != candidates.device or t.dtype != dtype
                       for t, dtype in zip(sampled, (torch.int32, torch.int64, torch.int32)))):
            raise RuntimeError("Unexpected DFlash2 selector tensors for AX_DFLASH_MIXED_GREEDY")
        mask = (sampling_info.top_ks <= 1).view(-1)
        length, bonus, trim = AcceptGreedy.execute(
            candidates=candidates, target_logits=None, target_predict=torch.argmax(next_token_logits, dim=-1),
            verify_num_draft_tokens=width,
            cutoff_verify_lens=kwargs.get("cutoff_verify_lens"),
        )
        selected = SelectMixedAccept.execute(
            greedy_mask=mask, greedy_len=length, greedy_bonus=bonus, greedy_trim=trim,
            sampling_len=sampled[0], sampling_bonus=sampled[1], sampling_trim=sampled[2],
        )
        if not announced:
            logging.getLogger(__name__).info("AX_DFLASH_MIXED_GREEDY selected greedy rows at width %d", width)
            announced = True
        return selected.correct_len, selected.bonus, selected.cap_trim_lens

    return accept


def _sparse_eligible(original):
    @wraps(original)
    def eligible(self, *, verify, max_top_k, shard_width):
        facts = verify.batch.sampling_info.facts
        # Sparse verify bypasses the dense selector hook and has no full logits for argmax.
        if facts.any_greedy and not facts.all_greedy:
            return False
        return original(self, verify=verify, max_top_k=max_top_k, shard_width=shard_width)

    return eligible


def install():
    if already_installed(sys.modules[__name__]):
        return
    import sglang
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    day0 = sglang.__version__ == QWEN4_DAY0_SGLANG
    with installation():
        patch_attribute(DFlashWorkerV2, "_selector_sampling_accept",
                        wrap_selector(DFlashWorkerV2._selector_sampling_accept, day0=day0))
        if not day0:
            from sglang.srt.speculative.dflash_sparse_verify import DFlashSparseVerify

            patch_attribute(DFlashSparseVerify, "eligible", _sparse_eligible(DFlashSparseVerify.eligible))
        mark_installed(sys.modules[__name__])
