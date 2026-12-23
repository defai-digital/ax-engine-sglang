"""Check DFlash2 verifier support against the real FlashInfer AR sampler."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flashinfer.sampling import top_k_top_p_sampling_from_probs
from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt import runtime_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dflash_utils, spec_sampling_mask, uno_utils
from sglang.srt.speculative.dspark_components import dspark_verify
import torch

from ax_engine_sglang.ax_dflash_sampling import install


class DFlashSamplingTests(unittest.TestCase):
    def test_target_policy_and_runtime_aliases(self):
        device = "cuda"
        runtime_context.publish(ServerArgs(model_path="dummy", device=device, sampling_backend="flashinfer"),
                                role="scheduler")
        probs = torch.tensor([[0.4, 0.27, 0.18, 0.15],
                              [0.42, 0.23, 0.23, 0.12]], device=device)
        info = SamplingBatchInfo(
            vocab_size=probs.shape[1],
            temperatures=torch.tensor([[0.8], [1.2]], device=device),
            top_ks=torch.tensor([2, 2], dtype=torch.int32, device=device),
            top_ps=torch.tensor([0.55, 0.85], device=device),
            facts=SamplingFacts(need_top_k=True, need_top_p=True),
        )
        logits = (probs.log() * info.temperatures).repeat_interleave(2, dim=0)
        inputs = dict(next_token_logits=logits, sampling_info=info, draft_token_num=2, bs=2)
        original = dflash_utils.build_speculative_verify_target_probs
        stock = original(**inputs, max_top_k=2)
        self.assertEqual(stock[1, 0].count_nonzero().item(), 2)

        spec = SimpleNamespace(speculative_algorithm="FC1_DFLASH_TREE")
        with patch.object(runtime_context, "get_spec", return_value=spec):
            install()
        build = dflash_utils.build_speculative_verify_target_probs
        self.assertIsNot(build, original)
        for module in (dflash_utils, dspark_accept, spec_sampling_mask, dspark_verify, uno_utils):
            self.assertIs(module.build_speculative_verify_target_probs, build)

        expected = probs.clone()
        expected[0, 2:] = 0
        expected[1, 3:] = 0
        expected /= expected.sum(dim=-1, keepdim=True)
        actual = build(**inputs, max_top_k=2)
        torch.testing.assert_close(actual, expected[:, None].expand(-1, 2, -1))

        info.request_filtered_rows = torch.tensor([1], device=device)
        info.top_ps.fill_(0.55)
        actual = build(**inputs, max_top_k=2)
        torch.testing.assert_close(actual, expected[:, None].expand(-1, 2, -1))
        spec.speculative_algorithm = "DFLASH"
        torch.testing.assert_close(build(**inputs, max_top_k=2), original(**inputs, max_top_k=2))

        draws_per_row = 40000
        draws = top_k_top_p_sampling_from_probs(
            probs.repeat_interleave(draws_per_row, dim=0),
            info.top_ks.repeat_interleave(draws_per_row),
            torch.tensor([0.55, 0.85], device=device).repeat_interleave(draws_per_row),
            filter_apply_order="joint", seed=3827,
        ).view(2, draws_per_row)
        frequency = torch.stack([row.long().bincount(minlength=4) for row in draws])
        self.assertEqual(int(frequency[expected == 0].sum()), 0)
        torch.testing.assert_close(frequency.float() / draws_per_row, expected, atol=0.015, rtol=0)


if __name__ == "__main__":
    unittest.main()
