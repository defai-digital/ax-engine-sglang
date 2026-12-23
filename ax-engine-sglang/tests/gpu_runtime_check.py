"""Run after installing the plugin on a CUDA host; no model weights required.

    AX_QSA_RING=16 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1 \
    FC1_TREE_N=16 FC1_DRAFT_BLOCK=16 AX_CHAIN_WIDTH=8 AX_SSM_POSITIONS=8 \
    AX_GDN_CHAIN_REPLAY=1 AX_LATTICE=1 AX_BTREE=4 \
    python ax-engine-sglang/tests/gpu_runtime_check.py
"""
import os
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from ax_engine_sglang.plugin import register
from ax_engine_sglang.config import get_config
from ax_engine_sglang.runtime import activate_worker


class GpuRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ax_engine_sglang import plugin
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
        original_verify, original_capture = TritonGDNKernel.target_verify, DecodeCudaGraphRunner.capture
        original_packed_decode = TritonGDNKernel.supports_packed_decode
        install_hooks = plugin._install_tree_hooks
        def fail_after_hooks(config):
            install_hooks(config)
            raise RuntimeError("injected late startup failure")
        with patch.object(plugin, "_install_tree_hooks", side_effect=fail_after_hooks):
            try:
                register()
            except RuntimeError as error:
                if str(error) != "injected late startup failure":
                    raise
            else:
                raise AssertionError("startup failure was not injected")
        assert TritonGDNKernel.target_verify is original_verify
        assert DecodeCudaGraphRunner.capture is original_capture
        assert TritonGDNKernel.supports_packed_decode == original_packed_decode
        assert "fc1_dflash_worker" not in sys.modules
        assert not sys.modules["ax_state_cap"]._installed
        assert not plugin._registered and not plugin._tree_installed
        register()
        if plugin.get_config().gdn_unpacked_decode:
            assert TritonGDNKernel.supports_packed_decode is False

    @unittest.skipUnless(os.environ.get("AX_GDN_CHAIN_REPLAY") == "1", "needs AX_GDN_CHAIN_REPLAY=1")
    def test_raw_gdn_fold_ring_uses_physical_slot_capacity(self):
        from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
        from sglang.srt.mem_cache.memory_pool import MambaPool

        params = Mamba2CacheParams(layers=[0], shape=Mamba2StateShape.create(
            tp_world_size=1, intermediate_size=1, n_groups=1, num_heads=1,
            head_dim=1, state_size=1, conv_kernel=2,
        ))
        runtime = SimpleNamespace(get_spec=lambda: SimpleNamespace(speculative_algorithm="FC1_DFLASH_TREE"))
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime}):
            pool = MambaPool(
                size=2, spec_state_size=1, cache_params=params, mamba_layer_ids=[0], device="cuda",
                speculative_num_draft_tokens=8, speculative_eagle_topk=1,
                enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16,
                allocate_intermediate_ssm=False,
            )
        self.assertTrue(pool.replayssm_spec_fold)
        self.assertFalse(pool.replayssm_request_ring)
        self.assertEqual(pool.mamba_cache.replayssm_rawv.shape[1], 3)
        self.assertEqual(pool.mamba_cache.replayssm_rawv.shape[-2], 8)
        self.assertEqual(pool.mamba_cache.replayssm_rawk.shape[1], 3)
        self.assertEqual(pool.mamba_cache.replayssm_beta.shape[1], 3)
        pool.mamba_cache.replayssm_rawv[0, 2].fill_(0.25)
        pool.mamba_cache.replayssm_rawk[0, 2].fill_(0.5)
        pool.mamba_cache.replayssm_beta[0, 2].fill_(0.75)
        torch.cuda.synchronize()
        self.assertEqual(float(pool.mamba_cache.replayssm_rawv[0, 2, 0, 0, 0]), 0.25)
        self.assertEqual(float(pool.mamba_cache.replayssm_rawk[0, 2, 0, 0, 0]), 0.5)
        self.assertEqual(float(pool.mamba_cache.replayssm_beta[0, 2, 0, 0]), 0.75)

    def test_real_hooks_are_idempotent(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
        original = TritonGDNKernel.target_verify
        register()
        self.assertIs(TritonGDNKernel.target_verify, original)

    def test_fused_buffers_and_round_decisions_belong_to_worker(self):
        import ax_chain
        import fc1_fused
        def worker():
            backend = SimpleNamespace(topk=2)
            return SimpleNamespace(block_size=16, target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(attn_backend=backend)))
        first, second = worker(), worker()
        ax_chain.begin_round(first)
        first_context = fc1_fused.ensure_context()
        first_context.keys.fill_(7)
        batch = SimpleNamespace(reqs=[SimpleNamespace()], has_grammar=False,
                                return_logprob=False, sampling_info=None)
        self.assertEqual(ax_chain.choose(first, batch, draft_features_ready=True), "tree")
        first._ax_runtime.host_kv_len = 123
        ax_chain.begin_round(second)
        second_context = fc1_fused.ensure_context()
        self.assertNotEqual(first_context.keys.data_ptr(), second_context.keys.data_ptr())
        batch.reqs.append(SimpleNamespace())
        # A two-request greedy batch is tree-eligible on the Thor profile.
        # Force the chain using a batch above the configured tree capacity.
        capacity = get_config().btree
        if capacity >= 2:
            self.assertEqual(ax_chain.choose(second, batch, draft_features_ready=True), "btree")
            ax_chain.begin_round(second)
            batch.reqs.extend(SimpleNamespace() for _ in range(capacity - 1))
        second._ax_runtime.host_kv_len = 456
        self.assertEqual(ax_chain.choose(second, batch, draft_features_ready=True), "chain")
        self.assertIsNone(second._ax_runtime.host_kv_len)
        activate_worker(first)
        self.assertIs(fc1_fused.context(), first_context)
        self.assertEqual(first._ax_runtime.host_kv_len, 123)
        self.assertEqual(first._ax_runtime.kind, "tree")
        self.assertTrue(bool((first_context.keys == 7).all()))

    def test_a_draft_graph_miss_uses_chain_verification(self):
        import ax_chain

        backend = SimpleNamespace(topk=2)
        worker = SimpleNamespace(block_size=16, target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend)))
        batch = SimpleNamespace(reqs=[SimpleNamespace()], has_grammar=False,
                                return_logprob=False, sampling_info=None)
        ax_chain.begin_round(worker)
        self.assertEqual(ax_chain.choose(worker, batch, draft_features_ready=True), "tree")
        worker._ax_tree_round = (id(batch), True)
        worker._ax_runtime.host_kv_len = 123
        self.assertEqual(ax_chain.choose(worker, batch, draft_features_ready=False), "chain")
        self.assertIsNone(worker._ax_runtime.host_kv_len)
        self.assertEqual(backend.topk, 1)

    def test_grammar_keeps_the_chain_verify(self):
        import ax_chain

        backend = SimpleNamespace(topk=2)
        worker = SimpleNamespace(block_size=16, target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=backend)))
        batch = SimpleNamespace(reqs=[SimpleNamespace()], has_grammar=True,
                                return_logprob=False, sampling_info=None)
        ax_chain.begin_round(worker)
        self.assertEqual(ax_chain.choose(worker, batch, draft_features_ready=True), "chain")
        self.assertEqual(backend.topk, 1)

    def test_published_lengths_replace_old_requests_in_the_same_slots(self):
        import ax_btree
        import ax_fast
        import fc1_branch64
        from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.managers import overlap_utils
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        device = torch.device("cuda", torch.cuda.current_device())
        pool = SimpleNamespace(req_to_token=torch.empty(8, 256, dtype=torch.int32, device=device))
        algo = SpeculativeAlgorithm.from_string("FC1_DFLASH_TREE")
        full = Mock(spec=TritonAttnBackend)
        full.verify_mask = SimpleNamespace(mode=TreeMaskMode.FULL_MASK, is_read=True, fits=lambda n: n <= 2,
                                           buffer=torch.empty(8192, dtype=torch.bool, device=device))
        ids = SimpleNamespace(plan_uniform_extend=lambda **kwargs: kwargs)
        runner = SimpleNamespace(runner_ids=ids, attn_backend=SimpleNamespace(full_attn_backend=full))
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
        activate_worker(worker)
        indices = torch.tensor([5, 2], device=device)
        info = SimpleNamespace(future_indices=indices)
        batch = SimpleNamespace(spec_info=info, req_pool_indices=indices,
                                req_pool_indices_cpu=indices.cpu())
        anc = torch.eye(16, device=device).expand(2, -1, -1).clone()
        # Use v1's publish and gather on the exact same index tensor, including
        # a new short request in the slot previously occupied by a long one.
        for cpu in (True, False):
            with patch.object(overlap_utils, "spec_relay_bypass_enabled", return_value=False):
                relay = overlap_utils.FutureMap(device, algo, pool, needs_cpu_seq_lens=cpu)
            runner.attn_backend.needs_cpu_seq_lens = cpu
            for lengths in ([173, 3], [2, 108], [18, 4]):
                relay.publish(indices, torch.tensor(lengths, device=device))
                relay.resolve_seq_lens_cpu(batch, stream_ordered=not cpu)
                host = batch.seq_lens_cpu
                self.assertEqual(batch.seq_lens.tolist(), lengths)
                info.nxt_kv_lens_cpu = torch.tensor(lengths, dtype=torch.int32) + 32
                with patch.object(ax_fast, "ENABLED", True), patch.object(ax_fast, "CHECK", False), \
                        patch.object(fc1_branch64, "get_schedule",
                                     return_value=SimpleNamespace(launches_before_result=True)), \
                        fc1_branch64._tree_plan(worker, batch, batch.seq_lens, 16) as (plan, bound, checked):
                    self.assertIsNone(checked)
                    self.assertIs(plan["seq_lens"], batch.seq_lens)
                    self.assertIs(plan["seq_lens_cpu"], bound)
                    self.assertIs(bound, host if cpu else info.nxt_kv_lens_cpu)
                    if cpu:
                        self.assertEqual(host.tolist(), lengths)
                    else:
                        self.assertIsNone(batch.seq_lens_cpu)
                    mask = ax_btree.tree_mask(full.verify_mask.buffer, batch.seq_lens, anc, bound)
                    ref = ax_btree.tree_mask_reference(torch.tensor(lengths), anc)
                    self.assertTrue(torch.equal(mask[:ref.numel()], ref))
                self.assertIs(batch.seq_lens_cpu, host)

    def test_shorter_chain_keeps_the_proposal_rows_for_the_verified_tokens(self):
        import ax_chain

        translator = SimpleNamespace(plan=lambda **kwargs: kwargs)
        worker = SimpleNamespace(block_size=16, target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(runner_ids=translator)))
        ax_chain.begin_round(worker)
        worker._ax_round_width = 8
        tokens = torch.arange(32, device="cuda").view(2, 16)
        candidate_ids = torch.stack((tokens[:, 1:], tokens[:, 1:] + 32), dim=-1)
        probabilities = torch.rand_like(candidate_ids, dtype=torch.float32)
        worker._selector_sample = candidate_ids, probabilities
        batch = SimpleNamespace(spec_info=None, req_pool_indices=None, seq_lens_cpu=torch.zeros(2))
        narrowed = ax_chain.narrow(worker, batch, tokens, tokens.flatten(), tokens, None, None, 16)
        self.assertEqual(narrowed[-1], 8)
        torch.testing.assert_close(narrowed[0], tokens[:, :8])
        torch.testing.assert_close(worker._selector_sample[0], candidate_ids[:, :7])
        torch.testing.assert_close(worker._selector_sample[1], probabilities[:, :7])

    def test_qsa_ring_preserves_all_completed_groups_across_wrap(self):
        import ax_qsa
        self.assertEqual(ax_qsa.RING, 16)
        ratio, request = 4, 2
        for start in range(16, 32):
            for window in range(1, ax_qsa.max_window(ratio) + 1):
                positions = torch.arange(start, start + window, device="cuda")
                slots = ax_qsa.build_pending_ring_slots(
                    token_to_batch_idx=torch.zeros(window, device="cuda", dtype=torch.int64),
                    req_pool_indices=torch.tensor([request], device="cuda"),
                    sequence_lengths=torch.tensor([start + window], device="cuda"),
                    logical_positions=positions, compress_ratio=ratio, is_extend=False)
                ring = {request * 16 + p % 16: p for p in range(start - start % ratio, start)}
                ring.update(zip(slots.tolist(), positions.tolist()))
                ends = [p for p in range(start, start + window) if p % ratio == ratio - 1]
                if not ends:
                    continue
                ends_tensor = torch.tensor(ends, device="cuda")
                members = ax_qsa.build_group_ring_slots(
                    req_pool_indices=torch.tensor([request], device="cuda"),
                    group_end_positions=ends_tensor,
                    sequence_ids=torch.zeros(len(ends), device="cuda", dtype=torch.int64),
                    compress_ratio=ratio)
                for end, group in zip(ends, members.tolist()):
                    self.assertEqual([ring[s] for s in group], list(range(end - 3, end + 1)))

    def test_worker_reuses_the_buffers_bound_to_an_earlier_cuda_graph(self):
        import fc1_fused
        runner = SimpleNamespace()
        activate_worker(runner)
        captured = fc1_fused.ensure_context()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured.keys.fill_(5)
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
        activate_worker(worker)
        self.assertIs(fc1_fused.context(), captured)
        fc1_fused.context().keys.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(bool((fc1_fused.context().keys == 5).all()))


if __name__ == "__main__":
    unittest.main()
