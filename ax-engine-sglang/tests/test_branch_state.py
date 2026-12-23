import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / "ax_engine_sglang")]

try:
    import torch
except ModuleNotFoundError:
    torch = None


class VerifyInput:
    def __init__(self, **values):
        self.__dict__.update(values)


class TritonBackend:
    needs_cpu_seq_lens = False

    def __init__(self, capacity=512):
        self.verify_mask = SimpleNamespace(buffer=torch.empty(capacity, dtype=torch.uint8), mode="full",
                                           is_read=True, fits=lambda bs: bs <= 8)


@unittest.skipIf(torch is None, "needs torch")
class VerifyStateTests(unittest.TestCase):
    def setUp(self):
        self.modules = {name: ModuleType(name) for name in (
            "sglang.srt.speculative.eagle_info",
            "sglang.srt.speculative.eagle_worker_common",
            "sglang.srt.model_executor.forward_batch_info",
            "sglang.srt.runtime_context",
            "sglang.kernels.ops.speculative.spec_tree",
            "sglang.srt.mem_cache.kv.alloc.id_space",
            "sglang.srt.layers.attention.triton_backend",
            "ax_btree", "ax_chain", "ax_lattice", "fc1_builder", "fc1_fused", "fc1_plan", "ax_fast",
        )}
        self.modules["sglang.srt.speculative.eagle_info"].EagleVerifyInput = VerifyInput
        self.modules["sglang.srt.layers.attention.triton_backend"].TritonAttnBackend = TritonBackend
        self.modules["sglang.srt.speculative.eagle_worker_common"].run_eagle_verify = Mock()
        self.modules["sglang.srt.speculative.eagle_worker_common"].STOCK_SPECULATIVE_RUNTIME_HOOKS = "stock-hooks"
        self.modules["sglang.srt.model_executor.forward_batch_info"].CaptureHiddenMode = SimpleNamespace(FULL="full")
        self.schedule = SimpleNamespace(launches_before_result=False)
        self.modules["sglang.srt.runtime_context"].get_schedule = lambda: self.schedule
        self.modules["sglang.srt.mem_cache.kv.alloc.id_space"].IdSpaceKind = SimpleNamespace(
            FULL="full", SLIDING_WINDOW="sliding")
        self.modules["sglang.kernels.ops.speculative.spec_tree"].TreeMaskMode = SimpleNamespace(FULL_MASK="full")
        self.modules["ax_btree"].mask_buffer = lambda *args: torch.zeros(1, dtype=torch.bool)
        self.modules["ax_btree"].tree_mask = lambda *args: torch.zeros(1, dtype=torch.bool)
        self.modules["fc1_fused"].KMAX = 0
        self.modules["fc1_builder"].Builder = object
        self.modules["ax_lattice"].enabled = lambda: True
        self.modules["ax_fast"].mode = lambda batch: "dedupe"
        self.modules["ax_fast"].ENABLED = True
        self.modules["ax_fast"].CHECK = False
        self.modules["ax_fast"].FORCE_SYNC = False
        self.enterContext(patch.dict(sys.modules, self.modules))
        # The module reads FC1_* and AX_* switches when it is loaded; a GPU host's shell may carry them.
        import os
        self.enterContext(patch.dict(os.environ, {name: value for name, value in os.environ.items()
                                                  if not name.startswith(("FC1_", "AX_"))}, clear=True))
        spec = importlib.util.spec_from_file_location(
            "fc1_branch64_state_test", PACKAGE / "ax_engine_sglang/fc1_branch64.py")
        self.branch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.branch)
        self.runtime = SimpleNamespace(kind="tree", tree_nodes=None, host_kv_len=None, verify_prefix=None, stats={})
        self.branch.current_runtime = lambda: self.runtime
        self.branch.get_config = lambda: SimpleNamespace(tree_nodes=4, btree=8, btree_nodes_adaptive=False)
        self.branch.run_eagle_verify = Mock(side_effect=RuntimeError("injected verify failure"))

    def worker(self, batch_size):
        builder = Mock()
        builder.cidx = torch.zeros((batch_size, 4, 4), dtype=torch.long)
        builder.retrieve_index = torch.arange(batch_size * 4).view(batch_size, 4)

        def build(root, *args):
            root = args[0] if args else root
            size = root.shape[0]
            if args:
                return (torch.zeros((size, 4), dtype=torch.long), torch.zeros(4, dtype=torch.long),
                        torch.zeros(3, dtype=torch.long), torch.eye(4), torch.full((4,), -1, dtype=torch.long),
                        torch.full((4,), -1, dtype=torch.long))
            return (torch.zeros((size, 4), dtype=torch.long), torch.zeros((size, 4), dtype=torch.long),
                    torch.zeros((size, 4), dtype=torch.long), torch.eye(4).expand(size, 4, 4),
                    torch.full((size, 4), -1, dtype=torch.long), torch.full((size, 4), -1, dtype=torch.long))

        builder.side_effect = build
        plan = SimpleNamespace(write_virtual=torch.arange(batch_size * 4))
        translator = SimpleNamespace(plan_uniform_extend=Mock(return_value=plan))
        runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token="tokens"),
                                 runner_ids=translator)
        runner.token_to_kv_pool_allocator = "allocator"
        target = SimpleNamespace(model_runner=runner, sampling_barrier="barrier")
        sampler = object()
        return SimpleNamespace(_draft_sampler=sampler, fc1_btree_builders={(batch_size, 4): builder},
                               fc1_builder=builder, target_worker=target, model_runner=runner, block_size=16)

    def batch(self, batch_size, mirror):
        return SimpleNamespace(req_pool_indices=torch.arange(batch_size), seq_lens_cpu=mirror,
                               seq_lens_sum=12 * batch_size, spec_info=None)

    def test_publish_order_and_failures_are_the_same_for_both_tree_paths(self):
        for size, kind in ((1, "tree"), (2, "btree")):
            for failure in (None, "verify", "publish", "append"):
                with self.subTest(kind=kind, failure=failure):
                    self.runtime.kind = kind
                    original = torch.full((size,), 12)
                    batch = self.batch(size, original)
                    result = SimpleNamespace(new_seq_lens=torch.full((size,), 11),
                                             accept_index=None, accept_lens=None)
                    order = []

                    def step(name):
                        order.append(name)
                        if failure == name:
                            raise RuntimeError(f"injected {name} failure")
                        return result

                    def publish(lengths):
                        self.assertIs(lengths, result.new_seq_lens)
                        self.assertIsNone(self.runtime.host_kv_len)
                        step("publish")

                    self.branch.run_eagle_verify = lambda *a, **kw: step("verify")
                    self.modules["ax_chain"].record_tree = Mock()
                    self.branch._append_draft_kv = lambda *a: step("append")
                    args = (self.worker(size), batch, torch.zeros((size, 1), dtype=torch.long),
                            torch.full((size,), 10), None, publish)
                    expected = ["verify", "publish", "append"]
                    if failure is None:
                        self.assertIs(self.branch.verify_branch(*args), result)
                    else:
                        with self.assertRaisesRegex(RuntimeError, f"injected {failure} failure"):
                            self.branch.verify_branch(*args)
                        expected = expected[:expected.index(failure) + 1]
                    self.assertEqual(order, expected)
                    self.assertIsNone(self.runtime.host_kv_len)
                    self.assertIs(batch.seq_lens_cpu, original)
                    self.assertEqual(batch.seq_lens_sum, 12 * size)

    def test_batched_verify_restores_the_host_mirror_after_an_error(self):
        worker = self.worker(2)
        original = torch.tensor([12, 12])
        batch = self.batch(2, original)
        with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
            self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                        torch.tensor([10, 11]), None, 4, None)
        self.assertIs(batch.seq_lens_cpu, original)
        self.assertEqual(batch.seq_lens_sum, 24)
        self.assertEqual(batch.spec_info.seq_lens_cpu.tolist(), [10, 11])
        self.assertEqual(batch.spec_info.seq_lens_sum, 21)
        plan = worker.model_runner.runner_ids.plan_uniform_extend
        self.assertIs(batch.spec_info.iteration_ids, plan.return_value)
        self.assertIs(batch.spec_info.prepared_out_cache_loc, plan.return_value.write_virtual)
        self.assertEqual(plan.call_args.kwargs["width"], 4)
        self.assertIs(plan.call_args.kwargs["seq_lens_cpu"], batch.spec_info.seq_lens_cpu)
        call = self.branch.run_eagle_verify.call_args.kwargs
        self.assertEqual(call["speculative_runtime_hooks"], "stock-hooks")
        self.assertEqual(call["sampling_barrier"], "barrier")

    def mirrorless(self, bs=2):
        worker = self.worker(bs)
        batch = self.batch(bs, None)
        batch.seq_lens_sum = None
        batch.spec_info = SimpleNamespace(nxt_kv_lens_cpu=torch.tensor([40, 31][:bs], dtype=torch.int32))
        self.modules["ax_fast"].mode = lambda batch: "fast"
        worker.model_runner.attn_backend = SimpleNamespace(full_attn_backend=TritonBackend(),
                                                           needs_cpu_seq_lens=False)
        return worker, batch

    def test_triton_reservation_stays_out_of_the_verify_mirror(self):
        worker, batch = self.mirrorless()
        bound = batch.spec_info.nxt_kv_lens_cpu
        with patch.object(torch.Tensor, "to", side_effect=AssertionError("prefix readback")):
            with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
                self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                            torch.tensor([10, 11]), None, 4, None)
        self.assertIs(worker.model_runner.runner_ids.plan_uniform_extend.call_args.kwargs["seq_lens_cpu"], bound)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(batch.spec_info.seq_lens_cpu)
        self.assertIsNone(batch.spec_info.seq_lens_sum)
        self.assertIs(batch.spec_info.retrieve_index, worker.fc1_btree_builders[2, 4].retrieve_index)
        self.assertEqual(self.runtime.stats["btree_fast"], 1)

    def test_exact_readback_on_unsupported_backend_or_capacity(self):
        no_mask = TritonBackend()
        no_mask.verify_mask = None
        qlen = TritonBackend()
        qlen.verify_mask.mode = "qlen_only"
        small = TritonBackend()
        small.verify_mask.fits = lambda bs: bs == 1
        unread = TritonBackend()
        unread.verify_mask.is_read = False
        for backend, needs_mirror in ((object(), False), (TritonBackend(128), False),
                                      (TritonBackend(), True), (no_mask, False), (qlen, False),
                                      (small, False), (unread, False)):
            worker, batch = self.mirrorless()
            wrapper = worker.model_runner.attn_backend
            wrapper.full_attn_backend = backend
            wrapper.needs_cpu_seq_lens = needs_mirror
            with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
                self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                            torch.tensor([10, 11]), None, 4, None)
            self.assertEqual(batch.spec_info.seq_lens_cpu.tolist(), [10, 11])
            self.assertEqual(batch.spec_info.seq_lens_sum, 21)
            self.assertIsNone(batch.seq_lens_cpu)
        self.assertNotIn("btree_fast", self.runtime.stats)

    def test_bad_reservation_shape_and_dtype_fall_back(self):
        worker, batch = self.mirrorless()
        for bound in (None, [1, 2], torch.tensor([13]), torch.tensor([[13], [24]]), torch.tensor([13., 24.]),
                      torch.tensor([-1, 12]), torch.tensor([2 ** 62, 2 ** 62]), torch.empty(2, device="meta")):
            batch.spec_info.nxt_kv_lens_cpu = bound
            self.assertIsNone(self.branch._tree_bound(worker.model_runner, batch, 2, 4))

    def test_check_rejects_one_short_row_even_with_a_large_total(self):
        worker, batch = self.mirrorless()
        self.modules["ax_fast"].CHECK = True
        with self.assertRaisesRegex(RuntimeError, "below prefix"):
            self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                        torch.tensor([10, 32]), None, 4, None)
        self.assertIsNone(batch.seq_lens_cpu)
        worker.model_runner.runner_ids.plan_uniform_extend.assert_not_called()

    def test_check_rejects_a_short_single_row_before_planning(self):
        worker, batch = self.mirrorless(bs=1)
        self.modules["ax_fast"].CHECK = True
        with self.assertRaisesRegex(RuntimeError, "below prefix"):
            self.branch.verify_branch(worker, batch, torch.zeros((1, 1), dtype=torch.long),
                                      torch.tensor([41]), None, None)
        worker.model_runner.runner_ids.plan_uniform_extend.assert_not_called()
        self.branch.run_eagle_verify.assert_not_called()

    def test_check_detects_mask_difference_before_verify_and_restores_mirror(self):
        worker, batch = self.mirrorless()
        self.modules["ax_fast"].CHECK = True
        self.modules["ax_btree"].tree_mask_reference = Mock(return_value=torch.ones(1, dtype=torch.bool))
        with self.assertRaisesRegex(RuntimeError, "GPU mask differs"):
            self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                        torch.tensor([10, 11]), None, 4, None)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(batch.seq_lens_sum)
        self.branch.run_eagle_verify.assert_not_called()

    def test_single_verify_also_checks_the_backend_reservation_and_mask_capacity(self):
        for backend, bound, fast in ((TritonBackend(), 40, True), (object(), 40, False),
                                     (TritonBackend(128), 40, False), (TritonBackend(), -1, False)):
            worker, batch = self.mirrorless(bs=1)
            worker.model_runner.attn_backend.full_attn_backend = backend
            batch.spec_info.nxt_kv_lens_cpu.fill_(bound)
            self.modules["ax_fast"].tree_mask = Mock(return_value=torch.ones(1, dtype=torch.bool))
            with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
                self.branch.verify_branch(worker, batch, torch.zeros((1, 1), dtype=torch.long),
                                          torch.tensor([10]), None, None)
            plan = worker.model_runner.runner_ids.plan_uniform_extend.call_args.kwargs
            self.assertEqual(plan["seq_lens_cpu"].tolist(), [bound if fast else 10])
            self.assertEqual(self.modules["ax_fast"].tree_mask.called, fast)
            self.assertEqual(batch.spec_info.seq_lens_sum, None if fast else 10)
            self.assertIsNone(batch.seq_lens_cpu)
            self.assertIsNone(batch.seq_lens_sum)
            self.assertIsNone(self.runtime.host_kv_len)

    def test_failed_plan_restores_both_host_fields(self):
        worker = self.worker(2)
        original = torch.tensor([12, 12])
        batch = self.batch(2, original)

        def fail(**kwargs):
            self.assertEqual(batch.seq_lens_cpu.tolist(), [10, 11])
            self.assertEqual(batch.seq_lens_sum, 21)
            raise RuntimeError("injected plan failure")

        worker.model_runner.runner_ids.plan_uniform_extend.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "injected plan failure"):
            self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                        torch.tensor([10, 11]), None, 4, None)
        self.assertIs(batch.seq_lens_cpu, original)
        self.assertEqual(batch.seq_lens_sum, 24)

    def test_single_verify_restores_temporary_host_state_after_an_error(self):
        worker = self.worker(1)
        batch = self.batch(1, None)
        with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
            self.branch.verify_branch(worker, batch, torch.zeros((1, 1), dtype=torch.long),
                                      torch.tensor([10]), None, None)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(self.runtime.host_kv_len)

    def test_unresolved_single_mirror_does_not_size_the_mask(self):
        worker = self.worker(1)
        original = torch.tensor([12])
        batch = self.batch(1, original)
        self.schedule.launches_before_result = True
        batch.spec_info = SimpleNamespace(future_indices=None)
        with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
            self.branch.verify_branch(worker, batch, torch.zeros((1, 1), dtype=torch.long),
                                      torch.tensor([10]), None, None)
        self.assertEqual(batch.spec_info.seq_lens_cpu.tolist(), [10])
        self.assertEqual(batch.spec_info.seq_lens_sum, 10)
        self.assertEqual(batch.spec_info.custom_mask.numel(), 4 * (10 + 4))
        self.assertEqual(batch.spec_info.positions.tolist(), [10] * 4)
        self.assertIs(batch.seq_lens_cpu, original)
        self.assertEqual(batch.seq_lens_sum, 12)

    def test_only_reuse_a_resolved_overlap_mirror(self):
        for overlap, future, enabled in ((True, True, True), (True, False, True),
                                         (False, True, True), (True, True, False)):
            worker = self.worker(2)
            reuse = overlap and future and enabled
            self.modules["ax_fast"].ENABLED = enabled
            original = torch.tensor([10, 11] if reuse else [12, 12])
            batch = self.batch(2, original)
            self.schedule.launches_before_result = overlap
            batch.spec_info = SimpleNamespace(future_indices=batch.req_pool_indices if future else None)
            with self.branch._tree_plan(worker, batch, torch.tensor([10, 11]), 4) as (_, lengths, _):
                self.assertEqual(lengths.tolist(), [10, 11])
                self.assertEqual(lengths is original, reuse)
                self.assertIs(lengths, batch.seq_lens_cpu)
                self.assertEqual(batch.seq_lens_sum, 21)
            self.assertIs(batch.seq_lens_cpu, original)

    def test_check_rejects_a_stale_published_mirror(self):
        worker = self.worker(2)
        original = torch.tensor([12, 12])
        batch = self.batch(2, original)
        self.schedule.launches_before_result = True
        batch.spec_info = SimpleNamespace(future_indices=batch.req_pool_indices)
        self.modules["ax_fast"].CHECK = True
        with self.assertRaisesRegex(RuntimeError, "mirror"):
            with self.branch._tree_plan(worker, batch, torch.tensor([10, 14]), 4):
                self.fail("stale mirror reached verify")
        self.assertIs(batch.seq_lens_cpu, original)
        worker.model_runner.runner_ids.plan_uniform_extend.assert_not_called()

    def test_rebuilt_or_reordered_rows_require_fresh_exact_offsets(self):
        worker = self.worker(2)
        for future in (torch.tensor([1, 0]), torch.tensor([0, 1])):
            original = torch.tensor([15, 7])
            batch = self.batch(2, original)
            self.schedule.launches_before_result = True
            batch.spec_info = SimpleNamespace(future_indices=future)
            with self.branch._tree_plan(worker, batch, torch.tensor([7, 15]), 4) as (_, lengths, _):
                self.assertEqual(lengths.tolist(), [7, 15])
                self.assertIs(batch.seq_lens_cpu, lengths)
            self.assertIs(batch.seq_lens_cpu, original)

    def test_draft_append_includes_matching_sliding_window_writes(self):
        worker = SimpleNamespace(
            block_size=4,
            _draft_write_ids=Mock(side_effect=lambda plan, kind="full": torch.arange(4) + (100 if kind == "sliding" else 0)),
            _append_target_hidden_to_draft_kv_by_loc=Mock(),
            _make_next_draft_input_decode=Mock(return_value="next"),
        )
        result = SimpleNamespace(
            accept_lens=torch.tensor([3], dtype=torch.int32),
            next_draft_input=SimpleNamespace(bonus_tokens=torch.tensor([9])),
            logits_output=SimpleNamespace(hidden_states=torch.arange(8).reshape(4, 2)),
            new_seq_lens=torch.tensor([13]),
        )
        positions = torch.arange(10, 14)
        self.branch._append_draft_kv(worker, result, "plan", positions, 1, 4)
        call = worker._append_target_hidden_to_draft_kv_by_loc.call_args.kwargs
        self.assertEqual(call["cache_loc"].tolist(), [0, 1, 2, 3])
        self.assertEqual(call["swa_cache_loc"].tolist(), [100, 101, 102, 103])
        self.assertEqual(call["positions"].tolist(), [10, 11, 12, 13])
        self.assertEqual(call["positions"].data_ptr(), positions.data_ptr())
        self.assertIsNone(result.logits_output.hidden_states)
        self.assertEqual(result.next_draft_input, "next")

    def test_append_uses_each_draft_rows_prefix_when_the_widths_differ(self):
        for block, nodes in ((4, 8), (8, 4)):
            worker = SimpleNamespace(
                block_size=block, _draft_write_ids=Mock(side_effect=[torch.arange(2 * nodes), None]),
                _append_target_hidden_to_draft_kv_by_loc=Mock(), _make_next_draft_input_decode=Mock())
            result = SimpleNamespace(
                accept_lens=torch.tensor([2, 3]), next_draft_input=SimpleNamespace(bonus_tokens=torch.tensor([1, 2])),
                logits_output=SimpleNamespace(hidden_states=torch.arange(2 * nodes).view(-1, 1)),
                new_seq_lens=torch.tensor([52, 8]))
            positions = torch.tensor([50, 5])[:, None] + torch.arange(block)
            self.branch._append_draft_kv(worker, result, "plan", positions.flatten(), 2, nodes)
            call = worker._append_target_hidden_to_draft_kv_by_loc.call_args.kwargs
            self.assertEqual(call["positions"].tolist(), [50, 51, 52, 53, 5, 6, 7, 8])
            self.assertEqual(call["cache_loc_2d"].tolist(), [[0, 1, 2, 3], list(range(nodes, nodes + 4))])


if __name__ == "__main__":
    unittest.main()
