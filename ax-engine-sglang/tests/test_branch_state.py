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


@unittest.skipIf(torch is None, "needs torch")
class VerifyStateTests(unittest.TestCase):
    def setUp(self):
        self.modules = {name: ModuleType(name) for name in (
            "sglang.srt.speculative.eagle_info",
            "sglang.srt.speculative.eagle_worker_common",
            "sglang.srt.model_executor.forward_batch_info",
            "sglang.kernels.ops.speculative.cache_locs",
            "sglang.srt.mem_cache.kv.alloc.id_space",
            "ax_btree", "ax_chain", "ax_lattice", "fc1_builder", "fc1_fused", "fc1_plan", "ax_fast",
        )}
        self.modules["sglang.srt.speculative.eagle_info"].EagleVerifyInput = VerifyInput
        self.modules["sglang.srt.speculative.eagle_worker_common"].run_eagle_verify = Mock()
        self.modules["sglang.srt.speculative.eagle_worker_common"].STOCK_SPECULATIVE_RUNTIME_HOOKS = "stock-hooks"
        self.modules["sglang.srt.model_executor.forward_batch_info"].CaptureHiddenMode = SimpleNamespace(FULL="full")
        self.modules["sglang.srt.mem_cache.kv.alloc.id_space"].IdSpaceKind = SimpleNamespace(
            FULL="full", SLIDING_WINDOW="sliding")
        self.modules["sglang.kernels.ops.speculative.cache_locs"].assign_extend_cache_locs_func = (
            lambda **values: torch.arange(values["batch_size"] * values["draft_token_num"]))
        self.modules["ax_btree"].mask_buffer = lambda *args: torch.zeros(1, dtype=torch.bool)
        self.modules["ax_btree"].tree_mask = lambda *args: torch.zeros(1, dtype=torch.bool)
        self.modules["fc1_fused"].KMAX = 0
        self.modules["fc1_builder"].Builder = object
        self.modules["ax_lattice"].enabled = lambda: True
        self.modules["ax_fast"].mode = lambda batch: "dedupe"
        self.modules["ax_fast"].plan_lens_cpu = lambda batch, prefix, mode: prefix.detach().cpu()
        self.enterContext(patch.dict(sys.modules, self.modules))
        # The module reads FC1_* and AX_* switches when it is loaded; a GPU host's shell may carry them.
        import os
        self.enterContext(patch.dict(os.environ, {name: value for name, value in os.environ.items()
                                                  if not name.startswith(("FC1_", "AX_"))}, clear=True))
        spec = importlib.util.spec_from_file_location(
            "fc1_branch64_state_test", PACKAGE / "ax_engine_sglang/fc1_branch64.py")
        self.branch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.branch)
        self.runtime = SimpleNamespace(kind="tree", tree_nodes=None, host_kv_len=None, verify_prefix=None)
        self.branch.current_runtime = lambda: self.runtime
        self.branch.get_config = lambda: SimpleNamespace(tree_nodes=4, btree=8)
        self.branch.run_eagle_verify = Mock(side_effect=RuntimeError("injected verify failure"))

    def worker(self, batch_size):
        builder = Mock()
        builder.cidx = torch.zeros((batch_size, 4, 4), dtype=torch.long)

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
        translator = SimpleNamespace(plan=Mock(return_value="plan"))
        runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token="tokens"),
                                 runner_ids=translator)
        runner.token_to_kv_pool_allocator = "allocator"
        target = SimpleNamespace(model_runner=runner)
        sampler = object()
        return SimpleNamespace(_draft_sampler=sampler, fc1_btree_builders={(batch_size, 4): builder},
                               fc1_builder=builder, target_worker=target, model_runner=runner, block_size=16)

    def batch(self, batch_size, mirror):
        return SimpleNamespace(req_pool_indices=torch.arange(batch_size), seq_lens_cpu=mirror,
                               seq_lens_sum=12 * batch_size, spec_info=None)

    def test_batched_verify_restores_the_host_mirror_after_an_error(self):
        worker = self.worker(2)
        original = torch.tensor([12, 12])
        batch = self.batch(2, original)
        with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
            self.branch._verify_batched(worker, batch, torch.zeros((2, 1), dtype=torch.long),
                                        torch.tensor([10, 11]), 4, None)
        self.assertIs(batch.seq_lens_cpu, original)
        self.assertEqual(batch.spec_info.iteration_ids, "plan")
        call = self.branch.run_eagle_verify.call_args.kwargs
        self.assertEqual(call["speculative_runtime_hooks"], "stock-hooks")

    def test_single_verify_restores_temporary_host_state_after_an_error(self):
        worker = self.worker(1)
        batch = self.batch(1, None)
        with self.assertRaisesRegex(RuntimeError, "injected verify failure"):
            self.branch.verify_branch(worker, batch, torch.zeros((1, 1), dtype=torch.long),
                                      torch.tensor([10]), None, None, None, None)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertIsNone(self.runtime.host_kv_len)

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
        self.branch._append_draft_kv(worker, result, "plan", torch.tensor([10]), 1, 4, torch.device("cpu"))
        call = worker._append_target_hidden_to_draft_kv_by_loc.call_args.kwargs
        self.assertEqual(call["cache_loc"].tolist(), [0, 1, 2, 3])
        self.assertEqual(call["swa_cache_loc"].tolist(), [100, 101, 102, 103])
        self.assertEqual(call["positions"].tolist(), [10, 11, 12, 13])
        self.assertIsNone(result.logits_output.hidden_states)
        self.assertEqual(result.next_draft_input, "next")


if __name__ == "__main__":
    unittest.main()
