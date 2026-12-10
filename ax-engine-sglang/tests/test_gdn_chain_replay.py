import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_gdn_chain_replay
from ax_engine_sglang.ax_gdn_chain_replay import (
    _replay_commit, _tree_round_verify, fold_record_len, raw_gdn_ring_bytes, track_steps,
)
from ax_engine_sglang.runtime import current_runtime

try:
    import torch
except ModuleNotFoundError:   # the CPU workflow may run without torch
    torch = None


class IndexVector(tuple):
    """Exercise view selection and integer subtraction without a GPU."""

    @property
    def shape(self):
        return (len(self),)

    def numel(self):
        return len(self)

    def __sub__(self, value):
        return IndexVector(item - value for item in self)


class GdnChainReplayTests(unittest.TestCase):
    def test_fold_window_is_the_tree_servers_widest_chain_not_its_tree(self):
        config = SimpleNamespace(configured_chain_widths=(8,), graph_widths=(16, 8), draft_widths=(4,))
        spec = SimpleNamespace(speculative_algorithm="FC1_DFLASH_TREE")
        runtime = SimpleNamespace(get_spec=lambda: spec)
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime}), \
                patch.object(ax_gdn_chain_replay, "get_config", return_value=config):
            self.assertEqual(fold_record_len(32), 16)
            config.graph_widths = config.draft_widths = ()
            self.assertEqual(fold_record_len(32), 8)
            spec.speculative_algorithm = "DFLASH"
            self.assertEqual(fold_record_len(8), 8)
        self.assertIsNone(fold_record_len(None))

    def test_raw_fold_budget_counts_v_k_gate_and_beta_per_physical_slot(self):
        params = SimpleNamespace(
            layers=[0, 1], shape=SimpleNamespace(temporal=(4, 8, 2), num_k_heads_per_tp=2),
            dtype=SimpleNamespace(conv=SimpleNamespace(itemsize=2)),
        )
        self.assertEqual(raw_gdn_ring_bytes(params, 16), 2 * (4 * 16 * 8 * 2 + 2 * 16 * 2 * 2 + 2 * 4 * 16 * 4))

    def setUp(self):
        self.pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                replayssm_spec_fold=True, replayssm_is_kda=False,
                get_speculative_mamba2_params_all_layers=Mock(return_value=object()),
            ),
            get_mamba_indices=Mock(return_value=IndexVector((18, 7))),
            translate_mamba_indices=Mock(return_value=IndexVector((4, 1))),
        )
        self.metadata = SimpleNamespace(mamba_cache_indices=IndexVector((4, 1, -1, -1)))
        backend = SimpleNamespace(
            linear_attn_backend=SimpleNamespace(forward_metadata=self.metadata),
            forward_state_slots=Mock(side_effect=lambda bs, track: SimpleNamespace(
                working=self.metadata.mamba_cache_indices[:bs], track="slots")),
        )
        runner = SimpleNamespace(req_to_token_pool=self.pool, attn_backend=backend)
        self.worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
        self.batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            mamba_track_indices=None,
            req_pool_indices=IndexVector((9, 3, 0, 0)),
        )
        self.original = Mock()
        self.fold = Mock()
        self.commit = _replay_commit(self.original, self.fold)

    def run_commit(self, lengths):
        self.commit(self.worker, batch=self.batch, seq_lens_pre_verify=None,
                    seq_lens_post_verify=None, commit_lens=lengths)

    def test_reuses_only_live_physical_slots(self):
        lengths = IndexVector((1, 8))
        self.run_commit(lengths)
        self.original.assert_not_called()
        self.pool.get_mamba_indices.assert_not_called()
        self.pool.translate_mamba_indices.assert_not_called()
        self.fold.assert_called_once()
        args = self.fold.call_args.kwargs
        self.assertEqual(args["state_batch_indices"], (4, 1))
        self.assertIs(args["accept_lens"], lengths)
        self.assertIsInstance(args["last_correct_step_indices"], IndexVector)
        self.assertEqual(args["last_correct_step_indices"], (0, 7))

    def test_fixed_token_receipt_maps_gdn_steps_to_live_slots_after_reordering(self):
        fixture = (Path(__file__).resolve().parents[2] / "benchmarks/sglang" /
                   "fixtures/linear_verify_greedy_v1.json")
        batches = json.loads(fixture.read_text())["batches"]
        slot_by_request = {"continues": 4, "ends-at-eos": 1, "first-mismatch": 3}
        for batch in batches:
            slots = tuple(slot_by_request[row["request"]] for row in batch)
            self.metadata.mamba_cache_indices = IndexVector((*slots, -1, -1))
            self.run_commit(IndexVector(row["commit_len"] for row in batch))
            observed = self.fold.call_args.kwargs
            self.assertEqual(observed["state_batch_indices"], slots)
            self.assertEqual(observed["last_correct_step_indices"], tuple(row["gdn_step"] for row in batch))
        self.original.assert_not_called()

    def test_fallback_translates_pool_slots(self):
        self.metadata.mamba_cache_indices = None
        self.run_commit(IndexVector((2, 5)))
        self.pool.get_mamba_indices.assert_called_once_with((9, 3))
        self.pool.translate_mamba_indices.assert_called_once_with((18, 7))
        self.assertEqual(self.fold.call_args.kwargs["state_batch_indices"], (4, 1))

    def test_idle_and_empty_rounds_skip_commit(self):
        self.run_commit(IndexVector())
        self.batch.forward_mode.is_idle = lambda: True
        self.run_commit(IndexVector((1, 8)))
        self.fold.assert_not_called()
        self.pool.get_mamba_indices.assert_not_called()

    def test_no_checkpoint_arguments_without_the_radix_cache(self):
        self.run_commit(IndexVector((1, 8)))
        args = self.fold.call_args.kwargs
        self.assertIsNone(args["mamba_track_indices"])
        self.assertIsNone(args["mamba_steps_to_track"])

    def test_radix_checkpoints_reach_the_fold(self):
        self.batch.mamba_track_indices = IndexVector((7, 8, 0, 0))
        lengths = IndexVector((1, 8))
        with patch.object(ax_gdn_chain_replay, "track_checkpoint", return_value=("slots", "steps")) as track:
            self.commit(self.worker, batch=self.batch, seq_lens_pre_verify="pre", seq_lens_post_verify="post",
                        commit_lens=lengths)
        track.assert_called_once_with(self.pool, self.batch, "pre", "post", lengths)
        args = self.fold.call_args.kwargs
        self.assertEqual((args["mamba_track_indices"], args["mamba_steps_to_track"]), ("slots", "steps"))
        self.assertEqual(args["state_batch_indices"], (4, 1))

    @unittest.skipIf(torch is None, "needs torch")
    def test_the_tracked_step_is_the_last_checkpoint_the_round_reached(self):
        # request: lengths before and after the verify, accepted tokens -> step (the state after pre + step + 1)
        cases = ((250, 258, 8, 5),      # crosses 256 at the sixth verified token
                 (255, 256, 1, 0),      # the anchor alone lands on it
                 (248, 256, 8, 7),      # the last accepted token lands on it
                 (256, 264, 8, -1),     # starts on a checkpoint, reaches none
                 (100, 108, 8, -1),
                 (500, 516, 16, 11),    # width 16: 512
                 (250, 258, 3, -1))     # never past the accepted tokens
        pre, post, lens, want = (torch.tensor(column) for column in zip(*cases))
        got = track_steps(pre, post, lens.to(torch.int32), 256)
        self.assertEqual(got.dtype, torch.int64)
        self.assertEqual(got.tolist(), want.tolist())

    @unittest.skipIf(torch is None, "needs torch")
    def test_checkpoint_slots_are_translated_for_the_live_rows(self):
        from ax_engine_sglang.ax_gdn_chain_replay import track_checkpoint
        pool = SimpleNamespace(translate_mamba_indices=Mock(side_effect=lambda slots: slots + 100))
        batch = SimpleNamespace(mamba_track_indices=None, tree_cache=SimpleNamespace(page_size=1))
        self.assertEqual(track_checkpoint(pool, batch, None, None, None), (None, None))
        batch.mamba_track_indices = torch.tensor([7, 8, 0, 0])      # graph padding after the live rows
        spec_utils = SimpleNamespace(mamba_track_grid=Mock(return_value=256))
        with patch.dict(sys.modules, {"sglang": Mock(), "sglang.srt": Mock(), "sglang.srt.speculative": Mock(),
                                      "sglang.srt.speculative.spec_utils": spec_utils}):
            slots, steps = track_checkpoint(pool, batch, torch.tensor([250, 100, 0, 0]),
                                            torch.tensor([258, 108, 0, 0]), torch.tensor([8, 8], dtype=torch.int32))
        spec_utils.mamba_track_grid.assert_called_once_with(1)
        self.assertEqual((slots.tolist(), steps.tolist()), ([107, 108], [5, -1]))

    def test_kda_commit_keeps_upstream_path(self):
        self.pool.mamba_pool.replayssm_is_kda = True
        lengths = IndexVector((1, 8))
        self.run_commit(lengths)
        self.original.assert_called_once_with(
            self.worker, batch=self.batch, seq_lens_pre_verify=None,
            seq_lens_post_verify=None, commit_lens=lengths,
        )
        self.fold.assert_not_called()


class TreeRoundVerifyTests(unittest.TestCase):
    """A replay pool in a tree server: chain rounds write the ring, tree rounds keep the fused tree verify."""

    def setUp(self):
        self.ring = Mock(return_value="ring")
        self.dispatcher = SimpleNamespace(target_verify=Mock(return_value="tree"))
        self.backend = SimpleNamespace(kernel_dispatcher=self.dispatcher)
        self.verify = _tree_round_verify(self.ring, 32)
        self.layer = SimpleNamespace(A_log="A", dt_bias="dt")
        self.call = dict(layer=self.layer, query="q", key="k", value="v", a="a", b="b", layer_cache="cache",
                         ssm_states="states", cache_indices="slots", query_start_loc="starts",
                         retrieve_parent_token="parents")
        self.state = current_runtime()
        self.kind = self.state.kind
        self.nodes = self.state.tree_nodes
        self.state.tree_nodes = None
        self.addCleanup(setattr, self.state, "kind", self.kind)
        self.addCleanup(setattr, self.state, "tree_nodes", self.nodes)

    def test_chain_rounds_write_the_ring(self):
        for kind in ("chain", None):
            self.state.kind = kind
            self.assertEqual(self.verify(self.backend, **self.call), "ring")
        self.assertEqual(self.ring.call_count, 2)
        self.ring.assert_called_with(self.backend, **self.call)
        self.dispatcher.target_verify.assert_not_called()

    def test_tree_rounds_take_the_fused_tree_verify_without_snapshots(self):
        for rounds, kind in enumerate(("tree", "btree"), 1):       # one tree, or one tree per request (AX_BTREE)
            self.state.kind = kind
            self.assertEqual(self.verify(self.backend, **self.call), "tree")
            self.assertEqual(self.dispatcher.target_verify.call_count, rounds)
        self.ring.assert_not_called()
        self.dispatcher.target_verify.assert_called_with(
            A_log="A", dt_bias="dt", q="q", k="k", v="v", a="a", b="b", ssm_states="states",
            cache_indices="slots", query_start_loc="starts", intermediate_states_buffer=None,
            intermediate_state_indices=None, cache_steps=32, retrieve_parent_token="parents", stable_rows=False)

    def test_batched_tree_uses_the_round_node_count(self):
        self.state.kind = "btree"
        self.state.tree_nodes = 16
        self.assertEqual(self.verify(self.backend, **self.call), "tree")
        self.dispatcher.target_verify.assert_called_once_with(
            A_log="A", dt_bias="dt", q="q", k="k", v="v", a="a", b="b", ssm_states="states",
            cache_indices="slots", query_start_loc="starts", intermediate_states_buffer=None,
            intermediate_state_indices=None, cache_steps=16, retrieve_parent_token="parents", stable_rows=False)
