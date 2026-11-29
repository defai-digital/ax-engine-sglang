from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_chain_replay import _replay_commit, _tree_round_verify
from ax_engine_sglang.runtime import current_runtime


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
    def setUp(self):
        self.pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(replayssm_spec_fold=True, replayssm_is_kda=False),
            get_mamba_indices=Mock(return_value=IndexVector((18, 7))),
            translate_mamba_indices=Mock(return_value=IndexVector((4, 1))),
            get_speculative_mamba2_params_all_layers=Mock(return_value=object()),
        )
        self.metadata = SimpleNamespace(mamba_cache_indices=IndexVector((4, 1, -1, -1)))
        backend = SimpleNamespace(linear_attn_backend=SimpleNamespace(forward_metadata=self.metadata))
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

    def test_tracking_is_rejected_in_replay_mode(self):
        self.batch.mamba_track_indices = IndexVector((7, 8))
        with self.assertRaisesRegex(RuntimeError, "requires radix caching to be disabled"):
            self.run_commit(IndexVector((1, 8)))
        self.fold.assert_not_called()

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
        self.addCleanup(setattr, self.state, "kind", self.kind)

    def test_chain_rounds_write_the_ring(self):
        for kind in ("chain", None):
            self.state.kind = kind
            self.assertEqual(self.verify(self.backend, **self.call), "ring")
        self.assertEqual(self.ring.call_count, 2)
        self.ring.assert_called_with(self.backend, **self.call)
        self.dispatcher.target_verify.assert_not_called()

    def test_tree_rounds_take_the_fused_tree_verify_without_snapshots(self):
        self.state.kind = "tree"
        self.assertEqual(self.verify(self.backend, **self.call), "tree")
        self.ring.assert_not_called()
        self.dispatcher.target_verify.assert_called_once_with(
            A_log="A", dt_bias="dt", q="q", k="k", v="v", a="a", b="b", ssm_states="states",
            cache_indices="slots", query_start_loc="starts", intermediate_states_buffer=None,
            intermediate_state_indices=None, cache_steps=32, retrieve_parent_token="parents", stable_rows=False)
