"""AX_BTREE: the batched lattice tree, its round routing, graph capture and accept bookkeeping."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / "ax_engine_sglang")]

try:
    import torch
except ModuleNotFoundError:   # the CPU workflow may run without torch
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class BatchedTreeTests(unittest.TestCase):
    def setUp(self):
        import tree_ops
        from ax_engine_sglang import ax_btree
        from ax_engine_sglang.ax_lattice import lattice_logc
        self.tree_ops, self.btree, self.lattice_logc = tree_ops, ax_btree, lattice_logc

    def lattices(self, seed, batch, positions=15, top_k=16):
        rng = torch.Generator().manual_seed(seed)
        lat = torch.randn(batch, positions, top_k, top_k, generator=rng) * 3
        tail = torch.randn(batch, positions, generator=rng)
        cand = torch.stack([torch.stack([torch.randperm(5000, generator=rng)[:top_k] for _ in range(positions)])
                            for _ in range(batch)])
        return cand, lat, tail

    def single(self, cand, lat, tail, anchor, nodes, spine):
        """ax_lattice.LatticeBuilder.run for one request, without the CUDA graph."""
        c0, logc = self.lattice_logc(lat, tail)
        ss, ci, parent, _ = self.tree_ops.beam_tree(c0, logc, nodes, 99, spine, None, S=cand.shape[0])
        parent_full = torch.cat((torch.tensor([-1]), parent + 1))
        anc, depth, cidx = self.tree_ops.tree_struct(parent_full, 4)
        tokens = torch.cat((anchor.reshape(1), cand[ss, ci]))
        return tokens, parent_full, anc, depth, cidx

    def assert_live_builder_round(self, builder, root):
        sampler = builder.sampler
        buffers = (sampler.fc1_cand, sampler.fc1_lat, sampler.fc1_tail)
        before = tuple(buffer.clone() for buffer in buffers)
        builder(root)
        for view, buffer in zip((builder.cand, builder.lat, builder.tail), buffers):
            self.assertEqual(view.data_ptr(), buffer.data_ptr())
            self.assertEqual(view.shape[0], builder.bs)
        names = ("tokens", "parent", "anc", "depth", "nxt", "sib", "cidx")
        reference = SimpleNamespace(shape=builder.shape, nodes=builder.nodes, chain_first=builder.chain_first,
                                    cand=builder.cand.clone(), lat=builder.lat.clone(), tail=builder.tail.clone(),
                                    root=root.clone())
        self.btree.BatchedLatticeBuilder.run(reference)
        for name in names:
            self.assertTrue(torch.equal(getattr(builder, name), getattr(reference, name)), name)
        for current, saved in zip(buffers, before):
            self.assertTrue(torch.equal(current, saved))

    def test_builder_reads_live_sampler_buffers_without_copies(self):
        for nodes in (16, 32, 64):
            cand, lat, tail = self.lattices(nodes, 8)
            sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail,
                                      _ax_lattice_buffers=(cand, lat, tail))
            builders = {}
            for index, bs in enumerate((2, 3, 8, 2, 3)):
                fresh = self.lattices(nodes * 10 + index, 8)
                for buffer, source in zip((cand, lat, tail), fresh):
                    buffer.copy_(source)
                before_construction = tuple(buffer.clone() for buffer in (cand, lat, tail))
                if bs not in builders:
                    builders[bs] = self.btree.BatchedLatticeBuilder(sampler, bs, nodes, graph=False)
                for current, saved in zip((cand, lat, tail), before_construction):
                    self.assertTrue(torch.equal(current, saved))
                root = torch.arange(bs) + index * 100
                with self.subTest(nodes=nodes, batch=bs, round=index):
                    self.assert_live_builder_round(builders[bs], root)

    def test_non_captured_builder_rebinds_and_checks_the_sampler(self):
        cand, lat, tail = self.lattices(200, 4)
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail,
                                  _ax_lattice_buffers=(cand, lat, tail))
        builder = self.btree.BatchedLatticeBuilder(sampler, 3, 16, graph=False)
        replacement = self.lattices(201, 4)
        sampler.fc1_cand, sampler.fc1_lat, sampler.fc1_tail = replacement
        sampler._ax_lattice_buffers = replacement
        self.assert_live_builder_round(builder, torch.tensor([4, 5, 6]))
        with self.assertRaisesRegex(RuntimeError, "draft sampler changed"):
            builder.check_sampler(SimpleNamespace())

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
    def test_captured_builder_replays_live_buffers_and_rejects_rebinding(self):
        for nodes in (16, 32):
            cand, lat, tail = (tensor.cuda() for tensor in self.lattices(300 + nodes, 4))
            sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail,
                                      _ax_lattice_buffers=(cand, lat, tail))
            before_construction = tuple(buffer.clone() for buffer in (cand, lat, tail))
            builder = self.btree.BatchedLatticeBuilder(sampler, 3, nodes)
            for current, saved in zip((cand, lat, tail), before_construction):
                self.assertTrue(torch.equal(current, saved))
            for index in range(3):
                fresh = self.lattices(400 + nodes + index, 4)
                for buffer, source in zip((cand, lat, tail), fresh):
                    buffer.copy_(source)
                self.assert_live_builder_round(builder, torch.arange(3, device="cuda") + index)
            root = torch.zeros(3, dtype=torch.long, device="cuda")
            sampler._ax_lattice_buffers = tuple(buffer for buffer in sampler._ax_lattice_buffers)
            with self.assertRaisesRegex(RuntimeError, "buffers changed"):
                builder(root)
            sampler._ax_lattice_buffers = (cand, lat, tail)
            sampler.fc1_lat = sampler.fc1_lat.clone()
            with self.assertRaisesRegex(RuntimeError, "buffers changed"):
                builder(root)

    def test_each_request_gets_its_batch_one_tree(self):
        for nodes, spine, batch in ((16, False, 4), (8, False, 3), (16, True, 2), (12, False, 8)):
            cand, lat, tail = self.lattices(nodes + batch, batch)
            anchors = torch.arange(batch) + 7
            logs = [self.lattice_logc(lat[b], tail[b]) for b in range(batch)]
            c0 = torch.stack([log[0] for log in logs])
            logc = torch.stack([log[1] for log in logs])
            tokens, parent, anc, depth, nxt, sib, cidx = self.btree.build_trees(
                cand, c0, logc, anchors, nodes, chain_first=spine)
            for b in range(batch):
                with self.subTest(nodes=nodes, spine=spine, request=b):
                    t1, p1, a1, d1, c1 = self.single(cand[b], lat[b], tail[b], anchors[b], nodes, spine)
                    self.assertTrue(torch.equal(cidx[b], c1))
                    self.assertTrue(torch.equal(tokens[b], t1))
                    self.assertTrue(torch.equal(parent[b], p1))
                    self.assertTrue(torch.equal(anc[b], a1))
                    self.assertTrue(torch.equal(depth[b], d1))
                    for node in range(nodes):
                        kids = [c for c in range(1, nodes) if int(p1[c]) == node]
                        self.assertEqual(int(nxt[b, node]), kids[0] if kids else -1)
                        later = [c for c in range(node + 1, nodes) if c > 0 and int(p1[c]) == int(p1[node])]
                        self.assertEqual(int(sib[b, node]), later[0] if node > 0 and later else -1)

    def test_graph_metadata_is_selected_by_node_count(self):
        from ax_engine_sglang.ax_btree_graph import select_metadata_buffers
        names = ("retrieve_next_token_list", "retrieve_next_sibling_list", "retrieve_parent_token_list")
        backend = SimpleNamespace(cached_cuda_graph_verify_query_start_loc=torch.arange(0, 65, 32))
        for name in names:
            setattr(backend, name, [torch.zeros((1, 32), dtype=torch.int32),
                                    torch.zeros((2, 32), dtype=torch.int32)])
        original = {name: list(getattr(backend, name)) for name in names}
        spec = SimpleNamespace(draft_token_num=16)
        select_metadata_buffers(backend, spec)
        for name in names:
            self.assertEqual([tuple(t.shape) for t in getattr(backend, name)], [(1, 16), (2, 16)])
        first16 = backend.retrieve_next_token_list[1]
        self.assertEqual(backend.cached_cuda_graph_verify_query_start_loc.tolist(), [0, 16, 32])
        spec.draft_token_num = 32
        select_metadata_buffers(backend, spec)
        for name in names:
            self.assertEqual(getattr(backend, name), original[name])
        spec.draft_token_num = 16
        select_metadata_buffers(backend, spec)
        self.assertIs(backend.retrieve_next_token_list[1], first16)

    def test_mask_blocks_follow_each_prefix(self):
        cand, lat, tail = self.lattices(1, 2)
        logs = [self.lattice_logc(lat[b], tail[b]) for b in range(2)]
        _, _, anc, *_ = self.btree.build_trees(cand, torch.stack([x[0] for x in logs]),
                                               torch.stack([x[1] for x in logs]), torch.tensor([1, 2]), 8)
        mask = self.btree.tree_mask_reference(torch.tensor([3, 5]), anc)
        self.assertEqual(mask.numel(), 8 * (3 + 8) + 8 * (5 + 8))
        first = mask[:8 * 11].view(8, 11)
        self.assertTrue(first[:, :3].all())
        self.assertTrue(torch.equal(first[:, 3:], anc[0].bool()))
        second = mask[8 * 11:].view(8, 13)
        self.assertTrue(torch.equal(second[:, 5:], anc[1].bool()))


BTREE_ENV = {"AX_LATTICE": "1", "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_TREE_N": "16",
             "FC1_DRAFT_BLOCK": "16", "AX_BTREE": "4"}


class ConfigTests(unittest.TestCase):
    def test_btree_settings(self):
        from ax_engine_sglang.config import PluginConfig
        self.assertEqual(PluginConfig.from_env(BTREE_ENV).btree, 4)
        wide = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1"})   # wider than the drafter block
        self.assertEqual((wide.btree, wide.tree_nodes, wide.draft_block), (4, 32, 16))
        capped = PluginConfig.from_env({**BTREE_ENV, "FC1_FUSED": "1", "AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"})
        self.assertEqual((capped.btree, capped.ssm_positions), (4, 8))   # fused rounds commit directly
        for change, message in (({"AX_BTREE": "9"}, "0 \\(off\\) or 2..8"), ({"AX_LATTICE": "0"}, "AX_LATTICE=1"),
                                ({"AX_SSM_POSITIONS": "8", "FC1_FUSED": "0", "AX_CHAIN_WIDTH": "8"}, "fused kernels"),
                                ({"AX_SSM_POSITIONS": "8", "FC1_FUSED": "1", "AX_BTREE_NATIVE": "1",
                                  "AX_CHAIN_WIDTH": "8"}, "fused kernels"),
                                ({"FC1_TREE_N": "24", "FC1_FUSED": "1"}, "FC1_TREE_N 16, 32 or 64")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                PluginConfig.from_env({**BTREE_ENV, **change})

    def test_btree_nodes_by_batch(self):
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import btree_nodes
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                       "AX_BTREE_NODES_BY_BATCH": "2:32,3:16"})
        self.assertEqual(config.btree_nodes_table, ((2, 32), (3, 16)))
        self.assertEqual([btree_nodes(config, requests) for requests in (1, 2, 3, 4)], [32, 32, 16, 16])
        for value, message in ((("2:32,3:64"), "16 or 32"), (("1:32,3:16"), "start at 2"),
                               (("2:32,2:16"), "ascend"), (("2:32,3:16", "16"), "cannot exceed")):
            table, *base = value if isinstance(value, tuple) else (value,)
            environ = {**BTREE_ENV, "FC1_FUSED": "1", "FC1_TREE_N": base[0] if base else "32",
                       "AX_BTREE_NODES_BY_BATCH": table}
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, message):
                PluginConfig.from_env(environ)
        with self.assertRaisesRegex(ValueError, "needs AX_BTREE"):
            PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                   "AX_BTREE": "0", "AX_BTREE_NODES_BY_BATCH": "2:32,3:16"})

    def test_round_nodes_follow_the_replayed_graph(self):
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import graph_batch, round_nodes
        self.assertEqual([graph_batch([1, 2, 4, 8], requests) for requests in (1, 2, 3, 4, 5, 8, 9)],
                         [1, 2, 4, 4, 8, 8, 9])
        self.assertEqual(graph_batch(None, 3), 3)
        table = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                      "AX_BTREE_NODES_BY_BATCH": "2:32,4:16"})
        # Three requests replay the graph captured for four, which holds 16-node trees.
        self.assertEqual([round_nodes(table, requests, [1, 2, 4]) for requests in (1, 2, 3, 4)], [32, 32, 16, 16])
        self.assertEqual([round_nodes(table, requests, [1, 2, 3, 4]) for requests in (1, 2, 3, 4)],
                         [32, 32, 32, 16])
        self.assertEqual([round_nodes(table, requests) for requests in (1, 2, 3, 4)], [32, 32, 32, 16])
        small = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                      "AX_BTREE_NODES_BY_BATCH": "2:16"})
        self.assertEqual(round_nodes(small, 1, [2, 4]), 32)    # one request: the FC1_TREE_N tree
        fixed = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1"})
        self.assertEqual([round_nodes(fixed, requests, [1, 2, 4]) for requests in (1, 2, 3)], [None, None, None])

    def test_policy(self):
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import RoundFeatures, use_btree, use_tree
        config = PluginConfig.from_env(BTREE_ENV)
        self.assertTrue(use_btree(config, RoundFeatures(requests=2)))
        self.assertTrue(use_btree(config, RoundFeatures(requests=4)))
        self.assertFalse(use_btree(config, RoundFeatures(requests=5)))
        self.assertFalse(use_btree(config, RoundFeatures(requests=1)))
        self.assertFalse(use_btree(config, RoundFeatures(requests=2, greedy=False)))
        self.assertFalse(use_btree(config, RoundFeatures(requests=2, logprobs=True)))
        self.assertFalse(use_tree(config, RoundFeatures(requests=2)))
        self.assertFalse(use_btree(PluginConfig.from_env({**BTREE_ENV, "AX_BTREE": "0"}), RoundFeatures(requests=2)))


@unittest.skipIf(torch is None, "needs torch")
class RoutingTests(unittest.TestCase):
    def setUp(self):
        from ax_engine_sglang import runtime
        from ax_engine_sglang.config import get_config
        self.enterContext(patch.dict(os.environ, BTREE_ENV, clear=True))
        get_config.cache_clear()
        self.addCleanup(get_config.cache_clear)
        spec = importlib.util.spec_from_file_location("ax_chain_btree_test", PACKAGE / "ax_engine_sglang/ax_chain.py")
        self.chain = importlib.util.module_from_spec(spec)
        with patch("atexit.register", lambda function: function):
            spec.loader.exec_module(self.chain)
        self.addCleanup(runtime._active.reset, runtime._active.set(None))

    def batch(self, requests, **kw):
        info = SimpleNamespace(has_custom_logit_processor=False, is_all_greedy=kw.pop("greedy", True),
                               need_min_p_sampling=False)
        values = dict(reqs=[SimpleNamespace(rid=str(i)) for i in range(requests)], has_grammar=False,
                      return_logprob=False, sampling_info=info)
        values.update(kw)
        return SimpleNamespace(**values)

    def test_round_kind(self):
        chain = self.chain
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=None)))
        for requests, ready, kw, kind in ((1, True, {}, "tree"), (2, True, {}, "btree"), (4, True, {}, "btree"),
                                          (5, True, {}, "chain"), (2, False, {}, "chain"),
                                          (3, True, {"greedy": False}, "chain"),
                                          (2, True, {"has_grammar": True}, "chain")):
            with self.subTest(requests=requests, ready=ready, kw=kw):
                self.assertEqual(chain.choose(worker, self.batch(requests, **kw), draft_features_ready=ready), kind)
        stats = chain.current_runtime().stats
        self.assertEqual((stats["tree"], stats["btree"], stats["chain"]), (1, 2, 4))
        chain.current_runtime().kind = "btree"
        self.assertFalse(chain.is_tree())     # the fused one-request hooks decline a batched round

    def test_choose_selects_the_node_count_with_the_round_kind(self):
        from ax_engine_sglang.config import PluginConfig
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                       "AX_BTREE_NODES_BY_BATCH": "2:32,3:16"})
        runner = SimpleNamespace(captured_req_width=32)
        worker = SimpleNamespace(target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=None, decode_cuda_graph_runner=runner)))
        with patch.object(self.chain, "_CONFIG", config):
            for requests, kind, nodes in ((1, "tree", 32), (2, "btree", 32), (3, "btree", 16),
                                          (4, "btree", 16), (5, "chain", None)):
                with self.subTest(requests=requests):
                    self.assertEqual(self.chain.choose(worker, self.batch(requests), draft_features_ready=True), kind)
                    self.assertEqual(self.chain.current_runtime().tree_nodes, nodes)
        self.assertEqual(self.chain.current_runtime().stats["btree_nodes"], {32: 1, 16: 2})
        self.assertEqual(runner.captured_req_width, 16)
        self.chain._restore_req_width(worker)
        self.assertEqual(runner.captured_req_width, 32)
        # A table step between two captured sizes: the round takes the node count of the graph it replays.
        stepped = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                        "AX_BTREE_NODES_BY_BATCH": "2:32,4:16"})
        runner.capture_bs = [1, 2, 4]
        with patch.object(self.chain, "_CONFIG", stepped):
            self.assertEqual(self.chain.choose(worker, self.batch(3), draft_features_ready=True), "btree")
            self.assertEqual((self.chain.current_runtime().tree_nodes, runner.captured_req_width), (16, 16))
            # The next round starts from the runner's own width (begin_round restores it).
            worker.block_size = 16
            self.chain.begin_round(worker)
            self.assertEqual(runner.captured_req_width, 32)
            self.assertEqual(self.chain.choose(worker, self.batch(1), draft_features_ready=True), "tree")
            self.assertEqual((self.chain.current_runtime().tree_nodes, runner.captured_req_width), (32, 32))
        self.chain._restore_req_width(worker)
        self.assertEqual(runner.captured_req_width, 32)

    def test_fused_batched_trees_need_the_batch_one_graph(self):
        from ax_engine_sglang.config import PluginConfig
        fused = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1"})
        with patch.object(self.chain, "_CONFIG", fused), patch.object(self.chain, "_MAIN_BS", 4):
            self.chain._check_single_graph(SimpleNamespace(capture_bs=[1, 2, 4]))
            with self.assertRaisesRegex(RuntimeError, r"batch size 1 among the decode graph sizes .*\[2, 4\]"):
                self.chain._check_single_graph(SimpleNamespace(capture_bs=[2, 4]))
        with patch.object(self.chain, "_CONFIG", fused), patch.object(self.chain, "_MAIN_BS", 1):
            self.chain._check_single_graph(SimpleNamespace(capture_bs=[2, 4]))    # no batched trees

    def test_choose_without_the_table_leaves_the_node_count_to_the_hooks(self):
        from ax_engine_sglang.config import PluginConfig
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1"})
        runner = SimpleNamespace(captured_req_width=32, capture_bs=[1, 2, 4])
        worker = SimpleNamespace(target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=None, decode_cuda_graph_runner=runner)))
        with patch.object(self.chain, "_CONFIG", config):
            for requests, kind in ((1, "tree"), (3, "btree")):
                self.assertEqual(self.chain.choose(worker, self.batch(requests), draft_features_ready=True), kind)
                self.assertIsNone(self.chain.current_runtime().tree_nodes)
                self.assertIsNone(getattr(worker, "_ax_live_req_width", None))
        self.assertEqual(runner.captured_req_width, 32)
        self.assertEqual(self.chain.current_runtime().stats["btree_nodes"], {32: 1})

    def test_capture_kind_per_shape(self):
        from ax_engine_sglang.config import PluginConfig
        chain = self.chain
        seen = []
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                       "AX_BTREE_NODES_BY_BATCH": "2:32,3:16"})

        class Runner:
            captured_req_width = 32

            def capture_one_shape(self, size, forward):
                seen.append((size, chain.current_runtime().kind, chain.current_runtime().tree_nodes,
                             self.captured_req_width))

        chain._install_shape_kind(Runner)
        runner = Runner()
        runner._ax_main_tree = True
        chain.current_runtime().kind = "tree"
        with patch.object(chain, "_CONFIG", config):
            for size in (4, 2, 1):
                runner.capture_one_shape(size, None)
            other = Runner()
            other.capture_one_shape(3, None)      # a chain or drafter runner keeps the capture's kind
        self.assertEqual(seen, [(4, "btree", 16, 16), (2, "btree", 32, 32), (1, "tree", 32, 32),
                                (3, "tree", None, 32)])
        self.assertEqual(chain.current_runtime().kind, "tree")
        self.assertEqual(runner.captured_req_width, 32)

    def test_tree_accept_path_uses_each_request_nodes(self):
        chain = self.chain
        tokens = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])
        # flat node indices: request 1's nodes are 4..7; -1 pads a shorter path
        accept_index = torch.tensor([[0, 2, -1], [4, 5, 7]])
        recorded = []
        with patch.object(chain, "_DUMP", "x"), patch.object(chain, "_dump",
                                                              lambda batch, kind, path, accept, nodes: recorded.append(path)):
            chain.current_runtime().round_info["backend"] = "fi"
            chain.record_tree(self.batch(2), None, tokens, accept_index, torch.tensor([2, 3]))
        self.assertEqual(recorded[0].tolist(), [[10, 12, 10], [20, 21, 23]])


if __name__ == "__main__":
    unittest.main()
