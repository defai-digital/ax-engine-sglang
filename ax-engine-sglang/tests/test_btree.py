"""AX_BTREE: the batched lattice tree, its round routing, graph capture and accept bookkeeping."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch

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
        """Reference single-request search using the original n-gram builder primitives."""
        c0, logc = self.lattice_logc(lat, tail)
        ss, ci, parent, _ = self.tree_ops.beam_tree(c0, logc, nodes, 99, spine, None, S=cand.shape[0])
        parent_full = torch.cat((torch.tensor([-1]), parent + 1))
        anc, depth, cidx = self.tree_ops.tree_struct(parent_full, 4)
        tokens = torch.cat((anchor.reshape(1), cand[ss, ci]))
        return tokens, parent_full, anc, depth, cidx

    def single_topology(self, obj):
        c0, logc = self.lattice_logc(obj.lat, obj.tail, *obj.shape[:3])
        ss, ci, parent, _ = self.tree_ops.beam_tree(c0, logc, obj.n, obj.shape[3], obj.chain_first)
        parents = torch.cat((torch.full_like(obj.root, -1), parent + 1))
        anc, depth, cidx = self.tree_ops.tree_struct(parents, 4)
        tokens = torch.cat((obj.root, obj.cand[ss, ci]))
        u = torch.arange(obj.n, device=parents.device)
        children = (parents[None, :] == u[:, None]) & (u[None, :] > 0)
        sibling = (parents[:, None] == parents[None, :]) & (u[None, :] > u[:, None])
        nxt = torch.where(children, u[None, :], obj.n).min(-1).values
        sib = torch.where(sibling, u[None, :], obj.n).min(-1).values
        return (tokens, parents, anc, depth, cidx,
                torch.where(nxt < obj.n, nxt, -1), torch.where(sib < obj.n, sib, -1))

    def check_single_topology(self, obj):
        fields = ("tokens", "parent", "anc", "depth", "cidx", "nxt", "sib")
        for name, want in zip(fields, self.single_topology(obj), strict=True):
            torch.testing.assert_close(getattr(obj, name), want, rtol=0, atol=0)

    def test_tree_struct_covers_deep_chains(self):
        for nodes in (33, 64):
            with self.subTest(nodes=nodes):
                parent = torch.arange(-1, nodes - 1)
                anc, depth, _ = self.tree_ops.tree_struct(parent, 4)
                expected = torch.tril(torch.ones((nodes, nodes), dtype=anc.dtype))
                self.assertTrue(torch.equal(anc, expected))
                self.assertTrue(torch.equal(depth, torch.arange(nodes)))
                batched_anc, batched_depth, *_ = self.btree.tree_arrays(parent[None], 4)
                self.assertTrue(torch.equal(batched_anc[0], expected))
                self.assertTrue(torch.equal(batched_depth[0], torch.arange(nodes)))

    def test_single_builder_keeps_original_tokens_topology_and_index_types(self):
        from ax_engine_sglang.ax_lattice import LatticeBuilder
        for nodes, spine, lmax, dtype in ((16, False, 99, torch.int32), (32, True, 99, torch.int64),
                                           (64, False, 2, torch.int32), (32, False, 15, torch.int64)):
            cand, lat, tail = self.lattices(42 + nodes, 1)
            obj = SimpleNamespace(n=nodes, chain_first=spine, shape=(1.55, 0.1, True, lmax),
                                  cand=cand[0].to(dtype), lat=lat[0], tail=tail[0], root=torch.tensor([7001]))
            for ties in (False, True):
                with self.subTest(nodes=nodes, spine=spine, lmax=lmax, ties=ties):
                    if ties:
                        obj.lat.zero_()
                    LatticeBuilder.run(obj)
                    self.check_single_topology(obj)

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
    def test_compiled_single_lattice_replays_new_inputs_and_ties(self):
        from ax_engine_sglang import config
        from ax_engine_sglang.ax_lattice import LatticeBuilder
        cand, lat, tail = (x.cuda() for x in self.lattices(74, 1))
        sampler = SimpleNamespace(fc1_cand=cand.int(), fc1_lat=lat, fc1_tail=tail)
        before = lat.clone()
        settings = SimpleNamespace(tree_nodes=32, tree_temp=1.55, tree_branch_penalty=0., tree_tail=True,
                                   tree_lmax=99)
        with patch.object(config, "get_config", return_value=settings):
            builder = LatticeBuilder(sampler, compile_build=True)
        self.assertTrue(torch.equal(lat, before))
        for view, source in zip((builder.cand, builder.lat, builder.tail), (sampler.fc1_cand, lat, tail)):
            self.assertEqual(view.data_ptr(), source.data_ptr())
        self.assertTrue(torch.equal(builder.retrieve_index, torch.arange(32, device="cuda")[None]))
        for i in range(3):
            if i == 1:
                lat.zero_()
            elif i == 2:
                lat[:, :, :, 1:] = float("-inf")
            builder(None, torch.tensor([37 + i], device="cuda"), None)
            self.check_single_topology(builder)
        with self.assertRaisesRegex(RuntimeError, "draft sampler changed"):
            builder.check_sampler(SimpleNamespace())
        sampler.fc1_lat = lat.clone()
        with self.assertRaisesRegex(RuntimeError, "buffers changed"):
            builder(None, builder.root, None)

    def test_lattice_bindings_detect_same_shape_and_address_with_changed_layout(self):
        cand, lat, tail = self.lattices(44, 4)
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail)
        for bs in (1, 3):
            with self.subTest(bs=bs):
                binding = self.btree.LatticeBuffers(sampler, bs)
                lat.normal_()
                binding.check()
                signature = lat.shape, lat.data_ptr()
                lat.transpose_(-2, -1)
                self.assertEqual(signature, (lat.shape, lat.data_ptr()))
                with self.assertRaisesRegex(RuntimeError, "buffers changed"):
                    binding.check()
                lat.transpose_(-2, -1)
                binding.check()

    def assert_live_builder_round(self, builder, root):
        sampler = builder.sampler
        buffers = (sampler.fc1_cand, sampler.fc1_lat, sampler.fc1_tail)
        before = tuple(buffer.clone() for buffer in buffers)
        builder(root)
        flat = torch.arange(builder.bs * builder.nodes, device=root.device)
        self.assertTrue(torch.equal(builder.retrieve_index, flat.view(builder.bs, builder.nodes)))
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

    def test_sampler_attributes_must_match_the_draft_buffers_before_capture(self):
        cand, lat, tail = self.lattices(99, 4)
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat.clone(), fc1_tail=tail,
                                  _ax_lattice_buffers=(cand, lat, tail))
        for bs in (1, 3):
            with self.assertRaisesRegex(RuntimeError, "draft buffers"):
                self.btree.LatticeBuffers(sampler, bs)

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
                    rng = torch.get_rng_state()
                    builders[bs] = self.btree.BatchedLatticeBuilder(sampler, bs, nodes, graph=False)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                for current, saved in zip((cand, lat, tail), before_construction):
                    self.assertTrue(torch.equal(current, saved))
                root = torch.arange(bs) + index * 100
                with self.subTest(nodes=nodes, batch=bs, round=index):
                    self.assert_live_builder_round(builders[bs], root)

    def test_skipping_spine_bookkeeping_preserves_nodes_and_adaptive_ranks(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for nodes, width in ((16, 16), (32, 4), (64, 16)):
                _, lat, tail = self.lattices(nodes, 3, top_k=width)
                # Cover equal scores, masked children and unreachable rows.
                lat[0].zero_()
                lat[1, :, :, 1:] = float("-inf")
                lat[2, 4, 1].fill_(float("-inf"))
                scores = self.btree.lattice_logc_batched(lat.to(device), tail.to(device))
                for options in (dict(lmax=15), dict(lmax=14), dict(chain_first=True),
                                dict(positions=8, lmax=8), dict(positions=1)):
                    with self.subTest(device=device, nodes=nodes, options=options):
                        beam = self.btree.beam_tree_batched
                        full = beam(*scores, nodes, with_rank=True, **options)
                        fast = beam(*scores, nodes, with_rank=True, need_spine=False, **options)
                        self.assertIsNone(fast[3])
                        for i in (0, 1, 2, 4):
                            self.assertTrue(torch.equal(fast[i], full[i]), i)

    def test_fused_search_checks_device_layout_and_beam_options(self):
        cand, lat, tail = self.lattices(71, 4)
        c0, logc = self.btree.lattice_logc_batched(lat, tail)
        args = dict(cand_ids=cand, c0=c0, logc=logc, anchors=torch.arange(4), nodes=32,
                    chain_first=False, positions=None, lmax=15, capability=(11, 0))
        self.assertTrue(self.btree.can_fuse_search(**args))
        for batch in (0, 1, 8, 9):
            inputs = {name: x[:1].expand(batch, *x.shape[1:]).contiguous() if torch.is_tensor(x) else x
                      for name, x in args.items()}
            self.assertEqual(self.btree.can_fuse_search(**inputs), batch in (1, 8))
        for change in [
            {"nodes": 64}, {"chain_first": True}, {"positions": 8}, {"lmax": 14},
            {"capability": (12, 0)}, {"cand_ids": cand[:, :12]}, {"c0": c0.half()},
            {"cand_ids": cand.transpose(1, 2).contiguous().transpose(1, 2)},
            {"logc": logc.transpose(-1, -2)}, {"logc": logc[:, :-1]},
            {"anchors": torch.arange(8)[::2]}, {"anchors": torch.arange(3)},
        ]:
            with self.subTest(field=next(iter(change))):
                self.assertFalse(self.btree.can_fuse_search(**{**args, **change}))
        # Enabling the feature on CPU must still use the generic implementation.
        for fused in (False, True):
            values = self.btree.build_trees(cand, c0, logc, args["anchors"], 32, fused=fused)
            if not fused:
                reference = values
            else:
                for x, y in zip(values, reference, strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and
                         torch.cuda.get_device_capability() == (11, 0), "needs Thor")
    def test_fused_search_matches_reference_on_changed_input_replay(self):
        from ax_engine_sglang import ax_btree_search

        for nodes, bs, ranked in ((32, 1, False), (16, 2, False), (32, 3, True), (32, 4, False), (16, 8, True)):
            cand, lat, tail = (x.cuda() for x in self.lattices(100 + bs, bs))
            if bs % 2 == 0:
                cand = cand.int()
            anchors = torch.arange(bs, device="cuda")

            def search(fused):
                c0, logc = self.btree.lattice_logc_batched(lat, tail, 1.55)
                return self.btree.build_trees(cand, c0, logc, anchors, nodes, with_rank=ranked, fused=fused)

            with patch.object(ax_btree_search, "build_trees", wraps=ax_btree_search.build_trees) as kernel:
                search(True)
                kernel.assert_called_once()
            c0, logc = self.btree.lattice_logc_batched(lat, tail, 1.55)
            # The runner passes logc[:, step] along with its leading stride.
            for view in (logc[:1].expand_as(logc), logc.repeat_interleave(2, 1)[:, ::2]):
                args = cand, c0, view, anchors, nodes
                expected = self.btree.build_trees(*args)
                actual = self.btree.build_trees(*args, fused=True)
                for x, y in zip(actual, expected, strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            # Inject non-finite scores after normalization too. An invalid initial
            # candidate and a NaN on a live edge have different top-k behavior.
            bad_root, bad_edges = c0.clone(), logc.clone()
            bad_root[0, 3] = float("nan")
            bad_edges[0, 0, 0, 1] = float("nan")
            bad_edges[0, 0, 1, :2] = float("inf")
            args = cand, bad_root, bad_edges, anchors, nodes
            expected = self.btree.build_trees(*args, with_rank=ranked)
            actual = self.btree.build_trees(*args, with_rank=ranked, fused=True)
            for x, y in zip(actual, expected, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = search(True)
            for step in range(8):
                anchors.add_(100)
                cand.add_(7)
                lat.normal_()
                if step == 1:
                    lat.zero_()
                elif step == 2:
                    lat[..., 1:] = float("-inf")
                elif step == 3:
                    # The first beam has 15 padded slots at N=32.
                    lat.fill_(float("-inf"))
                elif step == 4:
                    lat.round_()
                elif step == 5:
                    lat[0, 0, 0, 1] = float("nan")
                elif step == 6:
                    lat[0, 3, 4, 2] = float("nan")
                elif step == 7:
                    lat[..., :2] = float("inf")
                graph.replay()
                for x, y in zip(output, search(False), strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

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

    def test_builder_keeps_reference_on_a_failed_warmup_check(self):
        cand, lat, tail = self.lattices(315, 4)
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail)
        builder = self.btree.BatchedLatticeBuilder(sampler, 4, 32, graph=False, with_rank=True)
        reference = self.btree.build_trees
        expected_rank = builder.rank.clone()

        def changed_rank(*args, **kwargs):
            fused = kwargs.pop("fused", False)
            result = reference(*args, **kwargs)
            if fused:
                result[-1][0, 0] += 1
            return result

        with patch.object(self.btree, "_supported_search", return_value=True), \
                patch.object(self.btree, "build_trees", side_effect=changed_rank), \
                self.assertLogs(self.btree.logger, "WARNING"):
            builder.run(check_search=True)
        self.assertFalse(builder.fused_build)
        self.assertTrue(torch.equal(builder.rank, expected_rank))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and
                         torch.cuda.get_device_capability() == (11, 0), "needs Thor")
    def test_fused_single_builder_replays_first_row_only(self):
        from ax_engine_sglang import ax_btree_search, config
        from ax_engine_sglang.ax_lattice import LatticeBuilder

        cand, lat, tail = (x.cuda() for x in self.lattices(71, 4))
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail)
        for nodes in (16, 32):
            options = config.PluginConfig.from_env({"AX_BTREE_FUSED_BUILD": "1", "FC1_TREE_N": str(nodes)})
            with patch.object(config, "get_config", return_value=options), \
                    patch.object(ax_btree_search, "build_trees", wraps=ax_btree_search.build_trees) as kernel:
                builder = LatticeBuilder(sampler)
                self.assertTrue(builder.fused_build)
                self.assertEqual(builder.n, nodes)
                self.assertEqual(kernel.call_count, 2)
                for i in range(3):
                    lat.normal_()
                    if i == 1:
                        lat[0].zero_()
                    cand.add_(3)
                    builder(None, torch.tensor([i + 7], device="cuda"), None)
                    self.check_single_topology(builder)
                self.assertEqual(kernel.call_count, 2)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and
                         torch.cuda.get_device_capability() == (11, 0), "needs Thor")
    def test_fused_builder_checks_once_and_captures_the_requested_search(self):
        from ax_engine_sglang import ax_btree_search, config

        cand, lat, tail = (x.cuda() for x in self.lattices(314, 4))
        sampler = SimpleNamespace(fc1_cand=cand, fc1_lat=lat, fc1_tail=tail,
                                  _ax_lattice_buffers=(cand, lat, tail))
        for enabled, graph, nodes, expected_calls in ((True, True, 32, 2), (True, False, 32, 0),
                                                     (True, True, 64, 0), (False, True, 32, 0)):
            options = config.PluginConfig.from_env({"AX_BTREE_FUSED_BUILD": str(int(enabled))})
            with patch.object(config, "get_config", return_value=options), \
                    patch.object(ax_btree_search, "build_trees", wraps=ax_btree_search.build_trees) as kernel:
                rng = torch.cuda.get_rng_state()
                builder = self.btree.BatchedLatticeBuilder(sampler, 4, nodes, graph=graph)
                self.assertEqual(builder.fused_build, bool(expected_calls))
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))
                self.assertEqual(kernel.call_count, expected_calls)
                cand.add_(11)
                lat.normal_()
                self.assert_live_builder_round(builder, torch.arange(4, device="cuda"))
                self.assertEqual(kernel.call_count, expected_calls)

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
        self.assertEqual(backend.cached_cuda_graph_verify_query_start_loc.tolist(), [0, 32, 64])
        spec.draft_token_num = 16
        select_metadata_buffers(backend, spec)
        self.assertIs(backend.retrieve_next_token_list[1], first16)
        # No tensor is read back once the buffers are known: on a GPU that read waits for the round's
        # queued work, every round.
        with patch.object(torch.Tensor, "__int__", side_effect=AssertionError("tensor read back")), \
                patch.object(torch.Tensor, "item", side_effect=AssertionError("tensor read back")):
            for nodes in (16, 32, 32, 16):
                spec.draft_token_num = nodes
                select_metadata_buffers(backend, spec)
                self.assertEqual(backend.cached_cuda_graph_verify_query_start_loc[1].tolist(), nodes)
        # A buffer SGLang allocates anew is read once and joins the selection.
        backend.cached_cuda_graph_verify_query_start_loc = torch.arange(0, 65, 32)
        select_metadata_buffers(backend, spec)
        self.assertEqual(backend.cached_cuda_graph_verify_query_start_loc.tolist(), [0, 16, 32])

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

    def test_mask_capacity_is_checked_before_allocation(self):
        owner = SimpleNamespace()
        for size in (0, -1, 2 ** 31):
            with self.assertRaisesRegex(RuntimeError, "unsupported mask size"):
                self.btree.mask_buffer(owner, size, "cpu")
        self.assertFalse(vars(owner))

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
    def test_mask_packs_device_lengths_with_reordered_and_oversized_bounds(self):
        rng = torch.Generator().manual_seed(41)
        owner = SimpleNamespace()
        for n in (16, 32, 64):
            for bs in range(2, 9):
                anc = torch.randint(2, (bs, n, n), generator=rng).float().cuda()
                lengths = torch.tensor([0, 2049, 1, 129, 15, 17, 4096, 63])[:bs]
                for dtype, slack in ((torch.int32, 0), (torch.int64, 96)):
                    with self.subTest(nodes=n, batch=bs, dtype=dtype, slack=slack):
                        order = torch.randperm(bs, generator=rng)
                        prefix = lengths[order].to(dtype)
                        bound = prefix + torch.randint(slack + 1, (bs,), generator=rng).to(dtype)
                        rows = anc[order.cuda()]
                        expected = self.btree.tree_mask_reference(prefix, rows)
                        entries = n * (sum(bound.tolist()) + bs * n)
                        buf = self.btree.mask_buffer(owner, entries + 16, "cuda")
                        buf.fill_(True)
                        mask = self.btree.tree_mask(buf, prefix.cuda(), rows, bound)
                        self.assertEqual(mask.numel(), entries)
                        self.assertTrue(torch.equal(mask[:expected.numel()], expected))
                        self.assertTrue(buf[expected.numel():entries + 16].all().item())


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
        # 0 is no table: FC1_TREE_N at every batch size, also where a launch default would set one.
        from ax_engine_sglang.config import unresolved_table_error
        for value in ("0", " 0 "):
            off = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                        "AX_BTREE_NODES_BY_BATCH": value})
            self.assertEqual((off.btree_nodes_table, off.btree_nodes_adaptive), ((), False))
            self.assertEqual([btree_nodes(off, requests) for requests in (1, 2, 4)], [32, 32, 32])
            self.assertIsNone(unresolved_table_error(off, {"AX_BTREE_NODES_BY_BATCH": value}))
        without = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1", "AX_BTREE": "0",
                                        "AX_BTREE_NODES_BY_BATCH": "0"})     # nothing for it to need
        self.assertEqual(without.btree_nodes_table, ())
        for value in ("00", "off", "0:0"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "AX_BTREE_NODES_BY_BATCH"):
                PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                       "AX_BTREE_NODES_BY_BATCH": value})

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

    def test_adaptive_node_setting(self):
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import round_nodes
        env = {**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
               "AX_BTREE_NODES_BY_BATCH": "adaptive"}
        config = PluginConfig.from_env(env)
        self.assertTrue(config.btree_nodes_adaptive)
        self.assertEqual((config.btree_nodes_table, config.btree_nodes_margin), ((), 0.03))
        # The main runner keeps FC1_TREE_N at every size: the hooks follow the node count only for a
        # round on the private runner.
        self.assertEqual([round_nodes(config, requests, [1, 2, 4]) for requests in (1, 2, 4)], [None, None, None])
        for change, message in (({"FC1_TREE_N": "16"}, "FC1_TREE_N=32"), ({"AX_BTREE": "0"}, "needs AX_BTREE"),
                                ({"AX_CHAIN_GRAPH_WIDTHS": ""}, "AX_CHAIN_GRAPH_WIDTHS"),
                                ({"AX_BTREE_NODES_MARGIN": "2"}, "AX_BTREE_NODES_MARGIN"),
                                ({"AX_BTREE_NODES_BY_BATCH": "adaptiv"}, "requests:nodes entries")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                PluginConfig.from_env({**env, **change})
        # Each rank of a parallel launch would time its own rounds and choose its own node count.
        from ax_engine_sglang.config import server_args_error, unresolved_table_error
        self.assertIsNone(server_args_error(config, SimpleNamespace(tp_size=1, pp_size=None)))
        # the margin belongs to the adaptive setting: a launch without it does not read the variable
        self.assertEqual(PluginConfig.from_env({**BTREE_ENV, "AX_BTREE_NODES_MARGIN": "typo"}).btree_nodes_margin, 0.03)
        # The fused tree itself refuses TP and PP before the adaptive rule is reached.
        for name in ("tp_size", "pp_size"):
            self.assertIn("FC1_FUSED=1 (the fused tree) supports TP1 and PP1",
                          server_args_error(config, SimpleNamespace(**{name: 2})))
        self.assertIn("AX_BTREE_NODES_BY_BATCH=adaptive supports one GPU",
                      server_args_error(config, SimpleNamespace(dp_size=2)))
        # Launch defaults that leave AX_BTREE off refuse the setting, as they refuse a table.
        self.assertIsNone(unresolved_table_error(config, env))
        off = PluginConfig.from_env({key: value for key, value in env.items() if key != "AX_BTREE_NODES_BY_BATCH"})
        self.assertRegex(unresolved_table_error(off, env), "needs AX_BTREE")

    def test_mixed_static_widths_require_a_compatible_verify_graph_backend(self):
        from ax_engine_sglang.config import PluginConfig, server_args_error

        env = {**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1"}
        mixed = PluginConfig.from_env({**env, "AX_BTREE_NODES_BY_BATCH": "2:16"})
        uniform = PluginConfig.from_env({**env, "AX_BTREE_NODES_BY_BATCH": "2:32"})
        adaptive = PluginConfig.from_env({
            **env, "AX_BTREE_NODES_BY_BATCH": "adaptive",
            "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
        })
        for args in (
            SimpleNamespace(attention_backend="fa3"),
            SimpleNamespace(attention_backend="triton", decode_attention_backend="fa3",
                            speculative_attention_mode="decode"),
        ):
            self.assertIn("one tree width", server_args_error(mixed, args))
            self.assertIsNone(server_args_error(uniform, args))
            self.assertIsNone(server_args_error(adaptive, args))
        self.assertIsNone(server_args_error(mixed, SimpleNamespace(
            attention_backend="fa3", prefill_attention_backend="triton")))
        self.assertIsNone(server_args_error(mixed, SimpleNamespace(
            attention_backend="fa3", disable_decode_cuda_graph=True)))
        self.assertIn("FC1_BRANCH_PILOT=1", server_args_error(
            PluginConfig(tree=True), SimpleNamespace(attention_backend="fa3")))
        self.assertIsNone(server_args_error(
            PluginConfig(tree=False), SimpleNamespace(attention_backend="fa3")))

    @unittest.skipIf(torch is None, "needs torch")
    def test_the_small_tree_is_the_best_nodes_of_the_large_tree(self):
        # The adaptive node policy counts, in a 32-node round, what the 16-node tree would have committed.
        from ax_engine_sglang import ax_btree
        torch.manual_seed(0)
        B, S, M = 3, 15, 8

        def paths(depth, cand, parent, b, keep=None):
            found = set()
            for node in range(depth.shape[1]):
                if keep is not None and not keep[node]:
                    continue
                path, at = [], node
                while at >= 0:
                    path.append((int(depth[b, at]), int(cand[b, at])))
                    at = int(parent[b, at])
                found.add(tuple(reversed(path)))
            return found

        for options in ({}, {"lmax": 2}, {"chain_first": True}):
            for _ in range(20):
                c0 = torch.log_softmax(torch.randn(B, M) * 2, -1)
                logc = torch.log_softmax(torch.randn(B, S - 1, M, M) * 2, -1)
                depth, cand, parent, _, rank = ax_btree.beam_tree_batched(c0, logc, 32, with_rank=True, **options)
                small = ax_btree.beam_tree_batched(c0, logc, 16, **options)
                for b in range(B):
                    self.assertEqual(paths(*small[:3], b), paths(depth, cand, parent, b, (rank[b] < 15).tolist()))
                    self.assertEqual(sorted(rank[b].tolist()), list(range(31)))
        full = ax_btree.build_trees(torch.zeros((B, S, M), dtype=torch.long), c0, logc, torch.zeros(B, dtype=torch.long),
                                    32, with_rank=True)
        self.assertEqual((len(full), tuple(full[-1].shape), full[-1][:, 0].tolist()), (8, (B, 32), [-1] * B))

    def test_node_controller_follows_tokens_per_second(self):
        from ax_engine_sglang.policy import NodeController

        def run(controller, kept, seconds16, seconds32, rounds=1500, previous=None):
            for index in range(rounds):
                nodes = controller.choose(2)
                seconds = seconds16 if nodes == 16 else seconds32
                if index % 37 == 5:
                    seconds += 0.3                 # another request's prefill between two rounds
                size = 3 + index // 50 % 2         # the group's batch size moves; four requests take longer
                seconds *= 1.0 + 0.15 * (size - 3)
                if (nodes, size) == previous:      # the first round after a change is not timed
                    controller.observe_cost(2, nodes, seconds, size)
                if nodes == 32:                    # only a 32-node round measures both trees
                    controller.observe_kept(2, 1000, round(1000 * kept), 4)
                previous = nodes, size
            return controller.buckets[2].nodes

        def controller():
            return NodeController(16, 32, min_samples=8, margin=0.03, cooldown=10, explore=32)

        self.assertEqual(run(controller(), 0.99, 0.129, 0.135), 16)     # nearly the same tokens, shorter rounds
        self.assertEqual(run(controller(), 0.86, 0.123, 0.136), 32)     # the small tree loses too many tokens
        self.assertEqual(run(controller(), 0.98, 0.150, 0.181), 16)
        self.assertEqual(run(controller(), 0.99, 0.150, 0.152), 32)     # inside the margin: keep FC1_TREE_N
        # the workload changes under a group that had settled on 16 nodes, and back
        moving = controller()
        self.assertEqual(run(moving, 0.98, 0.150, 0.181), 16)
        self.assertEqual(run(moving, 0.80, 0.123, 0.136), 32)
        self.assertEqual(run(moving, 0.98, 0.150, 0.181), 16)
        self.assertEqual(moving.buckets[2].switches, 3)
        self.assertEqual(moving.snapshot()["buckets"][2]["nodes"], 16)
        # round times common to both node counts double: no switch, the ratio is what is kept
        steady = controller()
        self.assertEqual(run(steady, 0.90, 0.130, 0.135), 32)
        self.assertEqual(run(steady, 0.90, 0.260, 0.270), 32)
        self.assertEqual(steady.buckets[2].switches, 0)
        with self.assertRaisesRegex(ValueError, "small < large"):
            NodeController(32, 32)

    def test_node_controller_decides_on_noisy_round_times(self):
        import random
        from ax_engine_sglang.policy import NodeController

        def run(seed, keep, ratio, rounds=4000, early=1.0):
            """32-node rounds take `ratio` times a 16-node round, within 1%. One round in twenty the host
            waits for the GPU once more: that round takes 1.8 round times and the next 0.2 (on Jetson
            Thor it was about one round in two hundred). Each token after a request's first survives
            in the 16-node tree with probability `keep`. The 16-node rounds among the first hundred
            rounds take `early` times as long."""
            noise, controller, previous, owed = random.Random(seed), NodeController(16, 32), None, 0.0
            tokens = [0, 0]
            for index in range(rounds):
                nodes = controller.choose(2)
                seconds = (0.150 if nodes == 32 else 0.150 / ratio * (early if index < 100 else 1.0))
                seconds *= 1.0 + noise.uniform(-0.01, 0.01)
                if owed:
                    seconds, owed = seconds - owed, 0.0
                elif noise.random() < 0.05:
                    owed = 0.8 * seconds
                    seconds += owed
                controller.observe_cost(2, nodes, seconds, 4, nodes == previous)
                if nodes == 32:
                    large = [1 + min(15, int(noise.expovariate(0.2))) for _ in range(4)]
                    small = [1 + sum(noise.random() < keep for _ in range(count - 1)) for count in large]
                    controller.observe_kept(2, sum(large), sum(small), 4)
                    tokens[0] += sum(large)
                    tokens[1] += sum(small)
                previous = nodes
            return controller.buckets[2], controller, tokens[1] / tokens[0]

        seeds = range(30)
        # Tokens per second about 3% short of the large tree's: no run moves to the small tree, and the
        # round-time ratio is the true one although a twentieth of the rounds are a long and a short one.
        level = [run(seed, 0.89, 1.065) for seed in seeds]
        self.assertLess(max(kept * 1.065 for _, _, kept in level), 0.99)
        self.assertEqual(sum(group.switches for group, _, _ in level), 0)
        self.assertTrue(all(abs(group.cost * 1.065 - 1) < 0.005 for group, _, _ in level),
                        [round(group.cost * 1.065, 4) for group, _, _ in level])
        # Once min_samples / 2 probes say so, the group probes eight times as rarely.
        group, controller, _ = level[0]
        self.assertGreaterEqual(group.cost_samples, 2 * controller.min_probes)
        self.assertLess(controller.reasons["probe"], 300)       # 500 at four rounds in every 32
        # About 8% ahead: every run moves to the small tree once and stays there.
        ahead = [run(seed, 0.89, 1.19) for seed in seeds]
        self.assertGreater(min(kept * 1.19 for _, _, kept in ahead), 1.07)
        self.assertEqual([(group.nodes, group.switches) for group, _, _ in ahead], [(16, 1)] * len(seeds))
        self.assertTrue(all(abs(group.cost / 1.19 - 1) < 0.005 for group, _, _ in ahead))
        # The same with slow 16-node rounds among the first hundred (a server's first rounds): the group
        # keeps probing every `explore` rounds until the ratio is settled, so the later rounds outweigh them.
        late = [run(seed, 0.89, 1.19, early=1.25)[0] for seed in seeds]
        self.assertEqual([group.nodes for group in late], [16] * len(seeds))
        report = level[0][1].snapshot()["buckets"][2]
        self.assertTrue(0.002 < report["gain_error"] < 0.03 and report["probes"] >= 16, report)

    def test_node_controller_decision_clears_two_standard_errors(self):
        from ax_engine_sglang.policy import NodeController

        def run(ratios, kepts, spread=2.0, rounds=600):
            """Each probe of the small tree is three rounds that take `ratios` (in turn, one per probe) of a
            large round; each readback finds the shares `kepts` (in turn) of the tokens kept."""
            controller = NodeController(16, 32)
            controller.SPREAD = spread
            for _ in range(3):
                controller.observe_cost(2, 32, 0.100, 4)
            for index in range(rounds):
                if controller.choose(2) == 16 and controller.buckets[2].nodes == 16:
                    break
                controller.observe_cost(2, 16, 0.0, 4, False)
                for _ in range(3):
                    controller.observe_cost(2, 16, 0.100 * ratios[index % len(ratios)], 4)
                controller.observe_kept(2, 1000, round(1000 * kepts[index % len(kepts)]), 8)
            return controller, controller.buckets[2]

        # Round times that scatter: a mean ratio of 0.90 with 0.95 of the tokens kept is a gain of 1.056,
        # above the margin, but two standard errors of it are not.
        controller, group = run((0.80, 1.00), (0.95,))
        self.assertEqual((group.nodes, group.switches), (32, 0))
        self.assertAlmostEqual(controller.gain(group), 0.95 / 0.90, delta=0.02)
        self.assertEqual(group.cost_samples, 599)                   # a probe is one sample, not three
        self.assertLess(controller.gain(group, -2.0), 1.03)
        self.assertGreater(controller.gain(group, 2.0), 1.03)       # not settled either: it keeps probing
        self.assertGreater(controller.reasons["probe"], 60)         # four rounds in every 32 to 34
        settled = run((0.99, 1.01), (0.95,))[0]                     # 16 nodes is clearly not better: every 256
        self.assertLess(settled.reasons["probe"], 30)
        self.assertEqual(run((0.80, 1.00), (0.95,), spread=0.0)[1].nodes, 16)     # the rule is what holds it
        self.assertEqual(run((0.89, 0.91), (0.95,))[1].nodes, 16)                 # the same mean, measured well
        # The share kept scatters instead: 0.925 over a ratio of 0.885 is a gain of 1.045.
        controller, group = run((0.885,), (0.85, 1.00))
        self.assertEqual(group.nodes, 32)
        self.assertAlmostEqual(controller.gain(group), 0.925 / 0.885, delta=0.02)
        self.assertEqual(run((0.885,), (0.85, 1.00), spread=0.0)[1].nodes, 16)
        controller, group = run((0.885,), (0.92, 0.93))
        self.assertEqual(group.nodes, 16)
        # After the switch the ratio is the reciprocal with the same relative error, and the group has
        # to measure the new arrangement before its samples count as settled.
        self.assertAlmostEqual(group.cost, 1 / 0.885, places=3)
        self.assertEqual((group.cost_samples, controller.min_probes), (8, 8))
        before = run((0.89, 0.91), (0.95,), rounds=40)
        self.assertEqual(before[1].nodes, 32)
        error = before[0].error(before[1])
        before[1].cost_var /= before[1].cost ** 4
        before[1].cost = 1.0 / before[1].cost
        self.assertAlmostEqual(before[0].error(before[1]), error, places=4)

    def test_node_controller_switch_bookkeeping(self):
        from ax_engine_sglang.policy import NodeController

        def probe(controller, nodes, ratio, base=0.100):
            controller.observe_cost(2, nodes, 0.0, 4, False)        # its first round follows another node count
            for _ in range(3):
                controller.observe_cost(2, nodes, base * ratio, 4)

        def measured(nodes=32, **kw):
            controller = NodeController(16, 32, min_samples=8, explore=1000, **kw)
            group = controller._bucket(2)
            group.nodes = nodes
            for _ in range(3):
                controller.observe_cost(2, nodes, 0.100, 4)
            return controller, group

        # A probe that ended with the last round counts in the decision that follows it. Two probes at
        # 0.80 of a large round would move the group; the third, at 1.40, says they were not the rule.
        controller, group = measured(cooldown=0)
        controller.observe_kept(2, 1000, 950, 8)
        for ratio in (0.80, 0.80, 1.40):
            probe(controller, 16, ratio)
        self.assertEqual(group.cost_samples, 2)                     # the third probe is still open
        self.assertEqual((controller.choose(2), group.switches, group.cost_samples), (32, 0, 3))
        self.assertAlmostEqual(group.cost, 1.0)

        # A switch: the ratio and its spread become those of the reciprocal, the round times those of the
        # new node count, the ratio's weight is cut to min_probes, and `cooldown` rounds pass before the next.
        controller, group = measured(cooldown=50)
        controller.observe_kept(2, 1000, 950, 8)
        for index in range(12):
            probe(controller, 16, (0.84, 0.86)[index % 2])
        controller.observe_cost(2, 32, 0.100, 4, False)
        cost, spread, error = group.cost, group.cost_var, controller.error(group)
        self.assertTrue(group.cost_samples == 12 and spread > 0 and error > 0)
        chosen = [controller.choose(2) for _ in range(51)]
        self.assertEqual((chosen, group.switches), ([32] * 50 + [16], 1))
        self.assertAlmostEqual(group.cost, 1 / cost)
        self.assertAlmostEqual(group.cost_var, spread / cost ** 4)
        # 2 probes of weight left, and a spread about a mean is one sample short
        self.assertAlmostEqual(controller.error(group), error * ((12 - 1) / (2 - 1)) ** 0.5, places=4)
        self.assertEqual((group.cost_samples, controller.min_probes), (2, 2))
        self.assertAlmostEqual(group.recent[4], 0.100 * cost)
        group.cost = 0.5                                            # the large tree is now twice as fast
        chosen = [controller.choose(2) for _ in range(51)]
        self.assertEqual((chosen, group.switches, controller.reasons["cooldown"]), ([16] * 50 + [32], 2, 100))

        # Back to the large tree on the estimate alone: a gain of 0.957 with a standard error of 10%.
        controller, group = measured(nodes=16, cooldown=0)
        controller.observe_kept(2, 1000, 870, 8)
        for ratio in (0.9, 1.3, 0.9, 1.3):
            probe(controller, 32, ratio)
        controller._end_probe(group)
        self.assertAlmostEqual(controller.gain(group), 0.87 * 1.1, places=3)
        self.assertGreater(controller.gain(group, 2.0), 1.0)
        self.assertEqual((controller.choose(2), group.switches), (32, 1))

        # A gain of 0.98 is short of the large tree's but inside the margin: the group stays.
        controller, group = measured(nodes=16, cooldown=0)
        controller.observe_kept(2, 1000, 980, 8)
        for _ in range(4):
            probe(controller, 32, 1.0)
        self.assertEqual((controller.choose(2), group.switches, controller.reasons["hold"]), (16, 0, 1))
        self.assertAlmostEqual(controller.gain(group), 0.98)
        # The margin is a ratio either way: below 1 / 1.03 it goes back, at 0.9705 already.
        controller, group = measured(nodes=16, cooldown=0)
        controller.observe_kept(2, 10000, 9705, 8)
        for _ in range(4):
            probe(controller, 32, 1.0)
        self.assertEqual((controller.choose(2), group.switches), (32, 1))
        # The probe minimum is min_samples / 4 rounded up.
        self.assertEqual([NodeController(16, 32, min_samples=n).min_probes for n in (4, 8, 11, 12, 32)], [2, 2, 3, 3, 8])
        self.assertEqual(NodeController(16, 32, explore=2, probe=4).explore, 8)     # room for a probe and a round after it
        # After a switch the first round time has no round before it to agree with.
        controller, group = measured(cooldown=0)
        controller.observe_kept(2, 1000, 990, 8)
        for _ in range(4):
            probe(controller, 16, 0.8)
        controller.observe_cost(2, 32, 0.100, 4, False)
        controller.observe_cost(2, 32, 0.100, 4)
        self.assertEqual((controller.choose(2), group.prior), (16, None))

        # Nothing is decided before the share kept has min_samples requests and the round time
        # min_probes probes, however large the gain.
        controller, group = measured(cooldown=0)
        controller.observe_kept(2, 1000, 990, 7)
        for _ in range(4):
            probe(controller, 16, 0.5)
        controller._end_probe(group)
        self.assertEqual((controller.gain(group), controller.choose(2), controller.reasons["warmup"]), (0.0, 32, 1))
        controller.observe_kept(2, 1000, 990, 1)
        self.assertAlmostEqual(controller.gain(group), 1.98)
        group.cost_samples = controller.min_probes - 1
        self.assertEqual(controller.gain(group), 0.0)

        # A group on the large tree whose small tree is clearly no better probes every `explore` rounds
        # until 2 * min_probes probes say so, and every 8 * explore after that.
        def probe_starts(probes, rounds=600):
            controller = NodeController(16, 32, min_samples=8, explore=32)
            group = controller._bucket(2)
            controller.observe_kept(2, 1000, 900, 8)
            group.cost, group.cost_samples, group.rounds = 1.0, probes, 10 ** 4
            group.last_probe = group.rounds
            starts = sum(controller.choose(2) == 16 for _ in range(rounds)) // controller.probe
            group.kept_samples = 10 ** 4        # the token window is full: only an open decision counts every round
            return starts, controller.counted(2)
        self.assertEqual((probe_starts(3), probe_starts(4)), ((18, False), (2, True)))

        # An interval with no running request is no round time, and the round after it has no round to
        # agree with.
        controller, group = measured()
        for seconds in (5.0, 0.300, 0.300):
            controller.observe_cost(2, 32, seconds, 4)
        self.assertEqual(controller.reasons["cost_dropped"], 1)
        self.assertAlmostEqual(group.recent[4], 0.100 + (0.300 - 0.100) * (1 - 0.75 ** 2))

        # The spread of the share kept is per request: a readback of eight times the requests, as far
        # from the mean as that many requests scatter (a third as far), leaves it where it was.
        controller, group = measured()
        for _ in range(2):
            probe(controller, 16, 0.90)
        controller._end_probe(group)
        for index in range(200):
            controller.observe_kept(2, 1000, (900, 960)[index % 2], 8)
        error = controller.error(group)
        controller.observe_kept(2, 8000, 7525, 64)
        self.assertTrue(0.004 < error < 0.012 and abs(controller.error(group) / error - 1) < 0.1,
                        (error, controller.error(group)))

        # Two readbacks give the same spread in either order: 8 requests that kept 75% and 32 that kept all.
        spreads = []
        for first, second in (((800, 600, 8), (3200, 3200, 32)), ((3200, 3200, 32), (800, 600, 8))):
            controller = NodeController(16, 32)
            controller.observe_kept(2, *first)
            controller.observe_kept(2, *second)
            spreads.append(controller.buckets[2].kept_var)
        self.assertAlmostEqual(spreads[0], 0.25 ** 2 * 8 * 32 / 40)
        self.assertAlmostEqual(spreads[1], spreads[0])
        for first, second in (((1024, 768, 512), (256, 256, 128)), ((256, 256, 128), (1024, 768, 512))):
            controller = NodeController(16, 32)                     # more requests than the token window holds
            controller.observe_kept(2, *first)
            controller.observe_kept(2, *second)
            self.assertAlmostEqual(controller.buckets[2].kept_var, 0.25 ** 2 * 256 * 128 / 384)

    def test_node_controller_warm_up_ends_and_wide_ratios_count(self):
        from ax_engine_sglang.policy import NodeController
        # No round is ever timed (as when the batch size changes on every round). The group leaves
        # the fast warm-up and holds FC1_TREE_N, with a probe every 8 * explore rounds.
        stuck = NodeController(16, 32, min_samples=8, cooldown=10, explore=32)
        chosen = []
        for index in range(2000):
            chosen.append(stuck.choose(2))
            stuck.observe_kept(2, 1000, 950, 4)
        self.assertEqual([index + 1 for index in range(30) if chosen[index] == 16],
                         [8, 9, 10, 11, 17, 18, 19, 20, 27, 28, 29, 30])     # the gap grows by 0, 1, 2 in turn
        late = [index + 1 for index in range(1000, 2000) if chosen[index] == 16]
        starts = late[::4]
        self.assertEqual(late, [start + step for start in starts for step in range(4)])    # four rounds each
        self.assertTrue(all(256 <= b - a <= 258 for a, b in zip(starts, starts[1:])) and len(starts) in (3, 4))
        self.assertEqual((stuck.buckets[2].nodes, stuck.gain(stuck.buckets[2])), (32, 0.0))
        # A small tree that is 2.5 times as fast is measured, not dropped as an outlier.
        fast = NodeController(16, 32, min_samples=8, cooldown=10, explore=32)
        previous = None
        for _ in range(400):
            nodes = fast.choose(2)
            if nodes == previous:
                fast.observe_cost(2, nodes, 0.004 if nodes == 16 else 0.010, 3)
            if nodes == 32:
                fast.observe_kept(2, 1000, 950, 4)
            previous = nodes
        self.assertEqual(fast.buckets[2].nodes, 16)
        self.assertNotIn("cost_dropped", fast.reasons)
        # No ratio is too far from 1 to count: the 32-node rounds of this group became four times faster
        # than its 16-node rounds.
        for _ in range(3000):
            nodes = fast.choose(2)
            if nodes == previous:
                fast.observe_cost(2, nodes, 0.004 if nodes == 16 else 0.001, 3)
            if nodes == 32:
                fast.observe_kept(2, 1000, 950, 4)
            previous = nodes
        self.assertEqual(fast.buckets[2].nodes, 32)
        # A round time counts when it agrees with the one before it. A round in which the host waited
        # once more for the GPU (303 ms, then 33 ms) leaves the round time alone; neither half is kept.
        pairs = NodeController(16, 32, min_samples=8)
        for seconds in (0.167, 0.167, 0.168, 0.303, 0.033, 0.167, 0.166):
            pairs.observe_cost(2, 32, seconds, 8)
        self.assertAlmostEqual(pairs.buckets[2].recent[8], 0.167, places=3)
        self.assertEqual(pairs.reasons["cost_dropped"], 3)        # 303 ms, 33 ms and the round after them
        # Within 10% either way is agreement, 11% is not.
        edge = NodeController(16, 32)
        for seconds in (0.100, 0.109, 0.100, 0.111):
            edge.observe_cost(2, 32, seconds, 8)
        self.assertEqual(edge.reasons, {"cost_dropped": 1})
        self.assertAlmostEqual(edge.buckets[2].recent[8], 0.100 + 0.009 * 0.25 * 0.75)
        # Rounds that agree at a new round time move it there, a quarter of the way each.
        for seconds in (0.250, 0.251, 0.250, 0.250, 0.250, 0.250, 0.250, 0.250):
            pairs.observe_cost(2, 32, seconds, 8)
        self.assertGreater(pairs.buckets[2].recent[8], 0.24)
        # A round that does not follow one like it is not compared with the round before it.
        before = dict(pairs.buckets[2].recent)
        pairs.observe_cost(2, 32, 0.250, 8, False)
        pairs.observe_cost(2, 32, 0.400, 8)
        pairs.observe_cost(2, 32, 0.250, 7)                         # another batch size
        self.assertEqual((pairs.buckets[2].recent, pairs.reasons["cost_dropped"]), (before, 4))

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
        info = SimpleNamespace(facts=SimpleNamespace(
            custom_logit_processor=kw.pop("custom", False), all_greedy=kw.pop("greedy", True), need_min_p=False),
            sampling_mask_batch_indices=kw.pop("mask", None))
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
                                          (2, True, {"has_grammar": True}, "chain"),
                                          (1, True, {"custom": True}, "chain"),
                                          (1, True, {"mask": torch.tensor([0])}, "chain"),
                                          (2, True, {"mask": torch.tensor([1])}, "chain")):
            with self.subTest(requests=requests, ready=ready, kw=kw):
                self.assertEqual(chain.choose(worker, self.batch(requests, **kw), draft_features_ready=ready), kind)
        stats = chain.current_runtime().stats
        self.assertEqual((stats["tree"], stats["btree"], stats["chain"]), (1, 2, 7))
        # Four rounds wanted a tree; the one whose draft features were not ready ran as a chain.
        self.assertEqual((stats["tree_eligible"], stats["tree_fallback"]), (4, {"no_sampler": 1}))
        chain.current_runtime().kind = "btree"
        self.assertFalse(chain.is_tree())     # the fused one-request hooks decline a batched round

    def test_tree_fallback_is_counted_by_reason_and_logged_once(self):
        chain = self.chain
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=None)),
                                 _draft_sampler=object())
        with patch("builtins.print") as printed:
            for _ in range(3):
                self.assertEqual(chain.choose(worker, self.batch(1), draft_features_ready=False), "chain")
            worker._draft_sampler = None
            self.assertEqual(chain.choose(worker, self.batch(2), draft_features_ready=False), "chain")
            # A round the policy keeps on the chain is not a fallback.
            self.assertEqual(chain.choose(worker, self.batch(5), draft_features_ready=False), "chain")
        stats = chain.current_runtime().stats
        self.assertEqual(stats["tree_eligible"], 4)
        self.assertEqual(stats["tree_fallback"], {"eager_draft": 3, "no_sampler": 1})
        self.assertEqual((stats["tree"], stats["btree"], stats["chain"]), (0, 0, 5))
        messages = [call.args[0] for call in printed.call_args_list]
        self.assertEqual(len(messages), 2)
        self.assertIn("without its CUDA graph", messages[0])
        self.assertIn("no folded sampler", messages[1])
        self.assertIn("(round 1, 1 requests)", messages[0])     # the round number dumps and traces use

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

    def test_adaptive_nodes_pick_the_runner_and_count_both_trees(self):
        from ax_engine_sglang.config import PluginConfig
        chain = self.chain
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1",
                                        "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8", "AX_BTREE_NODES_BY_BATCH": "adaptive",
                                        "AX_ADAPTIVE_MIN_SAMPLES": "2", "AX_ADAPTIVE_EXPLORE": "2"})
        main = SimpleNamespace(captured_req_width=32, capture_bs=[1, 2, 4], attn_backend="main-backend")
        small = SimpleNamespace(captured_req_width=16, capture_bs=[2, 4], attn_backend="small-backend",
                                _ax_backend_name="triton")
        runner = SimpleNamespace(attn_backend="main-backend", decode_cuda_graph_runner=main)
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner), _ax_tree_runner=small,
                                 block_size=16)
        with patch.object(chain, "_CONFIG", config), patch.object(chain, "_NODES_ADAPTIVE", True):
            chain.begin_round(worker)
            state = chain.current_runtime()     # the worker's own state from here on
            seen = []
            for _ in range(12):
                chain.begin_round(worker)
                self.assertEqual((runner.attn_backend, runner.decode_cuda_graph_runner), ("main-backend", main))
                self.assertEqual(chain.choose(worker, self.batch(3), draft_features_ready=True), "btree")
                seen.append((state.tree_nodes, runner.decode_cuda_graph_runner is small, state.node_pending))
            # warm-up: four rounds in a row on the 16-node runner out of every eight
            self.assertEqual(seen, ([(None, False, (2, 32, 3))] * 7 + [(16, True, (2, 16, 3))] * 4
                                    + [(None, False, (2, 32, 3))]))
            # a round is timed only when the round before it ran the same node count and batch size
            with patch.object(state.node_controller, "observe_cost") as timed:
                for requests in (3, 3, 4, 2, 3, 1, 3, 3):
                    chain.begin_round(worker)
                    chain.choose(worker, self.batch(requests), draft_features_ready=True)
                chain.begin_round(worker)
            # Rounds 13 and 14 follow a 32-node round of three requests. The round of four requests (same
            # group), the round after two requests and the one after a single request are not timed.
            # The last two rounds are a probe, timed from its second round.
            self.assertEqual([call.args for call in timed.call_args_list if call.args[4]],
                             [(2, 32, ANY, 3, True), (2, 32, ANY, 3, True), (2, 16, ANY, 3, True)])
            self.assertEqual(len(timed.call_args_list), 8)       # the other five rounds only end a run
            # one request stays a 32-node tree on the main runner
            chain.begin_round(worker)
            self.assertEqual(chain.choose(worker, self.batch(1), draft_features_ready=True), "tree")
            self.assertEqual((state.tree_nodes, runner.decode_cuda_graph_runner), (None, main))
            # A 32-node round of two requests: request 0 accepted nodes 0, 3, 9 (ranks -1, 14, 15) and commits
            # 3 tokens, 2 with 16 nodes: rank 14 is the last node of the 16-node tree, rank 15 the first one
            # outside it. Request 1 accepted nodes 0 and 1 (ranks -1, 0) and commits 2 either way.
            rank = torch.full((2, 32), 30)
            rank[:, 0] = -1
            rank[0, 3], rank[0, 9], rank[1, 1] = 14, 15, 0
            accept = torch.tensor([[0, 3, 9, -1], [32, 33, -1, -1]])
            with patch.object(chain, "_NODE_READBACK", 2):
                state.node_rounds, state.node_pending = 0, (2, 32, 2)
                chain.record_nodes(rank, accept, torch.tensor([3, 2]))
                self.assertEqual((state.node_sums[2].tolist(), state.node_counts[2]), ([5, 4], 2))
                state.node_pending = (2, 16, 2)
                chain.record_nodes(None, accept, torch.tensor([2, 2]))     # a 16-node round measures nothing
                self.assertEqual((state.node_sums[2].tolist(), state.node_counts[2]), ([5, 4], 2))
                state.node_pending = (2, 32, 2)
                chain.record_nodes(rank, accept, torch.tensor([3, 2]))
            self.assertEqual((state.node_sums.sum().item(), sum(state.node_counts)), (0, 0))
            group = state.node_controller.buckets[2]
            self.assertEqual((group.kept_samples, group.large, group.small), (4, 2.5, 2.0))
            self.assertEqual(state.stats["adaptive_nodes"]["buckets"][2]["kept"], 0.8)

            # On a GPU the sums travel by a non-blocking copy and are taken when its event has passed.
            class Event:
                done = False

                def query(self):
                    return self.done

            event = Event()
            state.node_host = torch.tensor([[0, 0]] * 2 + [[12, 9]] + [[0, 0]] * 3)
            state.node_copy = (event, [0, 0, 4, 0, 0, 0])
            state.node_pending = None
            chain.begin_round(worker)
            self.assertEqual(group.kept_samples, 4)       # the copy has not landed: nothing is read
            event.done = True
            chain.begin_round(worker)
            self.assertEqual((group.kept_samples, state.node_copy), (8, None))
            self.assertAlmostEqual(group.small / group.large, (2.0 + 2.25) / (2.5 + 3.0))
            # A group settled on 32 nodes whose token window is full counts one round in eight on average, at
            # most 15 rounds apart; on 16 nodes it counts every 32-node round again (those are its probes).
            with patch.dict(state.node_controller.buckets):
                full = state.node_controller._bucket(5)
                full.kept_samples, full.settled = 10 ** 6, True
                before, counted, gaps = state.node_rounds, [], []
                for index in range(100 * chain._NODE_SAMPLE):
                    state.node_pending = (5, 32, 2)
                    chain.record_nodes(rank, accept, torch.tensor([3, 2]))
                    if state.node_rounds - before > len(counted):
                        counted.append(index)
                gaps = {b - a for a, b in zip(counted, counted[1:])}
                self.assertTrue(80 <= len(counted) <= 125 and gaps <= set(range(1, 16)) and len(gaps) > 8,
                                (len(counted), sorted(gaps)))
                full.nodes, before = 16, state.node_rounds
                for _ in range(3):
                    state.node_pending = (5, 32, 2)
                    chain.record_nodes(rank, accept, torch.tensor([3, 2]))
                self.assertEqual(state.node_rounds - before, 3)
                # Each group keeps its own count: two full groups that take turns both get counted.
                other = state.node_controller._bucket(4)
                other.kept_samples, other.settled, full.nodes = 10 ** 6, True, 32
                state.node_seen.clear()
                counted = {4: 0, 5: 0}
                for index in range(40 * chain._NODE_SAMPLE):
                    turn, before = 4 + index % 2, state.node_rounds
                    state.node_pending = (turn, 32, 2)
                    chain.record_nodes(rank, accept, torch.tensor([3, 2]))
                    counted[turn] += state.node_rounds - before
                self.assertTrue(all(12 <= number <= 30 for number in counted.values()), counted)
                state.node_sums[4].zero_()
                state.node_counts[4] = 0
                state.node_sums[5].zero_()
                state.node_counts[5] = 0
            self.assertFalse(state.node_controller.counted(2))       # the group of this test is far from full
            # While a copy is in flight no second one starts: the rounds keep adding to the device sums,
            # the buffer of the first copy is left alone, and the next read after it landed takes them all.
            event.done = False
            state.node_host = torch.tensor([[0, 0]] * 2 + [[10, 8]] + [[0, 0]] * 3)
            state.node_copy = (event, [0, 0, 4, 0, 0, 0])
            with patch.object(chain, "_NODE_READBACK", 2):
                state.node_rounds = 0
                for _ in range(5):
                    state.node_pending = (2, 32, 2)
                    chain.record_nodes(rank, accept, torch.tensor([3, 2]))
                    chain.begin_round(worker)
                self.assertEqual((state.node_sums[2].tolist(), state.node_counts[2], state.node_host[2].tolist(),
                                  group.kept_samples), ([25, 20], 10, [10, 8], 8))
                event.done = True
                chain.begin_round(worker)
                self.assertEqual((group.kept_samples, state.node_copy), (12, None))
                state.node_pending = (2, 32, 2)
                chain.record_nodes(rank, accept, torch.tensor([3, 2]))
            self.assertEqual((group.kept_samples, state.node_sums.sum().item(), sum(state.node_counts)), (24, 0, 0))
        chain.begin_round(worker)

    def test_private_tree_runner_takes_the_batched_graph_sizes(self):
        with patch.object(self.chain, "_MAIN_BS", 4):
            self.assertEqual(self.chain.batched_graph_sizes([1, 2, 3, 4, 8]), [2, 3, 4])
            # --cuda-graph-bs-decode 1 8 with AX_BTREE=4: no size for the private runner to capture,
            # which the launch refuses before building it
            self.assertEqual(self.chain.batched_graph_sizes([1, 8]), [])
            self.assertEqual(self.chain.batched_graph_sizes(None), [])
            graphs = SimpleNamespace(capture_bs=[1])
            worker = SimpleNamespace(target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(decode_cuda_graph_runner=graphs)))
            with patch.object(self.chain, "_NODES_ADAPTIVE", True), patch.object(self.chain, "_TREE", True), \
                    self.assertRaisesRegex(RuntimeError, "needs a decode graph size between 2 and AX_BTREE=4"):
                self.chain._build_tree_runner(worker, None)
            self.assertIsNone(worker._ax_tree_runner)
            self.chain._build_tree_runner(worker, None)       # the option is off: nothing is built
            self.assertIsNone(worker._ax_tree_runner)

    @unittest.skipIf(torch is None or not torch.cuda.is_available(), "needs CUDA")
    def test_token_sums_reach_the_controller_without_a_blocking_read(self):
        from ax_engine_sglang.config import PluginConfig
        chain = self.chain
        config = PluginConfig.from_env({**BTREE_ENV, "FC1_TREE_N": "32", "FC1_FUSED": "1", "AX_CHAIN_WIDTH": "8",
                                        "AX_CHAIN_GRAPH_WIDTHS": "8", "AX_BTREE_NODES_BY_BATCH": "adaptive"})
        runner = SimpleNamespace(attn_backend="main-backend", decode_cuda_graph_runner=None)
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner), block_size=16)
        rank = torch.full((2, 32), 30, device="cuda")
        rank[:, 0] = -1
        rank[0, 3], rank[0, 9], rank[1, 1] = 2, 20, 0
        accept = torch.tensor([[0, 3, 9, -1], [32, 33, -1, -1]], device="cuda")
        with patch.object(chain, "_CONFIG", config), patch.object(chain, "_NODES_ADAPTIVE", True):
            chain.begin_round(worker)
            state = chain.current_runtime()
            committed = torch.tensor([3, 2], device="cuda")

            def no_read(name):
                original = getattr(torch.Tensor, name)

                def guarded(tensor, *args, **kwargs):
                    if tensor.is_cuda:
                        raise AssertionError(f"{name} waits for the GPU")
                    return original(tensor, *args, **kwargs)
                return patch.object(torch.Tensor, name, guarded)

            # Nothing in a round reads a device tensor on the host, which would wait for the verify.
            with no_read("tolist"), no_read("item"), no_read("cpu"), no_read("__int__"), no_read("numpy"), \
                    patch.object(torch.cuda, "synchronize", side_effect=AssertionError("waits for the GPU")):
                for _ in range(chain._NODE_READBACK):
                    state.node_pending = (2, 32, 2)
                    chain.record_nodes(rank, accept, committed)
                # the copy left with its own counts; the device sums start again from zero
                self.assertEqual((state.node_copy[1][2], state.node_counts[2]), (2 * chain._NODE_READBACK, 0))
                state.node_pending = (2, 32, 2)
                chain.record_nodes(rank, accept, committed)     # beside the copy in flight
            torch.cuda.synchronize()
            chain.begin_round(worker)
            group = state.node_controller.buckets[2]
            self.assertEqual((group.kept_samples, group.large, group.small, state.node_copy),
                             (2 * chain._NODE_READBACK, 2.5, 2.0, None))
            self.assertEqual((state.node_sums[2].tolist(), state.node_counts[2]), ([5, 4], 2))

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
