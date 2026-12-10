"""One rollback contract for patch modules that install once."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute


class InstallOnceTests(unittest.TestCase):
    def test_a_failed_install_can_be_retried_and_a_second_success_is_a_no_op(self):
        module = ModuleType("ax_install_once_probe")
        module._installed = False
        calls = []
        target = SimpleNamespace(value=0)

        def install():
            if already_installed(module):
                return
            with installation():
                calls.append("run")
                patch_attribute(target, "value", target.value + 1)
                if len(calls) == 1:
                    raise RuntimeError("boom")
                mark_installed(module)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            install()
        self.assertEqual(target.value, 0)
        self.assertFalse(already_installed(module))
        install()
        self.assertEqual(target.value, 1)
        self.assertTrue(module._installed)
        install()
        self.assertEqual(calls, ["run", "run"])
        self.assertEqual(target.value, 1)

    def test_the_flag_rolls_back_with_the_patch_set(self):
        module = ModuleType("ax_install_flag_probe")
        module._installed = False
        target = SimpleNamespace(value="original")
        with self.assertRaisesRegex(RuntimeError, "later"):
            with installation():
                patch_attribute(target, "value", "patched")
                mark_installed(module)
                raise RuntimeError("later")
        self.assertFalse(module._installed)
        self.assertEqual(target.value, "original")

    def test_a_named_flag_does_not_count_as_the_default_install(self):
        module = ModuleType("ax_install_named_probe")
        module._installed = False
        module._tree_installed = False
        mark_installed(module, "_tree_installed")
        self.assertFalse(already_installed(module))
        self.assertTrue(already_installed(module, "_tree_installed"))

    def test_without_installation_a_failed_body_keeps_earlier_patches(self):
        module = ModuleType("ax_install_noscope_probe")
        module._installed = False
        target = SimpleNamespace(value="original")

        def install():
            if already_installed(module):
                return
            patch_attribute(target, "value", "patched")
            raise RuntimeError("mid")

        with self.assertRaisesRegex(RuntimeError, "mid"):
            install()
        self.assertEqual(target.value, "patched")
        self.assertFalse(already_installed(module))

    def test_btree_graph_install_wraps_the_backend_once(self):
        from ax_engine_sglang import ax_btree_graph

        class Backend:
            def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
                return "native"

        native = Backend.init_forward_metadata_out_graph
        fake = SimpleNamespace(GDNAttnBackend=Backend)
        name = "sglang.srt.layers.attention.linear.gdn_backend"
        with patch.dict(sys.modules, {name: fake}), patch.object(ax_btree_graph, "_installed", False):
            ax_btree_graph.install()
            wrapped = Backend.init_forward_metadata_out_graph
            self.assertIsNot(wrapped, native)
            ax_btree_graph.install()
            self.assertIs(Backend.init_forward_metadata_out_graph, wrapped)
            self.assertTrue(ax_btree_graph._installed)

    def test_ax_draft_refuses_a_second_directory(self):
        from ax_engine_sglang import ax_draft

        with patch.object(ax_draft, "_installed", True), patch.object(ax_draft, "_installed_directory", "/checkpoints/a"):
            ax_draft.install("/checkpoints/a")
            with self.assertRaisesRegex(RuntimeError, "refusing /checkpoints/b"):
                ax_draft.install("/checkpoints/b")

    def test_ax_draft_is_explicitly_unsupported_on_v1(self):
        from ax_engine_sglang import ax_draft

        with patch.object(ax_draft, "_installed", False), patch.object(ax_draft, "check_sglang", return_value="1.0.0"):
            with self.assertRaisesRegex(RuntimeError, "not supported on SGLang 1.0.0"):
                ax_draft.install("/checkpoints/a")
        self.assertFalse(ax_draft._installed)

    def test_btree_graph_failure_after_the_wrap_rolls_the_patch_back(self):
        from ax_engine_sglang import ax_btree_graph

        class Backend:
            def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
                return "native"

        native = Backend.init_forward_metadata_out_graph
        fake = SimpleNamespace(GDNAttnBackend=Backend)
        name = "sglang.srt.layers.attention.linear.gdn_backend"
        with patch.dict(sys.modules, {name: fake}), patch.object(ax_btree_graph, "_installed", False), \
                patch("ax_engine_sglang.ax_btree_graph.mark_installed", side_effect=RuntimeError("mid")):
            with self.assertRaisesRegex(RuntimeError, "mid"):
                ax_btree_graph.install()
        self.assertIs(Backend.init_forward_metadata_out_graph, native)
        self.assertFalse(ax_btree_graph._installed)


if __name__ == "__main__":
    unittest.main()
