"""The static SGLang check reports each kind of upstream change the plugin depends on."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from check_sglang_anchors import check

UPSTREAM = '''
from sglang.base import Base

def build(kind):
    return kind

class Worker(Base):
    size = 4

    @property
    def width(self):
        return self.size

    def run(self, rows):
        total = rows + 1
        return total
'''
PLUGIN = '''
from functools import partial
from compat import rebuild_function

OLD = "total = rows + 1"
_rebuild = partial(rebuild_function, feature="X")

def install():
    from sglang import worker
    from sglang.worker import Worker, build
    native = Worker.run, Worker.inherited, worker.build, Worker._ax_mark
    return rebuild_function(Worker, "run", ((OLD, "total = rows", 1),), feature="X")

def install_partial():
    from sglang.worker import Worker
    return _rebuild(Worker, "run", [(OLD, "total = rows", 1)])
'''


class AnchorTests(unittest.TestCase):
    def errors(self, upstream=UPSTREAM, plugin=PLUGIN):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sglang").mkdir()
            (root / "plugin").mkdir()
            (root / "sglang" / "__init__.py").write_text("")
            (root / "sglang" / "base.py").write_text("class Base:\n    def inherited(self):\n        pass\n")
            (root / "sglang" / "worker.py").write_text(upstream)
            (root / "plugin" / "patch.py").write_text(plugin)
            errors, counts = check(root, root / "plugin")
        self.assertGreater(counts["imports"], 0)
        return errors

    def test_matching_source_passes(self):
        self.assertEqual(self.errors(), [])

    def test_upstream_changes_are_reported(self):
        for old, new, message in (
                ("def build(", "def make(", "sglang.worker has no build"),
                ("class Worker(Base)", "class Worker", "Worker has no inherited"),
                ("def run(", "def go(", "Worker has no run"),
                ("rows + 1", "rows + 2", "0 matches")):
            with self.subTest(new=new):
                self.assertIn(message, "\n".join(self.errors(UPSTREAM.replace(old, new))))

    def test_edits_through_a_partial_are_counted(self):
        errors = self.errors(UPSTREAM.replace("rows + 1", "rows + 2"))
        self.assertEqual(sum("0 matches" in error for error in errors), 2)

    def test_an_edit_that_breaks_the_syntax_is_reported(self):
        errors = self.errors(plugin=PLUGIN.replace('"total = rows"', '"total = ("'))
        self.assertIn("does not compile", errors[0])

    def test_removed_runtime_names_are_reported_even_when_a_getattr_has_a_default(self):
        plugin = PLUGIN + """
SLOT = "use_state_pool"

def probe(info, worker):
    worker.run(obsolete_keyword=1)
    getattr(info, SLOT, False)
    hasattr(info, "old_flag")
    patch_attribute(worker, "removed_method", object())
    return info.is_all_greedy
"""
        upstream = UPSTREAM + "\ndef sample(is_all_greedy):\n    pass\n"
        errors = self.errors(upstream, plugin)
        self.assertEqual(len(errors), 5)
        for name in ("obsolete_keyword", "use_state_pool", "old_flag", "removed_method", "is_all_greedy"):
            self.assertIn(f"undefined runtime name {name!r}", "\n".join(errors))

    def test_day0_names_pass_only_behind_a_day0_test(self):
        guarded = """
def probe(info, day0):
    if day0:
        return info.is_all_greedy
    if not day0 or info.is_any_greedy:
        return info.need_top_k_sampling if day0 else 0
    return day0 and info.enable_pdmux
"""
        self.assertEqual(self.errors(plugin=PLUGIN + guarded), [])
        for body in ("if day0:\n        pass\n    return info.is_all_greedy",
                     "return 0 if day0 else info.is_all_greedy",
                     "return day0 or info.is_all_greedy",
                     "if day0 or info.ready():\n        return info.is_all_greedy"):
            with self.subTest(body=body):
                errors = self.errors(plugin=PLUGIN + f"\ndef ready():\n    pass\n\ndef probe(info, day0):\n    {body}\n")
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("undefined runtime name 'is_all_greedy'", errors[0])

    def test_runtime_names_in_class_fields_and_parameters_are_recognized(self):
        plugin = PLUGIN + """
def probe(info, worker, tensor):
    worker.run(rows=1)
    return info.facts, getattr(info, "facts"), tensor.new_empty(1)
"""
        upstream = UPSTREAM + "\nclass Sampling:\n    facts: object\n"
        self.assertEqual(self.errors(upstream, plugin), [])


if __name__ == "__main__":
    unittest.main()
