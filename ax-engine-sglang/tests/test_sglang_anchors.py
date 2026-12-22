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


if __name__ == "__main__":
    unittest.main()
