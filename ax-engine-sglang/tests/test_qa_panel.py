"""Exercise the QA panel's cache and retry behavior without calling a model."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_qa_review.sh"


class ReviewPanelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.reviews = self.root / "docs/reviews"
        self.reviews.mkdir(parents=True)
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.script = scripts / SCRIPT.name
        shutil.copy(SCRIPT, self.script)
        self.brief = self.root / "brief.md"
        self.brief.write_text("Review the change.")
        self.bin = self.root / "bin"
        self.bin.mkdir()

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def panel(self, tools, *args, force=False):
        return subprocess.run(["bash", str(self.script), *args], capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
                                   "QA_TOOLS": tools, "FORCE": str(int(force))}).returncode

    def test_default_panel_includes_grok_agy_and_muse(self):
        for command in ("codex", "grok", "claude", "agy", "muse", "ax-code"):
            self.stub(command, 'printf "%s\\n" "$@"')
        self.assertEqual(self.panel("", str(self.brief), "review", "today"), 0)
        for tool, flags in (("grok", ["--no-memory"]), ("agy", ["--sandbox"]),
                            ("muse", ["--disable-write", "--disable-shell"])):
            with self.subTest(tool=tool):
                args = (self.reviews / f"today-review-{tool}.md").read_text().splitlines()
                self.assertIn("Review the change.", "\n".join(args))
                for flag in flags:
                    self.assertIn(flag, args)

    def test_failed_and_empty_responses_can_be_retried(self):
        argv = [str(self.brief), "review", "today"]
        answer = self.reviews / "today-review-grok.md"
        for body in ("echo partial; exit 1", "echo '   '"):
            self.stub("grok", body)
            self.assertEqual(self.panel("grok", *argv), 1)
            self.assertFalse(answer.exists())
        self.stub("grok", "echo complete")
        self.assertEqual(self.panel("grok", *argv), 0)
        self.stub("grok", "echo partial; exit 1")
        self.assertEqual(self.panel("grok", *argv), 0)
        self.assertEqual(self.panel("grok", *argv, force=True), 1)
        self.assertEqual(answer.read_text(), "complete\n")
        self.assertFalse(list(self.reviews.glob("*.tmp.*")))

    def test_kimi_and_agy_review_the_brief_from_the_repository_root(self):
        for tool in ("kimi", "agy"):
            self.stub(tool, 'pwd; printf "%s\\n" "$@"')
        self.assertEqual(self.panel("kimi agy", str(self.brief), "review", "today"), 0)
        for tool, args in (("kimi", ["--prompt", "Review the change."]),
                           ("agy", ["--sandbox", "--print=Review the change."])):
            output = (self.reviews / f"today-review-{tool}.md").read_text().splitlines()
            self.assertEqual(Path(output[0]).resolve(), self.root.resolve())
            self.assertEqual(output[1:], args)

    def test_validates_selection_and_dispatches_ax_models(self):
        argv = [str(self.brief), "review", "today"]
        self.assertEqual(self.panel("grok"), 2)
        self.assertEqual(self.panel("grok echo", *argv), 2)
        self.assertEqual(list(self.reviews.iterdir()), [])
        self.stub("ax-code", 'printf "%s\\n" "$@"')
        self.stub("muse", 'printf "%s\\n" "$@"')
        models = ("MiniMax-M4", "glm-5.4", "qwen4-max")
        self.assertEqual(self.panel(" ".join((*models, "muse")), *argv), 0)
        for model in models:
            flags = (self.reviews / f"today-review-{model}.md").read_text().splitlines()
            self.assertEqual(flags[flags.index("--model") + 1], f"defai-01-ax-trust-com/{model}")
        self.assertIn("--disable-write", (self.reviews / "today-review-muse.md").read_text().splitlines())
