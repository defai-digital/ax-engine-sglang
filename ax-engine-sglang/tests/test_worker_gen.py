"""The generated tree worker: edit order in a verify round, and the buffers ax_chain keeps per width."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import worker_gen

STOCK = '''
from sglang.srt.speculative.dflash_info import DFlashVerifyInput

class Greedy:
    def __call__(self, hs):
        logits = torch.matmul(hs, self.weight[:self.num_org].T)
        return logits

class DFlashWorkerV2:
    def __init__(self):
        if True:
            self.block_size = int(get_spec().speculative_num_draft_tokens)

    def _ensure_draft_block_buffers(self, bs):
DRAFT

    def _ensure_accept_bonus_buffers(self, bs):
ACCEPT

    def forward_batch_generation(self, batch, on_publish=None):
        self._validate_phase1_sampling_support(batch)
        verify = self.target_worker.model_runner.sampling_pipeline.bind_verify(batch, VerifyRows.block(draft_tokens, positions=positions_2d))
        accept = verify.commit(accept, logits_output=logits_output)
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(info)
        return accept
'''


def stock(accept=worker_gen.ACCEPT_BUFFERS, draft=worker_gen.DRAFT_BUFFERS):
    lines = lambda names: "\n".join(f"        self.{name} = None" for name in names)
    return STOCK.replace("DRAFT\n", lines(draft) + "\n").replace("ACCEPT\n", lines(accept) + "\n")


class WorkerGenTests(unittest.TestCase):
    def generate(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dflash_worker_v2.py"
            path.write_text(source)
            return worker_gen.generate(path)

    def test_the_verify_step_binds_the_narrowed_round(self):
        source = self.generate(stock())
        compile(source, "<generated>", "exec")
        self.assertEqual(source.count("bind_verify("), 1)
        order = [source.index(text) for text in (
            "ax_chain').begin_round", "verify_branch(self", "ax_chain.narrow(",
            "positions_2d = positions_2d[:, :block_size]", "bind_verify(", "verify.commit(", "record_accept(")]
        self.assertEqual(order, sorted(order))

    def test_a_renamed_or_new_buffer_stops_the_build(self):
        renamed = tuple(name.replace("_accept_lens_bufs", "_commit_lens_bufs") for name in worker_gen.ACCEPT_BUFFERS)
        for kw, name in (({"accept": renamed}, "_commit_lens_bufs"),
                         ({"accept": (*worker_gen.ACCEPT_BUFFERS, "_extra_bufs")}, "_extra_bufs"),
                         ({"draft": worker_gen.DRAFT_BUFFERS[1:]}, "_draft_block_ids_buf")):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                self.generate(stock(**kw))

    def test_a_moved_anchor_names_the_edit(self):
        with self.assertRaisesRegex(RuntimeError, "tree verify branch"):
            self.generate(stock().replace("bind_verify(batch,", "bind_verify(self.batch,"))


if __name__ == "__main__":
    unittest.main()
