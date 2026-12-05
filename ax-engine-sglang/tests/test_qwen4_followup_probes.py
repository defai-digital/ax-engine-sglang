"""CPU fixtures for the warm-state control and verify kernel attribution."""

from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from probe_qwen4_warm_state import compare_blocks
from summarize_qwen4_verify_kernels import summarize, verify_windows
from test_qwen4_optuna import receipt


class Qwen4FollowupTests(unittest.TestCase):
    def test_condition_outcome_uses_block_medians_and_preserves_token_mismatches(self):
        seq = [4] * 4
        a, b = receipt(seq, 600), receipt(seq, 660, ttft=0.06)
        b[0] = receipt([4], 900, ttft=0.06, token=42)[0]
        row = compare_blocks(a, b)
        self.assertAlmostEqual(row["after_before_ratio"], 1.1)
        self.assertEqual((row["exact_outputs"], row["comparisons"]), (72, 96))
        self.assertAlmostEqual(row["after"]["p95_ttft_ms"], 60)

    def test_verify_kernel_summary_does_not_count_prefill_or_a_partial_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "nvtx.csv"
            csv.write_text("nsight preamble\nName,Projected Start (ns),Projected Duration (ns)\n"
                           ":fwd.target.EXTEND,10,10\n:fwd.target.TARGET_VERIFY,20,20\n"
                           "fwd.target.TARGET_VERIFY,40,20\n")
            db = Path(tmp) / "cuda.sqlite"
            with sqlite3.connect(db) as con:
                con.executescript("""
                    CREATE TABLE StringIds (id INTEGER, value TEXT);
                    INSERT INTO StringIds VALUES (1, 'Kernel2'), (2, 'void cutlass::Kernel2<X>'),
                                                 (3, 'Marlin'), (4, 'void sglang::device::Marlin');
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                        start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
                        gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                        blockX INTEGER, blockY INTEGER, blockZ INTEGER);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                        (11, 12, 1, 2, 8, 8, 1, 32, 1, 1),
                        (21, 26, 1, 2, 8, 8, 1, 32, 1, 1),
                        (38, 45, 1, 2, 8, 8, 1, 32, 1, 1),
                        (45, 60, 3, 4, 510, 1, 1, 128, 1, 1);
                """)
            data = summarize(csv, db)
            self.assertEqual((data["verify_windows"], data["summed_kernel_ns"]), (2, 20))
            self.assertEqual(data["family_percent"], {"CUTLASS": 25, "Marlin": 75})
            self.assertEqual(data["launch_shapes"][0]["grid"], (510, 1, 1))

    def test_overlapping_verify_windows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            p.write_text("Name,Projected Start (ns),Projected Duration (ns)\n"
                         ":fwd.target.TARGET_VERIFY,10,10\n:fwd.target.TARGET_VERIFY,19,3\n")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                verify_windows(p)
