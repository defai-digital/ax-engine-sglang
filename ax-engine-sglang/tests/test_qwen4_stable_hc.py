"""Scoped policy for the optional SGLang Qwen4 HC route."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from ax_engine_sglang.ax_qwen4_stable_hc import FEATURE, MARK, install, launch_error, mark_target, stable_mix
from ax_engine_sglang.compat import installation
from ax_engine_sglang.config import PluginConfig
from ax_engine_sglang.defaults import LaunchConfigError, plan
from retest_qwen4_stable_hc import HCBench, TrialError, compare_concurrency


def fused_hc_mix_supported(x):
    return x == "supported"


class Mixer:
    def _mix_compute(self, x):
        return "fallback", x

    def mix(self, x):
        if not x:
            value = "empty", x
        elif fused_hc_mix_supported(x):
            value = "fused", x
        else:
            value = self._mix_compute(x)
        return value, "unchanged upstream tail"


class ChangedMixer(Mixer):
    def mix(self, x):
        return x


class Model:
    def __init__(self, layers):
        self.model = NS(layers=layers, config=NS(num_hidden_layers=2), hyper_connection_mixer=Mixer())

    @classmethod
    def valid(cls):
        return cls([NS(attn_hyper_connection=Mixer(), mlp_hyper_connection=Mixer()) for _ in range(2)])

    def modules(self):
        for layer in self.model.layers:
            yield from vars(layer).values()
        yield self.model.hyper_connection_mixer


class Runner:
    def __init__(self, draft=False):
        self.is_draft_worker = draft
        self.device = "cuda"
        self.gpu_id = 0
        self.server_args = NS()
        self.model_config = NS(hf_config=NS(architectures=["Qwen4MoeForConditionalGeneration"]))

    def load_model(self):
        self.model = Model.valid()
        return "native return value"

    def update_model_fields(self, new_model, *, model_path):
        self.model = new_model
        self.model_path = model_path


class TestStableHC(unittest.TestCase):
    def test_concurrency_correlates_the_same_requests_and_counts_first_token(self):
        def receipt(clients, output):
            return {"c": clients, "prompt_sha256": "test", "max_tokens": 3, "seed": 42,
                    "requests": [{"index": 8, "output_ids": output}]}

        runs = [receipt(c, ids) for c, ids in (
            (1, [1, 2, 3]), (2, [1, 2, 3]), (4, [4, 2, 3]),
            (4, [1, 4, 3]), (2, [1, 2, 3]), (1, [1, 2, 3]))]
        result = compare_concurrency(runs)
        self.assertEqual([item["exact"] for item in result["1-2"]], [1, 1])
        self.assertEqual([item["diverged_at_first_token"] for item in result["1-4"]], [1, 0])
        runs[2]["prompt_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different concurrency, prompts"):
            compare_concurrency(runs)

    def test_flag_is_strict_and_opt_in(self):
        self.assertFalse(PluginConfig.from_env({}).qwen4_stable_hc)
        self.assertTrue(PluginConfig.from_env({FEATURE: "1"}).qwen4_stable_hc)
        with self.assertRaisesRegex(ValueError, FEATURE):
            PluginConfig.from_env({FEATURE: "true"})
        with self.assertRaisesRegex(ValueError, "not covered"):
            PluginConfig.from_env({FEATURE: "1", "AX_QUALITY_PROFILE": "verified"})

    def test_launch_constraints(self):
        for capability in ((11, 0), (12, 0), None):
            self.assertIsNone(launch_error(NS(), capability, True))
        self.assertIn("target", launch_error(NS(), (12, 0), False))
        self.assertIn("CUDA", launch_error(NS(device="cpu"), None, True))
        self.assertIn("SM110", launch_error(NS(), (10, 0), True))
        self.assertIn("TP1", launch_error(NS(tp_size=2), (12, 0), True))

    def test_offline_launch_plan_enforces_the_same_scope(self):
        target = {"architectures": ["Qwen4MoeForConditionalGeneration"]}
        result = plan(NS(), {FEATURE: "1"}, target, None, capability=(11, 0))
        self.assertTrue(any("Qwen4 stable HC" in note for note in result.notes))
        with self.assertRaisesRegex(LaunchConfigError, "requires CUDA"):
            plan(NS(), {FEATURE: "1"}, target, None, capability=(10, 0))

    def test_only_tagged_atomic_branch_changes(self):
        f = stable_mix(Mixer)
        marked, unrelated = Mixer(), Mixer()
        setattr(marked, MARK, True)
        self.assertEqual(f(marked, "supported"), (("fallback", "supported"), "unchanged upstream tail"))
        self.assertEqual(f(unrelated, "supported"), unrelated.mix("supported"))
        self.assertEqual(f(marked, ""), marked.mix(""))
        self.assertEqual(f(marked, "unsupported"), marked.mix("unsupported"))
        self.assertTrue(fused_hc_mix_supported("supported"))
        with self.assertRaisesRegex(RuntimeError, "expected 1"):
            stable_mix(ChangedMixer)

    def test_all_target_mixers_tagged_only_after_validation(self):
        first = NS(attn_hyper_connection=Mixer(), mlp_hyper_connection=Mixer())
        second = NS(attn_hyper_connection=Mixer())
        target = Model([first, second])
        with self.assertRaisesRegex(RuntimeError, "all Qwen4"):
            mark_target(target, Model, Mixer)
        self.assertFalse(hasattr(first.attn_hyper_connection, MARK))
        second.mlp_hyper_connection = Mixer()
        first.unexpected_mixer = Mixer()
        with self.assertRaisesRegex(RuntimeError, "all Qwen4"):
            mark_target(target, Model, Mixer)
        self.assertFalse(hasattr(first.attn_hyper_connection, MARK))
        del first.unexpected_mixer
        self.assertEqual(mark_target(target, Model, Mixer), 5)
        self.assertTrue(getattr(first.attn_hyper_connection, MARK))
        self.assertTrue(getattr(target.model.hyper_connection_mixer, MARK))
        with self.assertRaisesRegex(RuntimeError, "native SGLang"):
            mark_target(NS(), Model, Mixer)

    def test_runner_marks_target_replacements_but_not_draft_models(self):
        modules = {
            "torch": NS(cuda=NS(get_device_capability=lambda index: (11, 0))),
            "sglang.srt.layers.hyperconnection": NS(GatedResidual=Mixer),
            "sglang.srt.model_executor.model_runner": NS(ModelRunner=Runner),
            "sglang.srt.models.qwen4_exp": NS(Qwen4ExpForConditionalGeneration=Model),
        }
        target, draft = Runner(), Runner(draft=True)
        original = Mixer.mix
        with patch.dict(sys.modules, modules), installation() as patches:
            try:
                install()
                self.assertEqual(target.load_model(), "native return value")
                self.assertEqual(draft.load_model(), "native return value")
                self.assertTrue(getattr(target.model.model.hyper_connection_mixer, MARK))
                self.assertFalse(hasattr(draft.model.model.hyper_connection_mixer, MARK))
                target.update_model_fields(new_model=Model.valid(), model_path="new")
                self.assertTrue(getattr(target.model.model.hyper_connection_mixer, MARK))
                current = target.model
                with self.assertRaisesRegex(RuntimeError, "native SGLang"):
                    target.update_model_fields(NS(), model_path="invalid")
                self.assertIs(target.model, current)
                self.assertEqual(target.model_path, "new")
                draft.update_model_fields(new_model=NS(), model_path="draft")
            finally:
                patches.rollback()
        self.assertIs(Mixer.mix, original)

    def test_receipt_requires_the_route_and_all_expected_mixers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))
            bench = HCBench(NS(profile="thor", target=root, port=1, moe_backend=None), {})
            resolved = {"version": "same", "kv_cache_dtype": "bf16", "moe_runner_backend": "flashinfer_cutlass"}
            bench.verify_resolved(resolved)
            with self.assertRaisesRegex(TrialError, "expected MoE backend"):
                bench.verify_resolved(dict(resolved, moe_runner_backend="auto"))
            with self.assertRaisesRegex(TrialError, "resolved serving settings"):
                bench.verify_resolved(dict(resolved, kv_cache_dtype="fp8_e4m3"))
            stable, native = root / "stable", root / "native"
            stable.mkdir()
            native.mkdir()
            marker = f"{FEATURE}=1 selected non-atomic HC mix for"
            (stable / "server.log").write_text(f"{marker} 5 target mixers\n")
            (native / "server.log").write_text("Native ready\n")
            bench.verify_launch(stable)
            bench.verify_launch(native)
            (stable / "server.log").write_text(f"{marker} 4 target mixers\n")
            (native / "server.log").write_text(f"{marker} 5 target mixers\n")
            for lane in (stable, native):
                with self.assertRaisesRegex(TrialError, "mixer coverage"):
                    bench.verify_launch(lane)
