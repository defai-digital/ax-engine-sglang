"""`--ax-auto` completes a launch for a known target and leaves every other launch alone."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import cli, doctor
from ax_engine_sglang.auto import (CHAIN_ENV, DFLASH2, TENDEM, TENDEM_NVFP4, AutoLaunchError, describe, expand)
from ax_engine_sglang.defaults import TREE_ALGORITHM

TEXT = {"layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16, "linear_num_value_heads": 48,
        "linear_num_key_heads": 16, "linear_key_head_dim": 128, "linear_value_head_dim": 128}
DENSE = {"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": TEXT}
NVFP4 = {**DENSE, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
DRAFTER = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}


def loader(target):
    return lambda path, filename, revision=None: {
        ("model", "config.json"): target, (DFLASH2, "config.json"): DRAFTER,
        (TENDEM, "config.json"): DRAFTER, (TENDEM_NVFP4, "config.json"): DRAFTER}.get((path, filename))


def auto(*argv, target=NVFP4, environ=None, sm=None, gib=None):
    return expand(["model", *argv], environ or {}, load=loader(target), capability=lambda options: sm,
                  memory=lambda options: None if gib is None else int(gib * 2**30))


class AutoTests(unittest.TestCase):
    def test_without_the_option_nothing_changes(self):
        argv = ["model", "--port", "30001"]
        launch = expand(argv, {}, load=lambda *args: self.fail("no config read without the option"))
        self.assertEqual((launch.argv, launch.added, launch.env), (argv, [], {}))

    def test_each_family_and_target_precision_gets_its_measured_drafter(self):
        for option, target, drafter in (
                (["--ax-auto"], NVFP4, DFLASH2), (["--ax-auto", "dflash2"], DENSE, DFLASH2),
                (["--ax-auto", "tendem"], NVFP4, TENDEM_NVFP4), (["--ax-auto=tendem"], DENSE, TENDEM)):
            with self.subTest(option=option, drafter=drafter):
                launch = auto(*option, "--port", "30001", target=target)
                self.assertEqual(launch.argv[:3], ["model", "--port", "30001"])
                self.assertEqual(launch.added, [
                    "--speculative-algorithm", TREE_ALGORITHM, "--speculative-draft-model-path", drafter,
                    "--speculative-num-draft-tokens", "16", "--max-running-requests", "8",
                    "--cuda-graph-max-bs-decode", "8"])
                self.assertEqual(launch.env, CHAIN_ENV)
                self.assertIn(drafter, describe(launch))

    def test_the_users_flags_are_kept(self):
        for name in ("--speculative-draft-model-path", "--speculative-draft-model"):
            launch = auto("--ax-auto", "tendem", name, "/local/draft", "--speculative-num-draft-tokens=8",
                          "--max-running-requests", "2")
            self.assertEqual(launch.added, ["--speculative-algorithm", TREE_ALGORITHM,
                                            "--cuda-graph-max-bs-decode", "2"])
        self.assertNotIn("--cuda-graph-max-bs-decode", auto("--ax-auto", "--cuda-graph-bs-decode", "1", "4").added)

    def test_one_slot_or_a_custom_chain_keeps_the_environment(self):
        self.assertEqual(auto("--ax-auto", "--max-running-requests", "1").env, {})
        for name, value in (("AX_CHAIN_WIDTH", "16"), ("AX_POLICY_MODE", "adaptive"), ("AX_DRAFT_MODEL", "/draft")):
            self.assertEqual(auto("--ax-auto", environ={name: value}).env, {}, name)
        self.assertEqual(auto("--ax-auto", environ={"AX_POLICY_MODE": "static"}).env, CHAIN_ENV)

    def test_a_thor_leaves_memory_for_the_cpu(self):
        self.assertEqual(auto("--ax-auto", sm=(11, 0)).added[-2:], ["--mem-fraction-static", "0.70"])
        self.assertEqual(auto("--ax-auto", "--sm", "11.0").added[-2:], ["--mem-fraction-static", "0.70"])
        self.assertEqual(auto("--ax-auto", sm=(11, 0), target=DENSE).added[-2:], ["--mem-fraction-static", "0.80"])
        self.assertNotIn("--mem-fraction-static", auto("--ax-auto", sm=(10, 0)).added)
        for flags in (["--mem-fraction-static", "0.5"], ["--mem-fraction-static=0.5"], ["--mem-fract", "0.5"]):
            self.assertNotIn("0.70", auto("--ax-auto", *flags, sm=(11, 0)).argv)

    def test_a_thor_limits_its_compile_jobs(self):
        self.assertEqual(auto("--ax-auto", sm=(11, 0)).env, {**CHAIN_ENV, "MAX_JOBS": "4"})
        self.assertEqual(auto("--ax-auto", "--mem-fraction-static", "0.5", sm=(11, 0)).env["MAX_JOBS"], "4")
        self.assertEqual(auto("--ax-auto", "--max-running-requests", "1", sm=(11, 0)).env, {"MAX_JOBS": "4"})
        self.assertEqual(auto("--ax-auto", environ={"MAX_JOBS": "9"}, sm=(11, 0)).env, CHAIN_ENV)

    def test_a_32_gb_card_gets_the_settings_measured_on_one(self):
        def settings(launch):
            options = doctor.parse(launch.argv)
            flags = dict(zip(options.unchecked[::2], options.unchecked[1::2]))
            return (options.speculative_draft_model_path, options.max_running_requests,
                    options.cuda_graph_max_bs_decode, options.chunked_prefill_size, options.disable_radix_cache,
                    flags.get("--mem-fraction-static"), flags.get("--max-total-tokens"))

        tendem = (TENDEM_NVFP4, 4, 4, 512, True, "0.94", "16384")
        dflash2 = (DFLASH2, 2, 2, 512, True, "0.90", "8192")
        for option, expected in ((["--ax-auto"], tendem), (["--ax-auto", "tendem"], tendem),
                                 (["--ax-auto=dflash2"], dflash2), (["--ax-auto", "dflash2"], dflash2)):
            with self.subTest(option=option):
                launch = auto(*option, sm=(12, 0), gib=31.4)
                self.assertEqual(settings(launch), expected)
                self.assertIn("share", describe(launch))
        self.assertEqual(settings(auto("--ax-auto", "--dp-size", "2", gib=31.4))[1], 4)

    def test_a_larger_or_unknown_card_keeps_the_defaults(self):
        plain = auto("--ax-auto", sm=(12, 0))
        self.assertEqual(plain.notes, [])
        for launch in (auto("--ax-auto", sm=(12, 0), gib=95), auto("--ax-auto", "--sm", "12.0", gib=31.4),
                       auto("--ax-auto", "--tp-size", "2", gib=31.4)):
            self.assertEqual((launch.added, launch.notes), (plain.added, []))

    def test_parallel_aliases_select_the_same_memory_settings(self):
        for short, long in (("--tp-size", "--tensor-parallel-size"),
                            ("--pp-size", "--pipeline-parallel-size"),
                            ("--dp-size", "--data-parallel-size")):
            with self.subTest(flag=long):
                args = doctor.parse(["model", long, "2"])
                self.assertEqual(args.unchecked, [])
                self.assertEqual(getattr(args, short[2:].replace("-", "_")), 2)
                target = NVFP4 if short == "--dp-size" else DENSE
                expected = auto("--ax-auto", short, "2", gib=31.4, target=target)
                actual = auto("--ax-auto", long + "=2", gib=31.4, target=target)
                self.assertEqual(actual.added, expected.added)
                self.assertIn(long + "=2", actual.argv)

    def test_model_alias_does_not_turn_a_mistyped_family_into_a_model(self):
        for args in (["--model", "model"], ["--model=model"]):
            with self.subTest(args=args), self.assertRaisesRegex(AutoLaunchError, "dflash2 or tendem"):
                expand([*args, "--ax-auto", "typo"], {}, load=loader(NVFP4))

    def test_a_32_gb_card_keeps_the_users_flags(self):
        launch = auto("--ax-auto", "--max-running-requests", "1", "--mem-fraction-static=0.85", "--max-total-tokens",
                      "4096", "--chunked-prefill-size", "256", "--disable-radix-cache", gib=31.4)
        self.assertEqual(launch.added, [
            "--speculative-algorithm", TREE_ALGORITHM, "--speculative-draft-model-path", TENDEM_NVFP4,
            "--speculative-num-draft-tokens", "16", "--cuda-graph-max-bs-decode", "1"])
        # The size of an unnamed drafter is unknown: it gets the settings of the larger one.
        launch = auto("--ax-auto", "--speculative-draft-model-path", "/local/draft", gib=31.4)
        self.assertEqual(doctor.parse(launch.argv).max_running_requests, 2)

    def test_a_target_too_large_for_the_card_is_refused(self):
        with self.assertRaisesRegex(AutoLaunchError, "does not fit this 31 GiB GPU"):
            auto("--ax-auto", target=DENSE, gib=31.4)

    def test_the_model_may_follow_the_option(self):
        for argv in (["--ax-auto", "model"], ["--ax-auto", "tendem", "model"], ["--ax-auto", "model", "--port", "1"],
                     ["--port", "1", "--ax-auto", "model"], ["--model-path", "model", "--ax-auto", "model"],
                     ["--port", "1", "--ax-auto", "tendem", "model"],
                     ["--port", "1", "--ax-auto=tendem", "model"],
                     ["--model-path", "model", "--ax-auto=tendem", "model"]):
            launch = expand(argv, {}, load=loader(NVFP4), capability=lambda options: None,
                            memory=lambda options: None)
            self.assertEqual(doctor.parse(launch.argv).model_path, "model")
            if "--model-path" not in argv:
                self.assertEqual(launch.argv[0], "model")
            self.assertEqual(launch.argv.count("model"), 1)
            self.assertEqual(launch.added[:2], ["--speculative-algorithm", TREE_ALGORITHM])

    def test_help_reaches_the_command(self):
        self.assertEqual(auto("--ax-auto", "--help").argv, ["model", "--help"])

    def test_launches_it_cannot_complete_are_refused(self):
        moe = {**DENSE, "architectures": ["Qwen3_5MoeForConditionalGeneration"]}
        for argv, target, message in (
                (["--ax-auto"], None, "could not read config.json"),
                (["--ax-auto"], moe, "supports Qwen3.8-27B"),
                (["--ax-auto=eagle"], NVFP4, "dflash2 or tendem"),
                (["--ax-auto", "eagle"], NVFP4, "dflash2 or tendem"),
                (["--ax-auto", "--max-running-requests", "0"], NVFP4, "at least 1"),
                (["--ax-auto", "--speculative-algorithm", ""], NVFP4, "drop --ax-auto"),
                (["--ax-auto", "--ax-auto"], NVFP4, "given twice"),
                (["--ax-auto", "--config", "a.yaml"], NVFP4, "--config"),
                (["--ax-auto", "--speculative-algorithm", "DFLASH"], NVFP4, "drop --ax-auto")):
            with self.subTest(argv=argv), self.assertRaisesRegex(AutoLaunchError, message):
                auto(*argv, target=target)
        with self.assertRaisesRegex(AutoLaunchError, "AX_AUTO_DEFAULTS"):
            auto("--ax-auto", environ={"AX_AUTO_DEFAULTS": "0"})
        with self.assertRaisesRegex(AutoLaunchError, "needs a model"):
            expand(["--ax-auto"], {}, load=loader(NVFP4))
        with self.assertRaisesRegex(AutoLaunchError, "dflash2 or tendem"):
            expand(["--ax-auto", "eagle", "model"], {}, load=loader(NVFP4))

    def test_invalid_nested_target_configs_are_auto_launch_errors(self):
        for target in ({**NVFP4, "text_config": "x"},
                       {**NVFP4, "text_config": {**TEXT, "linear_num_value_heads": "nope"}}):
            with self.subTest(target=target), self.assertRaisesRegex(AutoLaunchError, "text_config"):
                auto("--ax-auto", target=target)

    def test_the_launch_rules_accept_it_on_every_gpu_family(self):
        for option in ("dflash2", "tendem"):
            for sm in ((9, 0), (10, 0), (11, 0), (12, 0)):
                with self.subTest(option=option, sm=sm):
                    launch = auto("--ax-auto", option, sm=sm)
                    report = doctor.diagnose(doctor.parse(launch.argv), launch.env, load=loader(NVFP4),
                                             capability=sm, sglang="1.0.1")
                    self.assertEqual(report["errors"], [])
                    self.assertEqual(report["route"], "tree")
                    self.assertEqual("AX_GDN_CHAIN_REPLAY" in report["derived"]["env"], sm[0] != 9)

    def test_serve_normalizes_a_model_after_auto_with_prior_arguments(self):
        for arguments in (["--port", "1", "--ax-auto", "model"],
                          ["--model-path", "model", "--ax-auto", "model"],
                          ["--port", "1", "--ax-auto", "tendem", "model"],
                          ["--port", "1", "--ax-auto=tendem", "model"]):
            with self.subTest(arguments=arguments), patch.dict(os.environ, {}, clear=True), \
                    patch.object(cli, "serve") as serve, \
                    patch("ax_engine_sglang.auto.expand.__defaults__", (loader(NVFP4), lambda options: None, lambda options: None)), \
                    patch.object(sys, "argv", ["ax-engine-sglang", "serve", *arguments]), \
                    contextlib.redirect_stderr(io.StringIO()):
                cli.main()
                argv = serve.call_args.args[0]
                self.assertEqual(doctor.parse(argv).model_path, "model")
                self.assertEqual(argv.count("model"), 1)
                if "--model-path" not in arguments:
                    self.assertEqual(argv[0], "model")

    def test_serve_gets_the_completed_launch_and_environment(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(cli, "serve") as serve, \
                patch("ax_engine_sglang.auto.expand.__defaults__", (loader(NVFP4), lambda options: None, lambda options: None)), \
                patch.object(sys, "argv", ["ax-engine-sglang", "serve", "model", "--ax-auto", "tendem"]), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            cli.main()
            self.assertEqual({name: os.environ.get(name) for name in CHAIN_ENV}, CHAIN_ENV)
        argv = serve.call_args.args[0]
        self.assertNotIn("--ax-auto", argv)
        self.assertIn(TENDEM_NVFP4, argv)
        self.assertIn("--ax-auto added", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
