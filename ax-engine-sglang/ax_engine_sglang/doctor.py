"""`ax-engine-sglang doctor`: check a launch without loading weights or starting SGLang.

It applies the launcher's own rules (`defaults.plan`, `PluginConfig`) to the target's and drafter's
config.json and reports the derived settings, the exact-output qualification and every refusal.
"""
from __future__ import annotations

import argparse
import ast
from decimal import Decimal
from importlib import metadata, util
import json
import os
import re
import shlex
import sys
from types import SimpleNamespace
from typing import Callable, Mapping

from . import __version__
from .compat import QWEN4_DAY0_SGLANG, QWEN4_MTP3_SGLANG, SGLANG_RELEASE, TESTED_SGLANG, mixed_selector_version
from .config import server_args_error, startup_config, unresolved_table_error
from .tendem import PAIRING_SCHEMA
from .defaults import (TREE_ALGORITHM, LaunchConfigError, Plan, _plan_gdn_chain_replay, cuda_device_name, device_capability,
                       dflash_block_size, drafter_kind, gdn_shape, is_nvfp4, is_qwen4, is_qwen4_exp, plan, read_json,
                       route_of, target_config_error)
from .qualification import lookup, target_key

SUPPORTED, EXPERIMENTAL, UNSUPPORTED = "supported", "experimental", "unsupported"


def _prefill_tokens(value):
    """Read SGLang's SI and IEC token budgets without importing a GPU runtime."""
    value = value.strip()
    suffix = re.fullmatch(r"(\d+)(Ki|Mi|Gi|Ti)", value)
    if suffix:
        return int(suffix[1]) * 1024 ** ("KMGT".index(suffix[2][0]) + 1)
    suffix = re.fullmatch(r"(\d+(?:\.\d+)?)([kMGT])", value)
    if suffix:
        return int(Decimal(suffix[1]) * 1000 ** ("kMGT".index(suffix[2]) + 1))
    return int(value)


def _cuda_graph_backend(value):
    if value not in ("full", "breakable", "disabled"):
        raise argparse.ArgumentTypeError(f"expected full, breakable or disabled, got {value!r}")
    return value


def _cuda_graph_config(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"--cuda-graph-config must be JSON: {error}") from None
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(f"--cuda-graph-config must be a JSON object, got {type(parsed).__name__}")
    allowed = {
        "decode": ("backend", "max_bs", "bs"),
        "prefill": ("backend", "max_bs", "bs", "max_context_size", "full_prefill_max_req",
                    "full_prefill_prefix_chunk_tokens", "max_seq_len"),
    }
    for phase, settings in parsed.items():
        if phase not in allowed:
            raise argparse.ArgumentTypeError(f"--cuda-graph-config: unknown phase {phase!r}")
        if not isinstance(settings, dict):
            raise argparse.ArgumentTypeError(f"--cuda-graph-config[{phase!r}] must be a JSON object")
        if "backend" in settings:
            _cuda_graph_backend(settings["backend"])
        unknown = set(settings) - set(allowed[phase])
        if unknown:
            raise argparse.ArgumentTypeError(f"--cuda-graph-config[{phase!r}]: unknown key {sorted(unknown)[0]!r}")
    return parsed


# The server arguments the launch rules read: flag, ServerArgs field, type (None: a switch), SGLang's default.
SERVER_FLAGS = (
    ("--model-path", "model_path", str, None),
    ("--model", "model_path", str, None),
    ("--revision", "revision", str, None),
    ("--speculative-algorithm", "speculative_algorithm", str, None),
    ("--speculative-draft-model-path", "speculative_draft_model_path", str, None),
    ("--speculative-draft-model", "speculative_draft_model_path", str, None),
    ("--speculative-draft-model-revision", "speculative_draft_model_revision", str, None),
    ("--speculative-num-steps", "speculative_num_steps", int, None),
    ("--speculative-num-draft-tokens", "speculative_num_draft_tokens", int, None),
    ("--speculative-dflash-block-size", "speculative_dflash_block_size", int, None),
    ("--speculative-draft-kv-cache-dtype", "speculative_draft_kv_cache_dtype", str, None),
    ("--speculative-use-block-verification", "speculative_use_block_verification", None, False),
    ("--kv-cache-dtype", "kv_cache_dtype", str, None),
    ("--speculative-eagle-topk", "speculative_eagle_topk", int, None),
    ("--speculative-adaptive", "speculative_adaptive", None, False),
    ("--max-running-requests", "max_running_requests", int, None),
    ("--min-free-slots-delay", "min_free_slots_delay", int, None),
    ("--cuda-graph-max-bs-decode", "cuda_graph_max_bs_decode", int, None),
    ("--cuda-graph-bs-decode", "cuda_graph_bs_decode", [int], None),     # a list: one or more sizes
    ("--cuda-graph-backend-decode", "cuda_graph_backend_decode", _cuda_graph_backend, None),
    ("--cuda-graph-backend-prefill", "cuda_graph_backend_prefill", _cuda_graph_backend, None),
    ("--cuda-graph-bs-prefill", "cuda_graph_bs_prefill", [int], None),   # a list: one or more sizes
    ("--cuda-graph-max-bs-prefill", "cuda_graph_max_bs_prefill", int, None),
    ("--cuda-graph-max-seq-len-prefill", "cuda_graph_max_seq_len_prefill", int, None),
    ("--cuda-graph-prefill-max-context", "cuda_graph_prefill_max_context", str, None),
    ("--context-bucket", "cuda_graph_prefill_max_context", str, None),
    ("--cuda-graph-config", "cuda_graph_config", _cuda_graph_config, None),
    ("--disable-cuda-graph", "disable_cuda_graph", None, False),
    ("--disable-decode-cuda-graph", "disable_decode_cuda_graph", None, False),
    ("--disable-radix-cache", "disable_radix_cache", None, False),
    ("--enable-mixed-chunk", "enable_mixed_chunk", None, False),
    ("--disable-flashinfer-autotune", "disable_flashinfer_autotune", None, False),
    ("--disable-prefill-cuda-graph", "disable_prefill_cuda_graph", None, False),
    ("--chunked-prefill-size", "chunked_prefill_size", int, None),
    ("--page-size", "page_size", int, None),
    ("--max-prefill-tokens", "max_prefill_tokens", _prefill_tokens, None),
    ("--prefill-max-requests", "prefill_max_requests", int, None),
    ("--attention-backend", "attention_backend", str, None),
    ("--speculative-draft-attention-backend", "speculative_draft_attention_backend", str, None),
    ("--decode-attention-backend", "decode_attention_backend", str, None),
    ("--prefill-attention-backend", "prefill_attention_backend", str, None),
    ("--speculative-attention-mode", "speculative_attention_mode", str, "prefill"),
    ("--fp4-gemm-backend", "fp4_gemm_runner_backend", str, None),
    ("--linear-attn-backend", "linear_attn_backend", str, None),
    ("--linear-attn-prefill-backend", "linear_attn_prefill_backend", str, None),
    ("--linear-attn-verify-backend", "linear_attn_verify_backend", str, None),
    ("--enable-deterministic-inference", "enable_deterministic_inference", None, False),
    ("--enable-dynamic-chunking", "enable_dynamic_chunking", None, False),
    ("--rl-on-policy-target", "rl_on_policy_target", str, None),
    ("--enable-mis", "enable_mis", None, False),
    ("--enable-linear-replayssm", "enable_linear_replayssm", None, False),
    ("--mamba-ssm-dtype", "mamba_ssm_dtype", str, None),
    ("--moe-runner-backend", "moe_runner_backend", str, "auto"),
    ("--speculative-moe-runner-backend", "speculative_moe_runner_backend", str, None),
    ("--tp-size", "tp_size", int, 1),
    ("--tensor-parallel-size", "tp_size", int, 1),
    ("--pp-size", "pp_size", int, 1),
    ("--pipeline-parallel-size", "pp_size", int, 1),
    ("--dp-size", "dp_size", int, 1),
    ("--data-parallel-size", "dp_size", int, 1),
    ("--disaggregation-mode", "disaggregation_mode", str, "null"),
    ("--enable-page-major-kv-layout", "enable_page_major_kv_layout", None, False),
    ("--enable-unified-memory", "enable_unified_memory", None, False),
    ("--device", "device", str, None),
    ("--base-gpu-id", "base_gpu_id", int, None),
)


def _capability(text):
    try:
        major, minor = text.split(".")
        return int(major), int(minor)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected MAJOR.MINOR such as 12.0, got {text!r}") from None


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="ax-engine-sglang doctor", description=__doc__.split("\n\n")[0],
        epilog="Give the model first, as with serve, or with --model-path.")
    for flag, field, kind, default in SERVER_FLAGS:
        if kind is None:
            result.add_argument(flag, dest=field, action="store_true")
        elif isinstance(kind, list):   # taken out of argv by parse(): nargs="+" would claim a model path after it
            result.add_argument(flag, dest=field, type=kind[0], nargs="*", default=default)
        else:
            result.add_argument(flag, dest=field, type=kind, default=default)
    result.add_argument("--sm", type=_capability,
                        help="CUDA compute capability to check, such as 12.0 (default: this machine's GPU)")
    result.add_argument("--json", action="store_true", help="print the report as JSON")
    return result


def parse(argv):
    """The model comes first, as with `serve`; a value after an unknown flag is not taken for it."""
    argv = list(argv)
    model = argv.pop(0) if argv and not argv[0].startswith("-") else None
    list_flags = {flag: field for flag, field, kind, _ in SERVER_FLAGS if isinstance(kind, list)}
    lists, remaining = {}, []
    arg_parser = parser()
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            remaining.extend(argv[i:])
            break
        flag, equals, attached = token.partition("=")
        i += 1
        if flag not in list_flags:
            remaining.append(token)
            continue
        if equals:
            try:
                sizes = [int(attached)]
            except ValueError:
                arg_parser.error(f"{flag}: expected an integer, got {attached!r}")
        else:
            sizes = []
            while i < len(argv) and argv[i].isdecimal():
                try:
                    sizes.append(int(argv[i]))
                except ValueError:
                    arg_parser.error(f"{flag}: expected an integer, got {argv[i]!r}")
                i += 1
        if not sizes or any(size < 1 for size in sizes):
            arg_parser.error(f"{flag}: expected at least one positive integer batch size")
        lists[list_flags[flag]] = sizes
    options, unchecked = arg_parser.parse_known_args(remaining)
    for field, values in lists.items():
        setattr(options, field, values)
    options.model_path = options.model_path or model
    options.unchecked = unchecked
    return options


def _sglang_version():
    try:
        return metadata.version("sglang")
    except metadata.PackageNotFoundError:
        return None


def _runtime_versions():
    versions = {"torch": None, "cuda": None, "flashinfer": None}
    try:
        torch = metadata.distribution("torch")
        versions["torch"] = torch.version
        cuda_build = re.search(r"\+cu(\d{2})(\d+)$", torch.version)
        if cuda_build:
            versions["cuda"] = ".".join(cuda_build.groups())
        elif "+" not in torch.version:
            # PyPI's wheel has no CUDA suffix. Its generated version file declares the build.
            try:
                tree = ast.parse(torch.locate_file("torch/version.py").read_text())
                versions["cuda"] = next(
                    (node.value.value for node in tree.body
                     if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                     and node.target.id == "cuda" and isinstance(node.value, ast.Constant)),
                    None,
                )
            except (OSError, SyntaxError):
                pass
    except metadata.PackageNotFoundError:
        pass
    try:
        versions["flashinfer"] = metadata.version("flashinfer-python")
    except metadata.PackageNotFoundError:
        pass
    return versions


def diagnose(options, environ: Mapping[str, str], *, load: Callable = read_json,
             capability: tuple[int, int] | None = None, sglang: str | None = None,
             runtime_versions: dict | None = None) -> dict:
    environ = dict(environ)
    model = options.model_path
    args = SimpleNamespace(**{field: getattr(options, field) for _, field, _, _ in SERVER_FLAGS})
    def load_object(path, filename, revision):
        value = load(path, filename, revision)
        return value if isinstance(value, dict) else None

    target = load_object(model, "config.json", options.revision)
    quant = load_object(model, "hf_quant_config.json", options.revision)
    drafter = load_object(options.speculative_draft_model_path, "config.json", options.speculative_draft_model_revision)
    pairing = load_object(options.speculative_draft_model_path, "tendem.json", options.speculative_draft_model_revision)
    algorithm = (options.speculative_algorithm or "").upper()
    errors, warnings = [], []
    if sglang and sglang.split("+")[0] == SGLANG_RELEASE and runtime_versions is not None:
        fix = (f"{shlex.quote(sys.executable)} -m pip install --force-reinstall "
               "--extra-index-url https://download.pytorch.org/whl/cu134 "
               "'torch==2.15.0+cu134' 'flashinfer_python[cu13]==0.7.7'")
        # SGLang 1.0.1 is built and tested with these. A plain `pip install` takes PyPI's CUDA 13.2 build.
        for key, label, expected in (("torch", "PyTorch", "2.15.0+cu134"), ("cuda", "PyTorch CUDA build", "13.4"),
                                     ("flashinfer", "FlashInfer", "0.7.7")):
            found = runtime_versions[key]
            if found != expected:
                warnings.append(f"{label} should be {expected}, found {found or 'unavailable'}. Run: {fix}")

    if not model:
        errors.append("no target model: pass the model directory or repository of the launch")
    elif target is None:
        warnings.append(f"could not read config.json of {model}")
    for config, path in ((target, model), (drafter, options.speculative_draft_model_path)):
        if config is not None:
            architectures = config.get("architectures")
            if (architectures is not None and (not isinstance(architectures, list)
                    or not all(isinstance(name, str) for name in architectures))):
                errors.append(f"config.json of {path} has invalid architectures: expected a list of strings")
    config_error = target_config_error(target, quant)
    if config_error:
        errors.append(f"invalid target config.json of {model}: {config_error}")
    if environ.get("AX_NVFP4_HUMMING") == "1":
        try:
            humming = util.find_spec("humming") is not None
        except (ImportError, ValueError):
            humming = False
        if not humming:
            errors.append("AX_NVFP4_HUMMING=1 requires humming-kernels (pip install humming-kernels==0.1.20)")
    if algorithm in ("DFLASH", TREE_ALGORITHM):
        block, tokens = args.speculative_dflash_block_size, args.speculative_num_draft_tokens
        if block is not None:
            if block <= 0:
                errors.append("DFLASH --speculative-dflash-block-size must be positive")
            elif tokens is not None and tokens != block:
                errors.append("DFLASH --speculative-num-draft-tokens and --speculative-dflash-block-size must match")
    if algorithm == "DFLASH" and is_qwen4(target or {}):
        warnings.append("Qwen4 DFlash2 needs the Qwen4 day-0 runtime or a later SGLang build with Qwen4 DFlash capture")
    hooks = sglang is None or sglang.split("+")[0] != "0.5.22"
    if environ.get("AX_THOR_BF16_TILES") == "1" and sglang != QWEN4_DAY0_SGLANG:
        errors.append(f"AX_THOR_BF16_TILES=1 requires SGLang {QWEN4_DAY0_SGLANG}, "
                      f"found {sglang or 'no installed SGLang'}")
    if environ.get("AX_DFLASH_MIXED_GREEDY") == "1":
        expected = mixed_selector_version(environ.get("AX_GDN_CHAIN_REPLAY") == "1")
        if sglang != expected:
            errors.append(f"AX_DFLASH_MIXED_GREEDY=1 requires SGLang {expected}, "
                          f"found {sglang or 'no installed SGLang'}")
    if (environ.get("AX_DFLASH_DRAFT_VOCAB") == "1" and environ.get("AX_QWEN4_STABLE_HC") == "1"
            and sglang != QWEN4_DAY0_SGLANG):
        errors.append(f"Qwen4 AX_DFLASH_DRAFT_VOCAB=1 requires SGLang {QWEN4_DAY0_SGLANG}, "
                      f"found {sglang or 'no installed SGLang'}")
    if environ.get("AX_QWEN4_MTP3") == "1":
        if sglang != QWEN4_MTP3_SGLANG:
            errors.append(f"AX_QWEN4_MTP3=1 requires SGLang {QWEN4_MTP3_SGLANG}; "
                          f"found {sglang or 'no installed SGLang'}")
    elif sglang is None:
        warnings.append("SGLang is not installed in this environment; assuming " + SGLANG_RELEASE)
    elif sglang.split("+")[0] not in TESTED_SGLANG:
        message = f"SGLang {sglang} is untested (tested: {', '.join(TESTED_SGLANG)})"
        if environ.get("AX_ALLOW_UNTESTED_SGLANG") == "1":
            warnings.append(message)
        else:
            errors.append(message + "; the plugin refuses to load without AX_ALLOW_UNTESTED_SGLANG=1")

    # The launcher validates the environment when the plugin loads, before SGLang resolves the
    # server arguments, and again with the derived defaults.
    try:
        startup_config(dict(environ), hooks_available=hooks)
    except ValueError as error:
        errors.append(f"{error} (checked when the plugin loads, before the launch defaults: "
                      f"set the variables it names explicitly)")
    settings = Plan()
    if hooks and not errors:
        try:
            settings = plan(args, environ, target, drafter, quant, capability,
                            device_name=cuda_device_name(args) if capability and capability[0] == 9 else None,
                            pairing=pairing, runtime=sglang or SGLANG_RELEASE)
        except LaunchConfigError as error:
            errors.append(str(error))
    if args.page_size is not None:
        if args.page_size < 1:
            errors.append("--page-size must be positive")
        else:
            settings.notes.append(f"Requested {args.page_size} tokens per KV page. "
                                  "Check the resolved page_size in /server_info.")
    if args.max_prefill_tokens is not None:
        # The scheduler's budget applies to a batch. It is distinct from
        # the per-request context length and the list of captured sizes.
        note = f"Requested {args.max_prefill_tokens} tokens per prefill batch."
        if args.cuda_graph_bs_prefill:
            note += f" Largest requested prefill graph covers {max(args.cuda_graph_bs_prefill)} tokens."
        settings.notes.append(note)
    if args.prefill_max_requests is not None:
        if args.prefill_max_requests < 1:
            errors.append("--prefill-max-requests must be positive to admit a prefill request")
        else:
            settings.notes.append(f"Prefill request limit per batch is {args.prefill_max_requests}.")
    resolved = {**environ, **{name: value for name, (value, _) in settings.env.items()}}
    if (environ.get("AX_ALLOW_UNTESTED_SGLANG") == "1" and sglang
            and sglang.split("+")[0] != SGLANG_RELEASE):
        for feature in ("AX_GDN_CHAIN_REPLAY", "AX_NVFP4_B12X_DOWN128", "AX_NVFP4_HUMMING",
                        "AX_MINIMAX_ATTN_W8A16"):
            if resolved.get(feature) == "1":
                errors.append(f"{feature}=1 requires SGLang {SGLANG_RELEASE}, found {sglang}")
    config = None
    try:
        config, _ = startup_config(resolved, hooks_available=hooks)
    except ValueError as error:
        if not errors:   # a refused plan leaves its defaults unset; report the first cause only
            errors.append(str(error))
    if config and not errors:   # the resolution hook refuses a node table that no AX_BTREE came with
        error = unresolved_table_error(config, resolved)
        if error:
            errors.append(error)
    if config and algorithm == "FC1_DFLASH_TREE" and not errors:   # TreeSpec.handle_server_args
        resolved_args = SimpleNamespace(**{**vars(args), **{name: value for name, (value, _) in settings.args.items()}})
        if resolved_args.speculative_num_draft_tokens is None:
            resolved_args.speculative_num_draft_tokens = dflash_block_size(resolved_args, drafter)
        error = server_args_error(config, resolved_args)
        if error:
            errors.append(error)

    replay = {
        "requested": environ.get("AX_GDN_CHAIN_REPLAY") == "1",
        "automatic": "AX_GDN_CHAIN_REPLAY" in settings.env and resolved.get("AX_GDN_CHAIN_REPLAY") == "1",
        "eligible": True,
        "reason": None,
    }
    try:
        # The probe sees the planned declarations (e.g. a pairing record's block) but not the
        # tree-validation fallback above, so it matches the launch the server would resolve.
        planned_args = SimpleNamespace(**{**vars(args), **{name: value for name, (value, _) in settings.args.items()}})
        _plan_gdn_chain_replay(Plan(), planned_args, environ, target, drafter, capability)
    except LaunchConfigError as error:
        replay.update(eligible=False, reason=str(error))

    route = route_of(algorithm, resolved) if algorithm in ("", "FC1_DFLASH_TREE") else algorithm.lower()
    experimental = [name for name, on in (
        ("AX_CHAIN_WIDTH_BY_BATCH", bool(config and config.chain_width_table)),
        ("AX_BTREE_NODES_BY_BATCH", bool(config and (config.btree_nodes_table or config.btree_nodes_adaptive))),
        ("AX_BTREE_FUSED_BUILD=1", bool(config and config.btree_fused_build)),
        ("AX_GDN_CHAIN_REPLAY=1", replay["requested"]),
        ("AX_DFLASH_KV_GRAPH=1", bool(config and config.dflash_kv_graph)),
        ("AX_DFLASH_KV_DIRECT=1", bool(config and config.dflash_kv_direct)),
        ("AX_DFLASH_PLAN_REUSE=1", bool(config and config.dflash_plan_reuse)),
        ("AX_DFLASH_DRAFT_VOCAB=1", bool(config and config.dflash_draft_vocab)),
        ("AX_DFLASH_MIXED_GREEDY=1", bool(config and config.dflash_mixed_greedy)),
        ("AX_THOR_BF16_TILES=1", bool(config and config.thor_bf16_tiles)),
        ("AX_NVFP4_B12X_DOWN128=1", bool(config and config.nvfp4_b12x_down128)),
        ("AX_NVFP4_HUMMING=1", bool(config and config.nvfp4_humming)),
        ("AX_NORM_FP4=1", bool(config and config.norm_fp4)),
        ("AX_MINIMAX_ATTN_W8A16=1", bool(config and config.minimax_attention_w8a16)),
        ("AX_GDN_VERIFY_TILES=1", bool(config and config.gdn_verify_tiles)),
        ("AX_GDN_TREE_CONV=1", bool(config and config.gdn_tree_conv)),
        ("AX_GDN_TREE_FINISH=1", bool(config and config.gdn_tree_finish)),
        ("AX_GDN_TREE_INVERSE=1", bool(config and config.gdn_tree_inverse)),
        ("AX_GDN_TREE_SNAPSHOT=1", bool(config and config.gdn_tree_snapshot)),
        ("AX_GDN_VERIFY_VIEWS=1", bool(config and config.gdn_verify_views)),
        ("AX_GDN_VERIFY_CONV=1", bool(config and config.gdn_verify_conv)),
        ("AX_VERIFY_COMBINE=1", bool(config and config.verify_combine)),
        ("AX_GDN_PREFILL_POOL=1", bool(config and config.gdn_prefill_pool)),
        ("AX_GDN_PREFILL_GRAPH=1", bool(config and config.gdn_prefill_graph)),
        ("AX_QWEN4_STABLE_HC=1", bool(config and config.qwen4_stable_hc)),
        ("AX_QSA_SHORT_CONTEXT=1", bool(config and config.qsa_short_context)),
        ("AX_QSA_STABLE_TOPK=1", bool(config and config.qsa_stable_topk)),
        ("AX_POLICY_MODE=adaptive", bool(config and config.policy_mode == "adaptive")),
    ) if on]
    if errors:
        status = UNSUPPORTED
    elif experimental or warnings or capability is None:
        status = EXPERIMENTAL
    else:
        status = SUPPORTED
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "experimental_features": experimental,
        "unchecked_flags": list(getattr(options, "unchecked", None) or ()),
        "versions": {"ax_engine_sglang": __version__, "sglang": sglang, "tested_sglang": list(TESTED_SGLANG),
                     **(runtime_versions or {})},
        "gpu": {"compute_capability": list(capability) if capability else None},
        "target": {
            "path": model, "readable": target is not None, "qualified_as": target_key(target, quant),
            "gdn_shape": list(gdn_shape(target or {}) or ()) or None,
            "nvfp4": is_nvfp4(target or {}, quant), "qwen4_exp": is_qwen4_exp(target or {}),
        },
        "drafter": {"path": options.speculative_draft_model_path, "kind": drafter_kind(drafter),
                    "pairing": pairing.get("schema") if isinstance(pairing, dict)
                    and pairing.get("schema") == PAIRING_SCHEMA else None},
        "route": route,
        "quality": {
            "profile": environ.get("AX_QUALITY_PROFILE") or None,
            "claims_exact_output": bool(config and config.quality_profile == "verified" and not errors),
            "exact_output": lookup(capability, target_key(target, quant), route, sglang or SGLANG_RELEASE).as_dict(),
        },
        "gdn_chain_replay": replay,
        "policy_mode": config.policy_mode if config else environ.get("AX_POLICY_MODE") or "static",
        "derived": {
            "env": {name: {"value": value, "reason": reason} for name, (value, reason) in sorted(settings.env.items())},
            "args": {name: {"value": value, "reason": reason} for name, (value, reason) in sorted(settings.args.items())},
            "notes": list(settings.notes),
        },
    }


def render(report: dict) -> str:
    capability = report["gpu"]["compute_capability"]
    target, quality, replay = report["target"], report["quality"]["exact_output"], report["gdn_chain_replay"]
    lines = [
        f"status: {report['status']}",
        f"ax-engine-sglang {report['versions']['ax_engine_sglang']}, SGLang {report['versions']['sglang'] or 'not installed'}",
        f"GPU: {'SM%d%d' % tuple(capability) if capability else 'none detected'}",
        f"target: {target['path'] or 'not given'} ({target['qualified_as'] or 'no qualification rows'})",
        f"drafter: {report['drafter']['kind'] or 'none or unknown'}",
        f"route: {report['route']}; policy mode: {report['policy_mode']}",
        ("exact output: claimed by this launch (verified profile). " if report["quality"]["claims_exact_output"]
         else "exact output: not claimed by this launch; AX_QUALITY_PROFILE=verified would find: ")
        + f"{quality['status']}. {quality['reason']}",
    ]
    versions = report["versions"]
    if "torch" in versions:
        lines.insert(2, f"PyTorch {versions['torch'] or 'unavailable'}, CUDA {versions['cuda'] or 'unavailable'}, "
                        f"FlashInfer {versions['flashinfer'] or 'unavailable'}")
    if replay["eligible"]:
        if replay.get("automatic"):
            lines.append("GDN chain replay: eligible (selected automatically)")
        elif replay["requested"]:
            lines.append("GDN chain replay: eligible")
        else:
            lines.append("GDN chain replay: eligible (set AX_GDN_CHAIN_REPLAY=1)")
    if report["quality"]["profile"] != "verified":   # the verified profile lists them in its notes
        lines.extend(f"  requires: {condition}" for condition in quality["conditions"])
    for kind in ("env", "args"):
        for name, item in report["derived"][kind].items():
            lines.append(f"  auto {name}={item['value']}  [{item['reason']}]")
    lines.extend(f"  note: {note}" for note in report["derived"]["notes"])
    lines.extend(f"experimental: {name}" for name in report["experimental_features"])
    if report["unchecked_flags"]:
        lines.append("not checked (flags outside the launch rules): " + " ".join(report["unchecked_flags"]))
    lines.extend(f"warning: {warning}" for warning in report["warnings"])
    lines.extend(f"error: {error}" for error in report["errors"])
    return "\n".join(lines)


def main(argv) -> int:
    options = parse(argv)
    capability = options.sm or device_capability(options)
    sglang = _sglang_version()
    runtime_versions = _runtime_versions() if sglang and sglang.split("+")[0] == SGLANG_RELEASE else None
    report = diagnose(options, os.environ, capability=capability, sglang=sglang, runtime_versions=runtime_versions)
    print(json.dumps(report, indent=2) if options.json else render(report))
    return 1 if report["status"] == UNSUPPORTED else 0
