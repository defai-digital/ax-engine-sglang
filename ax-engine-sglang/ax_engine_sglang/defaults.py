"""Launch defaults derived from the target, the drafter and the GPU.

SGLang resolves server arguments in the launcher before it starts the scheduler processes, so the
decisions made here reach every worker: environment variables through process inheritance and
server arguments through SGLang's own resolution record (`declare_resolution`).

- A setting given explicitly (environment variable or server argument) always wins.
- An explicit setting that contradicts the checkpoint stops the launch with the reason.
- `AX_AUTO_DEFAULTS=0` turns all of this off (the plugin then behaves as before 2026-11-19).

`plan()` is pure (no SGLang, no GPU) so the rules can be tested offline.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Callable, Mapping

from .compat import QWEN4_DAY0_SGLANG, SGLANG_RELEASE, patch_item
from .config import SILU_FP4_FUSION_ENV, _decode_graph_backend, _decode_graph_bounds, btree_nodes_setting
from .tendem import PAIRING_REASON, PAIRING_SCHEMA, is_tendem_nvfp4, pairing_block_size, pairing_notes

TREE_ALGORITHM = "FC1_DFLASH_TREE"
CUTLASS = "flashinfer_cutlass"
CUTEDSL = "flashinfer_cutedsl"
SOURCE = "ax-engine-sglang defaults"

# The tree configuration measured on Qwen3.5-9B and Qwen3.8-27B (B200, RTX PRO 6000, Jetson Thor).
TREE_ENV = {
    "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_OURS": "1", "FC1_FUSED": "1",
    "FC1_COMPILE_BUILD": "1", "AX_FAST": "1", "FC1_TREE_N": "32",
}
# Lattice tree shape (DFlash2 drafter): a flatter lattice distribution picks better nodes for the same
# FC1_TREE_N, so the verify round costs the same on any GPU. Optuna on lattice traces put the
# temperature at 1.53-1.63; 1.55 measured +3.9% (RTX PRO 6000, tree 16), +3.0% (RTX 5090, tree 16)
# and +2.7% (RTX 5090, tree 32) at one request (results/rtx_pro_6000_tree_width). On Thor NVFP4,
# changing the verified paths can change greedy replies (results/thor_nvfp4_hotpath).
# The parity and verified lanes were measured without it.
LATTICE_TREE_TEMP = "1.55"
# Largest decode batch the SM110 or SM120 tree server serves with one tree per request (_plan_btree).
BTREE_MAX = 8
# AX_NVFP4_VERIFY_PARITY=1: the settings of the measured RTX PRO 6000 parity lanes. The tree
# values replace their TREE_ENV counterparts; the fused verifier has its own GDN arithmetic.
PARITY_ENV = {"AX_GDN_UNPACKED_DECODE": "1"}
PARITY_TREE_ENV = {"FC1_FUSED": "0", "FC1_TREE_N": "16", "AX_GDN_RECURRENT_VERIFY": "1",
                   "AX_DFLASH_JOINT_SAMPLING": "1"}
# ServerArgs field: (value, command-line flag).
# AX_QUALITY_PROFILE=verified: the measured lanes of benchmarks/sglang/bench_27b_nvfp4.py --verify-parity.
# The chain server drafted and verified 8 tokens. The tree route has no entry: its rows do not
# admit the profile (tree rounds left the AR sequence after a few hundred tokens).
VERIFIED_ENV = {"chain": {"FC1_TREE_N": "8", "AX_CHAIN_WIDTH": "8"}, "ar": {}}
VERIFIED_BLOCK = {"chain": 8}
# One prefill pass per prompt (a 512-token chunk changed a 2,266-token prompt's first token), and
# no prefill graphs, as in the RTX 5090 lanes.
VERIFIED_PREFILL_CHUNK = 4096
PARITY_ARGS = {"attention_backend": ("flashinfer", "--attention-backend"),
               "fp4_gemm_runner_backend": (CUTLASS, "--fp4-gemm-backend")}
PARITY_TREE_ARGS = {"linear_attn_verify_backend": ("triton", "--linear-attn-verify-backend")}
# FlashInfer autotune picks GEMM tactics by row count: with it on, 8 of 10 fixed-length outputs
# at concurrency eight equalled the same requests at concurrency one (10 of 10 with prefill
# graphs alone). The radix cache was not checked with partial prefix hits.
PARITY_DISABLED = ("disable_radix_cache", "disable_flashinfer_autotune")
QSA_RING = "16"


class LaunchConfigError(ValueError):
    """An explicit setting contradicts the checkpoint or the plugin's supported routes."""


@dataclass
class Plan:
    env: dict[str, tuple[str, str]] = field(default_factory=dict)    # name -> (value, reason)
    args: dict[str, tuple[object, str]] = field(default_factory=dict)  # ServerArgs field -> (value, reason)
    notes: list[str] = field(default_factory=list)

    def default_env(self, environ: Mapping[str, str], name: str, value, reason: str):
        if name not in environ or environ[name] == "":
            self.env[name] = (str(value), reason)


def verified_requested(environ: Mapping[str, str]) -> bool:
    return environ.get("AX_QUALITY_PROFILE") == "verified"


def parity_requested(environ: Mapping[str, str]) -> bool:
    return environ.get("AX_NVFP4_VERIFY_PARITY") == "1" or verified_requested(environ)


def env_defaults(environ: Mapping[str, str], tree: bool) -> dict[str, str]:
    """Environment defaults of a launch; parity values take precedence over the tree's."""
    values = dict(TREE_ENV) if tree else {}
    if parity_requested(environ):
        values.update(PARITY_ENV)
        if tree:
            values.update(PARITY_TREE_ENV)
        if verified_requested(environ):
            values["AX_NVFP4_VERIFY_PARITY"] = "1"
            if tree:
                values.update(VERIFIED_ENV.get(route_of(TREE_ALGORITHM, environ), {}))
    return values


def parity_algorithm_error(algorithm: str | None) -> str | None:
    """Only AR and the plugin's tree algorithm run the matched verification path."""
    name = (algorithm or "").upper()
    if name and name != TREE_ALGORITHM:
        return (f"ax-engine-sglang: AX_NVFP4_VERIFY_PARITY=1 supports AR and --speculative-algorithm "
                f"{TREE_ALGORITHM} (AX_TREE=0 for chain rounds); {name} verifies with SGLang's batched "
                f"Gated-DeltaNet kernel and would not reproduce the AR reference")
    return None


def text_config(config: Mapping) -> Mapping:
    nested = config.get("text_config")
    if nested is not None and not isinstance(nested, Mapping):
        return {}
    return nested or config


def target_config_error(config: Mapping | None, quant: Mapping | None = None) -> str | None:
    if not config:
        return None
    nested = config.get("text_config")
    if nested is not None and not isinstance(nested, Mapping):
        return "text_config must be an object"
    text = text_config(config)
    layers = text.get("layer_types")
    if (layers is not None and (not isinstance(layers, (list, tuple))
            or any(not isinstance(kind, str) for kind in layers))):
        return "text_config.layer_types must be a list of strings"
    for name in ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"):
        value = text.get(name)
        if value is None:
            continue
        try:
            if isinstance(value, bool):
                raise ValueError
            int(value)
        except (TypeError, ValueError, OverflowError):
            return f"text_config.{name} must be an integer"
    records = (
        ("quantization_config", config.get("quantization_config")),
        ("text_config.quantization_config", text.get("quantization_config")),
        ("hf_quant_config.json quantization", (quant or {}).get("quantization")),
    )
    for name, value in records:
        if value is not None and not isinstance(value, Mapping):
            return f"{name} must be an object"
    return None


def gdn_shape(config: Mapping) -> tuple[int, int] | None:
    """Gated-DeltaNet layers and value heads of a Qwen3.5 / Qwen3.8 hybrid target."""
    text = text_config(config)
    kinds = text.get("layer_types") or ()
    if not isinstance(kinds, (list, tuple)):
        return None
    layers = sum(kind == "linear_attention" for kind in kinds)
    heads = text.get("linear_num_value_heads")
    try:
        return (layers, int(heads)) if layers and heads else None
    except (TypeError, ValueError, OverflowError):
        return None


def gdn_head_dims(config: Mapping) -> tuple[int, int] | None:
    """Gated-DeltaNet key / value head widths (FlashInfer's GDN prefill takes 128 / 128 only)."""
    text = text_config(config)
    key, value = text.get("linear_key_head_dim"), text.get("linear_value_head_dim")
    try:
        return (int(key), int(value)) if key and value else None
    except (TypeError, ValueError, OverflowError):
        return None


def architecture_names(config: Mapping | None):
    names = (config or {}).get("architectures") or ()
    if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names):
        return ()
    return names


def is_qwen4_exp(config: Mapping) -> bool:
    text = text_config(config)
    return (any("Qwen4Exp" in name for name in architecture_names(config))
            or str(text.get("model_type", "")).startswith("qwen4_exp"))


def is_qwen4(config: Mapping) -> bool:
    """Released Qwen4 MoE, whose raw config SGLang maps onto Qwen4-Exp."""
    return (config.get("model_type") == "qwen4_moe"
            or text_config(config).get("model_type") == "qwen4_moe_text"
            or "Qwen4MoeForConditionalGeneration" in architecture_names(config))


def _plan_qwen4_dflash(result: Plan, args) -> None:
    draft_kv = getattr(args, "speculative_draft_kv_cache_dtype", None)
    if draft_kv not in (None, "auto", "bf16", "bfloat16"):
        raise LaunchConfigError("Qwen4 DFlash2 requires --speculative-draft-kv-cache-dtype bf16")
    if getattr(args, "kv_cache_dtype", None) == "fp4_e4m3_block16":
        raise LaunchConfigError("Qwen4 DFlash2 uses BF16 draft KV and cannot use "
                                "--kv-cache-dtype fp4_e4m3_block16; use auto or bf16")
    if draft_kv in (None, "auto"):
        result.args["speculative_draft_kv_cache_dtype"] = (
            "bf16", "Qwen4 DFlash2 requires BF16 draft KV before SGLang selects the target KV dtype")


def _deterministic_requested(args) -> bool:
    # The SGLang deterministic hook also enables the mode for on-policy targets.
    return (bool(getattr(args, "enable_deterministic_inference", False))
            or getattr(args, "rl_on_policy_target", None) is not None)


def _single_thor(args, capability) -> bool:
    return (capability == (11, 0) and getattr(args, "device", None) in (None, "cuda")
            and all(getattr(args, name, 1) == 1 for name in ("tp_size", "pp_size", "dp_size")))


def _plan_thor_invariant_mm(result: Plan, environ) -> None:
    # DeepGEMM rejects SM110 during warmup at K=8192 (Qwen4 HC) and
    # K=5120 (27B tree). Only change the batch-invariant BF16 matmul.
    name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"
    if environ.get(name, "").lower() in ("1", "true", "yes", "y", "on"):
        result.notes.append(f"{name} explicitly enabled. The tested DeepGEMM build rejects SM110 during "
                            f"deterministic warmup. Unset {name} to use Triton.")
    result.default_env(environ, name, "0",
                       "Deterministic inference on SM110: use the batch-invariant Triton matmul")


def _check_thor_prefill_alignment(result: Plan, args, environ) -> None:
    """Mirror the day-0 scheduler check before loading the Qwen4 weights."""
    chunk = getattr(args, "chunked_prefill_size", None)
    backend = (getattr(args, "prefill_attention_backend", None)
               or getattr(args, "attention_backend", None)
               or result.args.get("attention_backend", (None,))[0])
    if (backend != "flashinfer" or (chunk is not None and chunk <= 0)
            or getattr(args, "disaggregation_mode", None) == "decode"):
        return
    name = "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE"
    try:
        alignment = int(environ.get(name, "4096"))
    except ValueError:
        alignment = 4096  # SGLang get_int_env_var falls back on empty or invalid strings.
    if alignment <= 0:
        # SGLang rounds a truncated extend down by integer division by this value.
        raise LaunchConfigError(f"{name} must be positive for deterministic FlashInfer chunked prefill")
    if chunk is not None and chunk < alignment:
        raise LaunchConfigError(
            f"Deterministic FlashInfer prefill cannot schedule a prompt longer than {chunk} tokens. "
            f"Raise --chunked-prefill-size to at least {alignment} or lower {name} to fit the chunk.")


def _plan_qwen4_thor(result: Plan, args, environ, target, target_quant, capability) -> None:
    """Select working target backends before the day-0 graph and deterministic passes."""
    if not _single_thor(args, capability) or not has_nvfp4_moe(target, target_quant):
        return
    # The target needs CUTLASS even when the draft config is unavailable.
    if getattr(args, "moe_runner_backend", None) in (None, "auto"):
        result.args["moe_runner_backend"] = (
            CUTLASS, "Qwen4 NVFP4 on SM110: avoid missing g1_scale_c during TRT-LLM warmup")
    if _deterministic_requested(args):
        # Phase-specific flags override the common backend. If just one
        # phase is configured, SGLang otherwise picks FA3 for the other.
        if (getattr(args, "attention_backend", None) is None
                and (getattr(args, "prefill_attention_backend", None) is None
                     or getattr(args, "decode_attention_backend", None) is None)):
            result.args["attention_backend"] = (
                "flashinfer", "Qwen4 deterministic inference on SM110: the FA3 fallback requires SM80–90")
        _check_thor_prefill_alignment(result, args, environ)
        _plan_thor_invariant_mm(result, environ)


def _plan_qwen4_width(result: Plan, args, target: Mapping | None, target_quant: Mapping | None,
                      drafter: Mapping | None, capability: tuple[int, int] | None) -> int | None:
    """Width-four DFlash2 verification and bounded prefill buckets for Qwen4 on one SM120 GPU.

    On an RTX PRO 6000 (NVFP4 MoE target, DFlash2 drafter, eight slots, Marlin, immediate admission and
    breakable prefill graphs) width four served 242.4 / 1,001.4 output tok/s at one and eight clients
    against 241.5 / 825.3 at the drafter's width eight (recheck 244.9 / 999.5; stock vLLM MTP3
    212.5-215.8 / 930.6-959.1): the median acceptance length fell from 2.67 to 2.36 while the halved
    verify block made each round cheaper. The RTX 5090 launch (four slots) passes the same width and
    prefill graphs by hand (results/qwen4_dflash2_followup, results/qwen4_rtx_5090_prefill,
    benchmarks/sglang/run_qwen4_5090.sh).

    Explicit width flags win, and a drafter whose config declares another block size keeps it.
    Returns the effective width if it is four or eight, or None. The result gates the measured
    admission default regardless of whether the width comes from a flag or the checkpoint.

    The bounded prefill buckets are a stability fix, not a width-four tuning knob: every launch that
    reaches the width check gets them unless its prefill graphs are explicitly configured, including
    an explicit --speculative-dflash-block-size 8 and slot counts outside the measured four and eight.
    The automatic 4-to-4,096-token capture exhausted the 32 GB RTX 5090 (results/sm120_qwen4_launch_defaults)."""
    if (capability != (12, 0) or not has_nvfp4_moe(target or {}, target_quant)
            or drafter_kind(drafter) != "dflash2"
            or any(getattr(args, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))):
        return None
    width = dflash_block_size(args, drafter)
    resolved = width if width in (4, 8) else None
    if (width == 8 and getattr(args, "max_running_requests", None) in (4, 8)
            and getattr(args, "speculative_num_draft_tokens", None) is None
            and getattr(args, "speculative_dflash_block_size", None) is None):
        result.args["speculative_dflash_block_size"] = (
            4, "Qwen4 DFlash2 on SM120: width four measured 242.4 / 1,001.4 output tok/s at one and eight "
               "clients against 241.5 / 825.3 at width eight "
               "(--speculative-dflash-block-size 8 keeps the drafter width)")
        resolved = 4
    graph = getattr(args, "cuda_graph_config", None)
    if isinstance(graph, str):
        try:
            graph = json.loads(graph)
        except ValueError:
            pass  # SGLang validates an invalid config.
    if hasattr(graph, "to_dict"):
        graph = graph.to_dict()
    explicit_prefill = graph.get("prefill") if isinstance(graph, Mapping) else graph
    if (not explicit_prefill and not getattr(args, "disable_cuda_graph", False)
            and not getattr(args, "disable_prefill_cuda_graph", False)
            and all(getattr(args, field, None) is None for field in
                    ("cuda_graph_backend_prefill", "cuda_graph_bs_prefill", "cuda_graph_max_bs_prefill",
                     "cuda_graph_max_seq_len_prefill", "cuda_graph_prefill_max_context"))):
        # SGLang defaults to breakable on CUDA. Setting its backend explicitly would lock
        # it before SGLang checks disaggregation roles and feature compatibility.
        result.args["cuda_graph_bs_prefill"] = (
            [32, 64, 128, 256], "Qwen4 DFlash2 on SM120: the measured prefill graph buckets")
    return resolved


def drafter_kind(config: Mapping | None) -> str | None:
    names = architecture_names(config)
    if any(name.startswith("DFlash2") for name in names):
        return "dflash2"
    if any(name.startswith("DFlash") for name in names):
        return "dflash"
    return None


def dflash_block_size(args, drafter: Mapping | None) -> int | None:
    """Read the DFlash width before SGLang resolves the launch arguments."""
    # SGLang checks that the two CLI aliases agree when both are supplied.
    width = getattr(args, "speculative_num_draft_tokens", None)
    if width is None:
        width = getattr(args, "speculative_dflash_block_size", None)
    explicit = width is not None
    if not explicit and drafter:
        try:
            settings = dict(drafter.get("dflash_config") or {})
        except (TypeError, ValueError):
            settings = {}
        width = settings.get("block_size", drafter.get("block_size"))
    if width is None:
        return None
    try:
        size = int(width)
    except (TypeError, ValueError, OverflowError):
        return None
    return size if explicit or size > 0 else None


def _quantization_method_algo(config: Mapping, quant: Mapping | None) -> tuple[str, str]:
    text = text_config(config)
    embedded = config.get("quantization_config") or text.get("quantization_config") or {}
    embedded = embedded if isinstance(embedded, Mapping) else {}
    external = (quant or {}).get("quantization") or {}
    external = external if isinstance(external, Mapping) else {}
    method = str(embedded.get("quant_method") or ("modelopt" if quant else "")).lower()
    algo = str(embedded.get("quant_algo") or external.get("quant_algo") or "")
    return method, algo


def has_nvfp4_moe(config: Mapping, quant: Mapping | None) -> bool:
    text = text_config(config)
    experts = text.get("num_experts") or text.get("n_routed_experts") or 0
    # config.json carries quant_method / quant_algo; ModelOpt's hf_quant_config.json has no quant_method
    # and nests the algorithm under "quantization".
    method, algo = _quantization_method_algo(config, quant)
    return bool(experts) and method == "modelopt" and algo.upper() in ("NVFP4", "MIXED_PRECISION")


def is_nvfp4(config: Mapping, quant: Mapping | None) -> bool:
    """ModelOpt NVFP4 weights, dense or MoE (the dense 27B lists MIXED_PRECISION)."""
    method, algo = _quantization_method_algo(config, quant)
    return method == "modelopt" and algo.upper() in ("NVFP4", "MIXED_PRECISION")


def route_of(algorithm: str, environ: Mapping[str, str]) -> str:
    if not algorithm:
        return "ar"
    return "tree" if environ.get("AX_TREE", "1") != "0" else "chain"


def _int_env(environ, name):
    value = environ.get(name)
    if value in (None, ""):
        return None
    try:
        return int(value)
    except ValueError as error:
        raise LaunchConfigError(f"{name} must be an integer, got {value!r}") from error


REPLAY_WIDTHS = (8, 16)
AX_DRAFT_VERIFY_WIDTHS = (2, 4, 8)


def _plan_gdn_chain_replay(result, args, environ, target, drafter, capability):
    feature = "AX_GDN_CHAIN_REPLAY=1"
    if (getattr(args, "speculative_algorithm", None) or "").upper() not in ("DFLASH", TREE_ALGORITHM):
        raise LaunchConfigError(f"{feature} requires --speculative-algorithm DFLASH or {TREE_ALGORITHM}")
    # Width eight is the validated route. Width sixteen is experimental: the KV graph, direct
    # writer and plan reuse options check for eight themselves and leave a wider block to SGLang.
    width = dflash_block_size(args, None)
    if environ.get("AX_DRAFT_MODEL"):
        path = getattr(args, "speculative_draft_model_path", None)
        if (not path or Path(path).resolve() != Path(environ["AX_DRAFT_MODEL"]).resolve()
                or width not in AX_DRAFT_VERIFY_WIDTHS or (drafter or {}).get("model_type") != "ax_draft"
                or (drafter or {}).get("version") != 1
                or (drafter or {}).get("depth") != 7
                or getattr(args, "enable_mixed_chunk", False)):
            raise LaunchConfigError("AX_DRAFT_MODEL requires its own version 1 depth-seven model as "
                                    "--speculative-draft-model-path, width 2, 4 or 8 and standard prefill")
    elif width not in REPLAY_WIDTHS or drafter_kind(drafter) != "dflash2":
        raise LaunchConfigError(f"{feature} requires a DFlash2 drafter with --speculative-num-draft-tokens 8 "
                                "(or 16, experimental)")
    if getattr(args, "speculative_eagle_topk", None) not in (None, 1):
        raise LaunchConfigError(f"{feature} requires chain verification (top-k 1)")
    if (gdn_shape(target or {}) != (48, 48)
            or "Qwen3_5ForConditionalGeneration" not in architecture_names(target)):
        raise LaunchConfigError(f"{feature} requires the dense Qwen3.8-27B GDN target")
    if capability is None or any(getattr(args, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size")):
        raise LaunchConfigError(f"{feature} requires a single CUDA GPU with TP1, PP1 and DP1")
    if getattr(args, "disaggregation_mode", "null") not in (None, "null"):
        raise LaunchConfigError(f"{feature} requires a non-disaggregated server")
    if getattr(args, "enable_unified_memory", False):
        raise LaunchConfigError(f"{feature} does not support unified memory on SGLang 1.0.1")
    if getattr(args, "enable_linear_replayssm", False):
        raise LaunchConfigError(f"{feature} cannot be combined with --enable-linear-replayssm")
    if (environ.get("SGLANG_RAGGED_VERIFY_MODE", "static") != "static"
            or getattr(args, "enable_page_major_kv_layout", False)
            or getattr(args, "speculative_adaptive", False)):
        raise LaunchConfigError(f"{feature} requires static verify windows and the default KV layout")
    for name, value in (("mamba_ssm_dtype", "float32"), ("linear_attn_verify_backend", "triton")):
        given = getattr(args, name, None)
        if given not in (None, value):
            flag = "--" + name.replace("_", "-")
            raise LaunchConfigError(f"{feature} requires {flag} {value}, got {given}")
        result.args[name] = (value, feature)
    result.args["enable_linear_replayssm_spec"] = (True, feature)


def _plan_b12x_down128(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                       target_quant: Mapping | None, capability: tuple[int, int] | None) -> None:
    feature = "AX_NVFP4_B12X_DOWN128"
    if environ.get(feature) != "1":
        return
    if parity_requested(environ):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} is not measured with the parity or verified profiles")
    if capability is None or capability[0] != 12:
        raise LaunchConfigError(f"ax-engine-sglang: {feature} requires an SM12x GPU")
    if not is_nvfp4(target or {}, target_quant) or has_nvfp4_moe(target or {}, target_quant):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} requires a dense ModelOpt NVFP4 target")
    if getattr(args, "fp4_gemm_runner_backend", None) not in (None, "auto", CUTEDSL):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} requires --fp4-gemm-backend flashinfer_cutedsl")
    result.args["fp4_gemm_runner_backend"] = (CUTEDSL, feature)


def humming_available() -> bool:
    import importlib.metadata
    import importlib.util
    try:
        return (importlib.metadata.version("humming-kernels") == "0.1.20"
                and importlib.util.find_spec("humming") is not None)
    except (ImportError, ValueError):
        return False


def _humming_by_default(args, environ: Mapping[str, str], target: Mapping | None, target_quant: Mapping | None,
                        capability: tuple[int, int] | None, device_name: str | None) -> bool:
    """Dense NVFP4 DFlash routes on H200 with the tested humming-kernels build.

    On an H200 (five servers each against two of same-pod vLLM 0.34, results/h200_humming)
    Humming with --min-free-slots-delay 1 took the eight-client replay8 lane from -2/-10/-14% to
    +6/+7/+1% (code/math/chat) and tree32 from -3/-10/-14% to +9/+9/+1%; one client moved -2..+4%.
    Other SM90 boards can opt in explicitly."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    return (environ.get("AX_NVFP4_HUMMING") in (None, "") and environ.get("AX_AUTO_DEFAULTS", "1") != "0"
            and algorithm in ("DFLASH", TREE_ALGORITHM) and capability is not None and capability[0] == 9
            and re.search(r"\bH200\b", device_name or "", re.IGNORECASE) is not None
            and is_nvfp4(target or {}, target_quant) and not has_nvfp4_moe(target or {}, target_quant)
            and not parity_requested(environ)
            and getattr(args, "fp4_gemm_runner_backend", None) in (None, "auto", "marlin")
            and humming_available())


def _plan_nvfp4_humming(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                        target_quant: Mapping | None, capability: tuple[int, int] | None,
                        device_name: str | None) -> None:
    feature = "AX_NVFP4_HUMMING"
    by_default = _humming_by_default(args, environ, target, target_quant, capability, device_name)
    if by_default or environ.get(feature) == "1":
        if environ.get(SILU_FP4_FUSION_ENV) not in (None, "", "1"):
            raise LaunchConfigError(f"ax-engine-sglang: {feature} requires {SILU_FP4_FUSION_ENV}=1 "
                                    "because Humming consumes 16-bit activations, not prequantized FP4")
        result.default_env(environ, SILU_FP4_FUSION_ENV, "1",
                           f"{feature}: Humming consumes 16-bit activations, not prequantized FP4")
    if by_default:
        result.default_env(environ, feature, "1", "dense NVFP4 on H200 with humming-kernels 0.1.20 installed: "
                           "Humming measured faster than SGLang's Marlin W4A16 (AX_NVFP4_HUMMING=0 keeps Marlin)")
        result.args["fp4_gemm_runner_backend"] = ("marlin", feature)
        return
    if environ.get(feature) != "1":
        return
    if parity_requested(environ):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} is not measured with the parity or verified profiles")
    if capability is None or capability[0] != 9:
        raise LaunchConfigError(f"ax-engine-sglang: {feature} requires an SM90 GPU")
    if not is_nvfp4(target or {}, target_quant) or has_nvfp4_moe(target or {}, target_quant):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} requires a dense ModelOpt NVFP4 target")
    if getattr(args, "fp4_gemm_runner_backend", None) not in (None, "auto", "marlin"):
        raise LaunchConfigError(f"ax-engine-sglang: {feature} replaces the Marlin FP4 backend: "
                                "drop --fp4-gemm-backend or set it to marlin")
    result.args["fp4_gemm_runner_backend"] = ("marlin", feature)


def _plan_dflash_admission(result: Plan, args, environ: Mapping[str, str]) -> None:
    """Admit DFlash prefills one at a time at eight slots.

    SGLang 0.5.23 holds new DFlash prefills until two of eight running slots are free
    (resolve_min_free_slots: min(4, max(2, (8 + 5) // 6))). With eight clients a finished request
    frees one slot, so the next one queued for another request to finish: the server ran seven
    requests and the 27B eight-client first-token p90 reached 0.19-0.27 s. Admitting each prefill
    cut that p90 to 0.10-0.12 s on H200, B200 and RTX PRO 6000 (vLLM: 0.11-0.26 s); with
    AX_NVFP4_HUMMING it moved H200 eight-client math and chat from +3/-6% to +7/+1% against vLLM
    (replay8) and from +4/-4% to +9/+1% (tree32). Code moved -13..+6% across GPUs, inside the
    pass-to-pass spread (results/h200_humming, results/b200_gdn_prefill)."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if (algorithm not in ("DFLASH", TREE_ALGORITHM) or getattr(args, "max_running_requests", None) != 8
            or getattr(args, "min_free_slots_delay", None) is not None or parity_requested(environ)):
        return
    result.args["min_free_slots_delay"] = (
        1, "DFlash at 8 slots: SGLang otherwise holds each new prefill until 2 slots are free")


def torch_cuda_major() -> int | None:
    try:
        import torch
        return int(torch.version.cuda.split(".", 1)[0])
    except Exception:
        return None


FLASHINFER_GDN_PREFILL_MAX_CHUNK = 8192   # SGLang's own SM100 FlashInfer prefill domain


def _plan_gdn_flashinfer_prefill(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                                 capability: tuple[int, int] | None) -> None:
    """Run the Gated-DeltaNet prefills with FlashInfer on SM100 when the SSM state is fp32.

    SGLang 0.5.23 picks FlashInfer GDN prefill on SM100 only for a bf16 state pool; the DFlash
    routes keep an fp32 state, so B200 ran the FLA Triton chunk kernels, six eager launches per
    layer with 20-80 us gaps between them, where vLLM runs FlashInfer. The FlashInfer chunk kernel
    reads the fp32 pool as given. On a B200 (27B NVFP4, two warm passes each, with
    --min-free-slots-delay 1) it raised replay8 at eight clients 9-11% and tree32 at one client
    2-10%; the RTX PRO 6000 (SM120) gained nothing, so it keeps Triton (results/b200_gdn_prefill).
    Verify keeps Triton: SGLang only moves verify to FlashInfer with the FlashInfer decode."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    chunk = getattr(args, "chunked_prefill_size", None)
    if (capability is None or capability[0] != 10 or algorithm not in ("DFLASH", TREE_ALGORITHM)
            or not gdn_shape(target or {}) or parity_requested(environ)
            or getattr(args, "linear_attn_prefill_backend", None) is not None
            or getattr(args, "linear_attn_backend", None) not in (None, "triton")
            or getattr(args, "enable_deterministic_inference", False)
            or getattr(args, "rl_on_policy_target", None) is not None   # SGLang turns determinism on
            or getattr(args, "enable_mis", False)                       # SGLang turns chunking off
            or getattr(args, "enable_dynamic_chunking", False)
            or gdn_head_dims(target or {}) != (128, 128)
            or chunk is None or not 1 <= chunk <= FLASHINFER_GDN_PREFILL_MAX_CHUNK):
        return
    major = torch_cuda_major()
    if major is None or major < 13:   # SGLang refuses SM100 FlashInfer GDN prefill below CUDA 13
        return
    result.args["linear_attn_prefill_backend"] = (
        "flashinfer", "Gated-DeltaNet prefill on SM100: FlashInfer measured faster than the Triton chunk kernels")


def _plan_gdn_verify_sm120(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                           capability: tuple[int, int] | None, replay: bool) -> None:
    """The SM100 verify tiles, projection views and one-store verify conv for GDN replay on SM110 and SM120.

    All three act on the ReplaySSM ring verify, so they apply only with AX_GDN_CHAIN_REPLAY. On an RTX PRO
    6000 (27B NVFP4, eight servers against four) they lowered the mean request time of the replay route
    2.1 / 2.1 / 2.5% at one client (code / math / chat) and 0.6 / 1.5 / 2.4% at eight, and of the tree
    server's replay chain rounds -0.8 / 3.0 / 2.9% at eight (eight servers against two). One-client greedy
    outputs did not change on either route (24 / 24 prompts on every server); the ring tile sums in
    another order, so outputs can differ in fp32 rounding (results/rtx_pro_6000_tree_replay). On a Jetson
    Thor (SM110, 27B NVFP4, four slots, two replay 8 servers against two) the replay route was 1.1 / 1.1 /
    1.4% faster by mean request time at one client, 1.5 / 1.7 / 1.7% at two and 1.9 / 2.2 / 2.4% at four,
    with one-client outputs unchanged on 24 / 24 prompts (results/thor_batched_trees)."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if (capability is None or capability[0] not in (11, 12) or not replay
            or algorithm not in ("DFLASH", TREE_ALGORITHM)
            or not gdn_shape(target or {}) or gdn_head_dims(target or {}) != (128, 128)
            or parity_requested(environ)):
        return
    for name, what in (("AX_GDN_VERIFY_TILES", "the narrower ring and conv tiles (the ring tile changes fp32 "
                                               "summation order)"),
                       ("AX_GDN_VERIFY_VIEWS", "projection views replace a per-layer copy"),
                       ("AX_GDN_VERIFY_CONV", "the chain verify conv stores each window column once")):
        result.default_env(environ, name, "1", f"GDN replay verify on SM{capability[0]}0: {what}")


def _plan_tree_replay(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                      drafter: Mapping | None, capability: tuple[int, int] | None) -> bool:
    """Whether the tree server's chain rounds use GDN replay by default (SM100, SM110 and SM120, multi-user
    tree launch).

    A tree server keeps one state snapshot per chain position and slot for its chain rounds: 10.1 GB at
    eight slots on Qwen3.8-27B, written on every verify. With AX_GDN_CHAIN_REPLAY the chain rounds write the
    ReplaySSM ring and fold the accepted prefix instead, and tree rounds are unchanged (the fused tree
    verify already writes the accepted state itself under AX_SSM_POSITIONS). On an RTX PRO 6000 (27B
    NVFP4, tree 32, chain width 8, two servers against six) the eight-client mean request time fell
    13.9 / 8.7 / 12.3% (code / math / chat), one-client greedy outputs were identical on 24 / 24 prompts,
    and the server used 9.9 GB less (results/rtx_pro_6000_tree_replay).

    On a B200 (SM100; triton target attention, AX_CHAIN_ATTN=trtllm_mha chain rounds, FlashInfer GDN
    prefill in the prefill graph) the tree server's mean request time against five AX replay 8 servers was
    -7.6 / -6.5 / -13.1% at two clients and -15.6 / -14.6 / -18.0% at eight with the snapshots (two
    servers), -2.1 / -1.0 / -4.3% and -3.2 / -4.1 / -4.5% with replay chain rounds (two servers), and
    +2.3 / +2.7 / -0.3% and -0.2 / -2.0 / -2.9% with the ring verify kernels of _plan_gdn_verify_sm100 as
    well (four servers), while one client stayed 26.7 / 14.4 / 6.6% ahead of replay 8 and used 10 GB less;
    one-client greedy outputs were identical on 24 / 24 prompts (results/b200_tree_replay). SM100 therefore
    takes the default with AX_CHAIN_ATTN too, which SM120 did not measure.

    On a Jetson Thor (SM110, 27B NVFP4, tree 32, four slots, two servers against two) replay chain rounds
    were 4.8 / 5.3 / 6.1% faster by mean request time at two clients and 9.7 / 10.5 / 11.9% at four, and
    19.0 / 20.7 / 24.0% at eight clients with eight slots (one server each); one client was within 1%,
    outputs were identical on 24 / 24 prompts, and the server used about 10 GB less
    (results/thor_batched_trees).

    On an H200 replay chain rounds were faster at eight clients and slower at two
    (results/h200_tree_replay), so SM90 and other GPUs keep the snapshots unless AX_GDN_CHAIN_REPLAY=1 is
    set."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if (capability is None or capability[0] not in (10, 11, 12) or algorithm != TREE_ALGORITHM
            or parity_requested(environ)
            or environ.get("AX_GDN_CHAIN_REPLAY") not in (None, "")      # set either way by the user
            or route_of(algorithm, environ) != "tree" or not _int_env(environ, "AX_SSM_POSITIONS")
            or environ.get("FC1_FUSED", "1") != "1" or environ.get("AX_BTREE_NATIVE") == "1"
            or (environ.get("AX_CHAIN_ATTN") and capability[0] != 10) or environ.get("AX_CHAIN_WIDTH") != "8"
            # every chain graph and draft width, as the replay rule of PluginConfig requires
            or any(width != "8" for name in ("AX_CHAIN_GRAPH_WIDTHS", "AX_CHAIN_DRAFT_WIDTHS")
                   for width in environ.get(name, "").replace(",", " ").split())
            or environ.get("AX_CHAIN_SCHEDULE") or environ.get("AX_CHAIN_WIDTH_BY_BATCH")
            or environ.get("AX_POLICY_MODE", "static") == "adaptive"
            or environ.get("AX_GDN_RECURRENT_VERIFY") == "1" or environ.get("AX_GDN_UNPACKED_DECODE") == "1"
            or (getattr(args, "max_running_requests", None) or 1) < 2):
        return False
    try:   # the replay launch rules decide; a launch they refuse keeps the snapshots
        _plan_gdn_chain_replay(Plan(), args, {**environ, "AX_GDN_CHAIN_REPLAY": "1"}, target, drafter, capability)
    except LaunchConfigError:
        return False
    result.default_env(environ, "AX_GDN_CHAIN_REPLAY", "1",
                       f"tree server on SM{capability[0]}0: chain rounds fold the accepted prefix instead of "
                       "keeping state snapshots (10 GB less at eight slots; tree rounds unchanged)")
    return True


def _plan_btree(result: Plan, args, environ: Mapping[str, str], capability: tuple[int, int] | None,
                eligible: bool) -> None:
    """Batched lattice trees for the SM110 or SM120 tree server whose chain rounds use GDN replay.

    A greedy decode batch of two to BTREE_MAX requests gets one tree per request instead of a width-8
    chain round; a single request keeps its tree and larger batches keep chain rounds. Mean request time
    against the same launch without AX_BTREE, 27B NVFP4 with 32-node trees (code / math / chat): RTX PRO
    6000, eight slots, four servers against three: +28.0 / +19.3 / +13.0% at two clients, +19.8 / +14.9 /
    +3.2% at four, +3.4 / +4.8 / -0.9% at eight (AX_BTREE=4 gave the same up to four clients and -2.1 /
    -1.3 / +1.3% at eight); RTX 5090: +28.5 / +27.1 / +19.4% at two clients (two slots, five servers
    each) and +8.4 / +18.3 / +11.8% at four (four slots, three against four). One-client greedy outputs
    were identical on 24 / 24 prompts on both cards, and the server used 0.2-0.7 GB more
    (results/sm120_batched_trees). Without replay the batched launch was 16% slower at eight clients, so
    the default follows replay.

    On a Jetson Thor (SM110, FlashInfer CUTLASS FP4 GEMMs) against replay chain rounds: +21.7 / +27.6 /
    +17.8% at two clients and +29.0 / +22.2 / +7.4% at four (four slots, four servers against two), and
    +22.4 / +17.2 / +2.4% at eight clients with eight slots and AX_BTREE=8 (three servers against one;
    AX_BTREE=4 there: +0.8 / +1.1 / +0.8%); 16-node trees were no faster at four clients. One-client outputs were identical on
    24 / 24 prompts (results/thor_batched_trees).

    Measured with FC1_TREE_N 16 and 32 only; on a B200 with the SM100 defaults batched trees were 6.7%
    faster on code at two clients and 10-18% slower on chat from two (results/b200_tree_replay), and on an
    H200 faster on code and slower on chat."""
    slots = getattr(args, "max_running_requests", None) or 1
    if (not eligible or capability is None or capability[0] not in (11, 12) or slots < 2
            or route_of((getattr(args, "speculative_algorithm", None) or "").upper(), environ) != "tree"
            or any(environ.get(name, "1") != "1" for name in ("FC1_FUSED", "FC1_TREE64", "FC1_BRANCH_PILOT"))
            or environ.get("FC1_TREE_N", "32") not in ("16", "32")
            # Measured together on SM110 only.
            or (environ.get("AX_TREE_SAMPLING") == "1" and capability[0] != 11)
            or environ.get("AX_BTREE_NATIVE") == "1"):
        return
    batch = min(BTREE_MAX, slots)
    result.default_env(environ, "AX_BTREE", batch,
                       f"tree server on SM{capability[0]}0 with replay: a greedy batch of 2 to {batch} requests "
                       "gets one tree each instead of a chain round (AX_BTREE=0 keeps chain rounds)")


# Nodes per request of the batched trees by request count on the Jetson Thor tree server (_plan_btree_nodes).
BTREE_NODES_SM110 = "2:32,5:16"
# The same table on the SM120 tree server: the 16-node tree pays off one step earlier (_plan_btree_nodes).
BTREE_NODES_SM120 = "2:32,4:16"


def _resolved(environ: Mapping[str, str], result: Plan, name: str, default: str = "") -> str:
    """A setting as the launch will see it: the user's value, else this plan's default."""
    value = environ.get(name)
    return result.env.get(name, (default,))[0] if value in (None, "") else value


def _plan_btree_nodes(result: Plan, args, environ: Mapping[str, str], table: str, first: int) -> None:
    """16-node batched trees from `first` requests on the SM110 or SM120 tree server (Qwen3.8-27B NVFP4,
    DFlash2, 32-node trees, replay chain rounds).

    A 16-node round is shorter and commits fewer tokens, and the round-time ratio of 32 to 16 nodes grows
    with the batch. On an RTX PRO 6000 (eight slots, the replay launch of _plan_btree) a 16-node batched launch
    against the 32-node one, mean request time over chain rounds (code / math / chat): +37.1 / +16.4 /
    +9.8% against +19.8 / +14.9 / +3.2% at four clients and +9.0 / +4.3 / +0.3% against +3.4 / +4.8 /
    -0.9% at eight, while at two clients 32 nodes led (+28.0 / +19.3 / +13.0% against +25.2 / +8.6 /
    +7.8%), so the table switches at four (results/sm120_batched_trees). On a four-slot RTX 5090, two launches per arm
    directly compared this table to fixed 32 nodes. Mean C4 code request time fell 3.6% and 5.4%,
    math 0.1% and 2.6%, and chat 2.7% and 2.6% (results/sm120_qwen4_launch_defaults). Up to three requests the
    rounds are the 32-node launch's; from four the greedy outputs differ from it.

    On a Jetson Thor (SM110) the table switches at five: 16 nodes from three requests lost 4.2% on chat at four
    clients. With FlashInfer attention, the default there, 2:32,5:16 against 32 nodes at every
    batch size (two servers against two on each of two Thors, mean request time): +4.3% and +5.0% at
    eight clients with short prompts and +14.1% and +14.4% with 24,576 cached tokens a request. Six
    clients gained less than the interval, and one to four run the same rounds. With Triton attention it
    measured +8.3% and +8.0% at eight (results/thor_batched_trees). So the table does not depend on
    which of the two backends a launch takes.

    Measured with four and eight slots on SM120, six and eight on SM110. AX_BTREE_NODES_BY_BATCH=0 keeps 32
    nodes at every batch size.

    The table is read at the batch size of the decode graph a round replays. SGLang captures every size up
    to eight unless the launch lists its own (`--cuda-graph-bs-decode`); a list without size `first - 1`
    would run that batch on a larger graph and so on 16 nodes, which was not measured, and keeps 32 nodes.
    So does a launch whose largest decode graph is below `first` (`--cuda-graph-max-bs-decode`)."""
    batch = _resolved(environ, result, "AX_BTREE").strip()
    sizes, largest = _decode_graph_bounds(args)
    try:
        if sizes is not None:
            captured = {int(size) for size in sizes}
            # SGLang derives the maximum from the explicit list, overriding max_bs.
            padded = (first - 1) not in captured or max(captured, default=0) < first
        else:
            padded = largest is not None and int(largest) < first
    except (TypeError, ValueError):
        padded = True
    nodes = _resolved(environ, result, "FC1_TREE_N", "32").strip().lstrip("0") or "0"
    if (not batch.isdecimal() or int(batch) < first or nodes != "32"
            or (getattr(args, "max_running_requests", None) or 1) < first
            or padded or _resolved(environ, result, "FC1_FUSED", "1") != "1"
            or environ.get("AX_BTREE_NATIVE") == "1"):   # the table needs the fused batched trees
        return
    label = "SM120" if table == BTREE_NODES_SM120 else "SM110"
    result.default_env(environ, "AX_BTREE_NODES_BY_BATCH", table,
                       f"Qwen3.8-27B NVFP4 tree server on {label}: batches of {first} or more requests take "
                       "16-node trees, measured faster at the larger client counts (greedy outputs differ "
                       f"from {first} requests; AX_BTREE_NODES_BY_BATCH=0 keeps 32 nodes)")


ATTENTION_FLAGS = ("attention_backend", "decode_attention_backend", "prefill_attention_backend")
# Longest context, in tokens, at which a single request keeps its tree on the Jetson Thor tree server (_plan_tree_context).
TREE_MAX_CONTEXT_SM110 = 65536


def _plan_tree_context(result: Plan, args, environ: Mapping[str, str]) -> None:
    """Trees for sampled single requests on the SM110 tree server, and chain rounds past a context length.

    A tree round of the 27B NVFP4 target accepts 1.4 to 1.5 times the tokens of a width-8 chain round at any
    context length, while its cost rises from 1.05 times a chain round's without a context to 1.6 times at
    122,880 tokens. One client on two Thors, FlashInfer attention, sampled at temperature 0.55: the tree decoded
    38-46% faster without a context, 25-33% at 16,384 cached tokens, 12-16% at 32,768 and 4-11% at 65,536;
    the chain was 4-6% faster at 98,304 and 6-13% at 122,880. Greedy requests were alike
    (results/tree_context_crossover).

    The runs did not settle the lengths between, so the limit is a precaution and not a measured crossover: the
    longest measured length at which the tree led on both hosts. Batched trees have no limit; they were not
    measured by length. Not for Triton attention, deterministic inference or a single slot, where neither the
    costs nor the chain rounds are the measured ones."""
    if ((getattr(args, "max_running_requests", None) or 1) < 2      # one slot has no chain graph of its own
            or any(getattr(args, name, None) == "triton" for name in ATTENTION_FLAGS)):
        return
    result.default_env(environ, "AX_TREE_SAMPLING", "1",
                       "Qwen3.8-27B NVFP4 tree server on SM110: a sampled single request gets a tree too "
                       "(AX_TREE_SAMPLING=0 keeps chain rounds)")
    result.default_env(environ, "AX_TREE_MAX_CONTEXT", TREE_MAX_CONTEXT_SM110,
                       "Qwen3.8-27B NVFP4 tree server on SM110: a single request with a longer context gets chain "
                       "rounds (AX_TREE_MAX_CONTEXT=0 keeps the tree at every length)")


TREE_ATTENTION_SM110 = (
    "triton", "Qwen3.8-27B NVFP4 tree server on SM110 with deterministic inference: SGLang would pick FA3 "
              "here, and turns the radix cache off with FlashInfer (--attention-backend overrides this)")


def _tree32_launch(args, environ: Mapping[str, str]) -> bool:
    """A tree launch with 32-node trees and launch defaults, on any GPU and model."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    nodes = environ.get("FC1_TREE_N") or "32"
    return (algorithm == TREE_ALGORITHM and environ.get("AX_AUTO_DEFAULTS", "1") != "0"
            and route_of(algorithm, environ) == "tree" and not parity_requested(environ)
            and not environ.get("AX_CHAIN_ATTN") and nodes.strip().lstrip("0") == "32"
            and not getattr(args, "enable_mis", False))   # SGLang's multi-item scoring needs FlashInfer attention


def tree_attention_candidate(args, environ: Mapping[str, str]) -> bool:
    """The conditions of `tree_attention_sm110` that need neither the GPU nor a config file."""
    return (_tree32_launch(args, environ)
            and all(getattr(args, name, None) is None for name in ATTENTION_FLAGS))


def tree_rounds_as_measured(args, environ: Mapping[str, str], result: Plan) -> bool:
    """Whether a tree launch serves its rounds the way the SM110 defaults were measured: one slot
    (tree rounds only), or replay chain rounds with batched trees, set by the user or by this plan."""
    if (getattr(args, "max_running_requests", None) or 1) == 1:
        return True

    batch = _resolved(environ, result, "AX_BTREE").strip()
    return _resolved(environ, result, "AX_GDN_CHAIN_REPLAY") == "1" and batch.isdecimal() and int(batch) >= 2


def _thor_tree_pair(target: Mapping | None, target_quant: Mapping | None, drafter: Mapping | None) -> bool:
    target = target or {}
    return (gdn_shape(target) == (48, 48)
            and "Qwen3_5ForConditionalGeneration" in architecture_names(target)
            and is_nvfp4(target, target_quant) and not has_nvfp4_moe(target, target_quant)
            and drafter_kind(drafter) == "dflash2")


def _plan_thor_bf16_tiles(result, args, environ, target, target_quant, drafter, capability):
    if (environ.get("AX_AUTO_DEFAULTS", "1") == "0" or not _single_thor(args, capability)
            or not getattr(args, "enable_deterministic_inference", False)
            or getattr(args, "rl_on_policy_target", None) is not None
            or getattr(args, "max_running_requests", None) not in (4, 8)):
        raise LaunchConfigError("AX_THOR_BF16_TILES requires launch defaults, one SM110 GPU, four or eight "
                                "slots and --enable-deterministic-inference without --rl-on-policy-target")
    for suffix in ("DEEPGEMM", "FALLBACK_VARIANT"):
        name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_" + suffix
        if environ.get(name, "").lower() not in ("", "0", "false", "no", "n", "off"):
            raise LaunchConfigError(f"AX_THOR_BF16_TILES requires {name}=0")
    text = text_config(target or {})
    if ((getattr(args, "speculative_algorithm", None) or "").upper() != "DFLASH"
            or not is_qwen4(target or {}) or not has_nvfp4_moe(target or {}, target_quant)
            or text.get("hidden_size") != 2048 or text.get("num_hidden_layers") != 40
            or drafter_kind(drafter) != "dflash2" or drafter.get("hidden_size") != 2048
            or drafter.get("dtype", drafter.get("torch_dtype")) != "bfloat16"
            or drafter.get("quantization_config") or dflash_block_size(args, None) not in (4, 8)
            or not getattr(args, "speculative_use_block_verification", False)
            or getattr(args, "speculative_draft_attention_backend", None) != "triton"):
        raise LaunchConfigError("AX_THOR_BF16_TILES requires Qwen4-35B-A3B NVFP4, a BF16 DFlash2 draft, "
                                "width four or eight, Triton draft attention and block verification")
    result.notes.append("AX_THOR_BF16_TILES uses smaller output tiles for selected deterministic "
                        "BF16 matrix multiplications on Jetson Thor.")


def _plan_mixed_selector(result, args, environ, target, target_quant, drafter, capability):
    if (environ.get("AX_AUTO_DEFAULTS", "1") == "0" or not _single_thor(args, capability)
            or (getattr(args, "speculative_algorithm", None) or "").upper() != "DFLASH"
            or not getattr(args, "enable_deterministic_inference", False)
            or getattr(args, "rl_on_policy_target", None) is not None):
        raise LaunchConfigError("AX_DFLASH_MIXED_GREEDY requires launch defaults, one SM110 GPU, native "
                                "DFLASH and --enable-deterministic-inference without --rl-on-policy-target")
    block_verify = getattr(args, "speculative_use_block_verification", False)
    if environ.get("AX_GDN_CHAIN_REPLAY") == "1":
        # Tendem's training block and pairing record name 16. Require an explicit
        # width for the standalone chain before applying any pairing defaults.
        if (not _thor_tree_pair(target, target_quant, drafter)
                or not is_tendem_nvfp4(drafter.get("quantization_config"))
                or dflash_block_size(args, None) != 8 or block_verify
                or getattr(args, "attention_backend", None) != "triton"
                or any(getattr(args, k, None) not in (None, "triton") for k in
                       ("prefill_attention_backend", "decode_attention_backend", "speculative_draft_attention_backend"))
                or not getattr(args, "disable_radix_cache", False)):
            raise LaunchConfigError("AX_DFLASH_MIXED_GREEDY with replay requires Qwen3.8-27B NVFP4, the "
                                    "Tendem NVFP4 draft, explicit width 8, Triton attention and "
                                    "--disable-radix-cache without block verification")
        _plan_thor_invariant_mm(result, environ)
    elif (not is_qwen4(target or {}) or not has_nvfp4_moe(target or {}, target_quant)
          or drafter_kind(drafter) != "dflash2" or not block_verify or dflash_block_size(args, drafter) not in (4, 8)):
        raise LaunchConfigError("AX_DFLASH_MIXED_GREEDY without replay requires Qwen4 NVFP4 DFlash2, "
                                "width 4 or 8 and --speculative-use-block-verification")
    result.notes.append("AX_DFLASH_MIXED_GREEDY uses the greedy argmax tie order for greedy rows "
                        "in mixed DFlash2 selector batches.")


def tree_attention_sm110(args, environ: Mapping[str, str], target: Mapping | None,
                         target_quant: Mapping | None, drafter: Mapping | None,
                         capability: tuple[int, int] | None) -> tuple[str, str] | None:
    """Triton target attention for the Qwen3.8-27B NVFP4 tree server on a Jetson Thor (SM110).

    `plan()` takes it with deterministic inference only, and only with `tree_rounds_as_measured()`. There
    SGLang 1.0.1 falls back to FA3 on SM110 and turns the radix cache off with FlashInfer attention, and
    the repeatability tests ran with Triton (results/thor_nvfp4_hotpath). SGLang gives the DFlash2 drafter the
    target's backend unless `--speculative-draft-attention-backend` names one.

    0.6.5 to 1.1.0 took Triton for every such launch. It was 1.3-4.9% faster by mean request time over code,
    math and chat with 120 short prompts per workload (results/thor_batched_trees). With about 100,000
    cached tokens in context it is much slower: one client, two sessions of two 512-token turns at three
    sampling settings on one Thor took 25.7 s a turn against 15.4 s with FlashInfer attention, a chain round
    169 against 115 ms, a tree round 317 against 174 ms, and loading 98,304 tokens 144 against 116 s. The
    launch does not know how long its requests will be, so FlashInfer attention is the default and
    `--attention-backend triton` opts in.

    SGLang resolves the attention backend before the steps `resolve()` hooks into, so `resolve_attention()`
    runs the same plan ahead of that step and declares the choice."""
    if (capability is None or capability[0] != 11 or not tree_attention_candidate(args, environ)
            or not _thor_tree_pair(target, target_quant, drafter)):
        return None
    return TREE_ATTENTION_SM110


def _plan_gdn_verify_sm100(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                           capability: tuple[int, int] | None, replay: bool = False) -> None:
    """Narrower verify tiles and projection views for the fp32-state GDN DFlash verify on SM100.

    AX_GDN_VERIFY_TILES launches the ReplaySSM ring verify on a 16-wide value tile and the window-saving
    verify conv on 64 channels (33 against 46 us and 8.6 against 11.8 us at eight requests);
    AX_GDN_VERIFY_VIEWS feeds the verify from the projection's own views instead of a per-layer copy and
    drops a per-layer mask that only pipeline-parallel stable rows read. On a B200 (27B NVFP4 replay8,
    four servers against three same-pod vLLM 0.34 servers) the two took eight clients from
    -5.5/-6.7/-7.2% to +2.6/-3.6/+2.0% (code/math/chat) and one client from -14.5/-5.6/-8.8% to
    -8.6/-1.1/-1.6%. The views and the conv tile leave outputs bitwise unchanged; the ring tile sums
    in another order and changed 5 of 24 one-client greedy outputs (results/b200_gdn_verify)."""
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if (capability is None or capability[0] != 10 or algorithm not in ("DFLASH", TREE_ALGORITHM)
            or not gdn_shape(target or {}) or gdn_head_dims(target or {}) != (128, 128)
            or parity_requested(environ)):
        return
    result.default_env(environ, "AX_GDN_VERIFY_TILES", "1",
                       "GDN verify on SM100: the narrower ring and conv tiles measured faster "
                       "(the ring tile changes fp32 summation order)")
    if capability == (10, 0) and not environ.get("AX_CHAIN_ATTN"):   # chain rounds on SGLang's Triton verify
        result.default_env(environ, "AX_VERIFY_COMBINE", "1",
                           "chain verify attention on SM100: four warps join prefix and draft with half the machine "
                           "code (changes fp32 summation order)")
    if algorithm == TREE_ALGORITHM and not replay:   # both act on the ReplaySSM ring verify of chain rounds
        return
    result.default_env(environ, "AX_GDN_VERIFY_VIEWS", "1",
                       "GDN verify on SM100: projection views replace a per-layer copy, outputs unchanged")
    # The chain verify conv on deduplicated windows: 5.0 against 9.4 us per launch at eight requests,
    # bitwise equal; six servers each way on a B200 lowered the eight-client mean request time 1.0 / 0.1 /
    # 2.7% (code / math / chat); launches of fewer than four requests keep SGLang's kernel, which was 0.5%
    # faster at one client (results/b200_gdn_prefill_break).
    result.default_env(environ, "AX_GDN_VERIFY_CONV", "1",
                       "GDN verify on SM100: the chain verify conv stores each window column once, "
                       "outputs unchanged")


def _plan_gdn_prefill_sm100(result: Plan, args, environ: Mapping[str, str], target: Mapping | None,
                            capability: tuple[int, int] | None) -> None:
    """Use the SM100 in-place FlashInfer prefill. Leave AX graph capture opt-in.

    The B200 v1 run required AX_GDN_PREFILL_GRAPH=0 (results/b200_sglang_v1_speed).
    Keep SGLang's own breakable graphs and size the AX tables only when requested.
    The earlier graph measurements in results/b200_gdn_prefill_graph used 0.5.23.
    """
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if (capability is None or capability[0] != 10 or algorithm not in ("DFLASH", TREE_ALGORITHM)
            or not gdn_shape(target or {}) or gdn_head_dims(target or {}) != (128, 128)
            or parity_requested(environ)):
        return
    result.default_env(environ, "AX_GDN_PREFILL_POOL", "1",
                       "GDN prefill on SM100: FlashInfer runs in place on the state pool, outputs unchanged")
    if getattr(args, "disable_prefill_cuda_graph", False) or environ.get("AX_GDN_PREFILL_GRAPH") != "1":
        return
    max_running = getattr(args, "max_running_requests", None)
    if (environ.get("AX_GDN_PREFILL_GRAPH_KERNEL", "break") == "break"
            and max_running is not None and max_running > 8):
        result.default_env(environ, "AX_GDN_PREFILL_GRAPH_SEQS", str(max_running),
                           "GDN prefill on SM100: cover every running slot; exact launches have no padding cost")


def plan(args, environ: Mapping[str, str], target: Mapping | None, drafter: Mapping | None,
         target_quant: Mapping | None = None, capability: tuple[int, int] | None = None,
         device_name: str | None = None, pairing: Mapping | None = None,
         runtime: str = SGLANG_RELEASE) -> Plan:
    """Decide defaults for one launch. `args` is the raw (unresolved) ServerArgs.

    `pairing` is the drafter's optional tendem.json record: it supplies the trained draft block
    when no flag names one, and advises on the measured target and runtime requirements."""
    result = Plan()
    config_error = target_config_error(target, target_quant)
    if config_error:
        raise LaunchConfigError(f"invalid target config.json: {config_error}")
    verified = verified_requested(environ)
    algorithm = (getattr(args, "speculative_algorithm", None) or "").upper()
    if environ.get("AX_THOR_BF16_TILES") == "1":
        _plan_thor_bf16_tiles(result, args, environ, target, target_quant, drafter, capability)
    if environ.get("AX_DFLASH_MIXED_GREEDY") == "1":
        _plan_mixed_selector(result, args, environ, target, target_quant, drafter, capability)
    if environ.get("AX_DFLASH_DRAFT_VOCAB") == "1":
        if algorithm != "DFLASH":
            raise LaunchConfigError("AX_DFLASH_DRAFT_VOCAB requires native DFLASH")
        if environ.get("AX_QWEN4_STABLE_HC") == "1":
            if (capability not in (None, (11, 0)) or not is_qwen4(target or {})
                    or not has_nvfp4_moe(target or {}, target_quant) or drafter_kind(drafter) != "dflash2"
                    or _deterministic_requested(args)):
                raise LaunchConfigError("AX_DFLASH_DRAFT_VOCAB with stable HC requires Qwen4 NVFP4 DFlash2 "
                                        "on SM110 without --enable-deterministic-inference or --rl-on-policy-target")
            result.notes.append("AX_DFLASH_DRAFT_VOCAB uses the draft subset only on eligible greedy "
                                "FlashInfer or supported Triton draft graphs. Target verification uses "
                                "the full vocabulary.")
    if environ.get("AX_QWEN4_MTP3") == "1":
        if environ.get("AX_QWEN4_STABLE_HC") == "1":
            raise LaunchConfigError("AX_QWEN4_MTP3=1 uses the native worker without AX patches; "
                                    "unset AX_QWEN4_STABLE_HC")
        if not is_qwen4(target or {}) or algorithm not in ("NEXTN", "EAGLE"):
            raise LaunchConfigError("AX_QWEN4_MTP3=1 requires Qwen4-35B-A3B with native NEXTN/MTP")
        draft_path = getattr(args, "speculative_draft_model_path", None)
        if draft_path and draft_path != getattr(args, "model_path", None):
            raise LaunchConfigError("AX_QWEN4_MTP3=1 uses the target's MTP head, not an external drafter")
        if verified:
            raise LaunchConfigError("AX_QWEN4_MTP3=1 is not an exact-output qualified route")
        for key, expected in (("speculative_num_steps", 3), ("speculative_eagle_topk", 1),
                              ("speculative_num_draft_tokens", 4)):
            if getattr(args, key, None) != expected:
                raise LaunchConfigError(f"AX_QWEN4_MTP3=1 requires --{key.replace('_', '-')} {expected}")
        result.notes.append("Qwen4 native MTP3: use SGLang's MTP worker without AX DFlash2 patches")
        return result
    if (environ.get("AX_AUTO_DEFAULTS", "1") != "0"
            and getattr(args, "enable_deterministic_inference", False)
            and getattr(args, "device", None) in (None, "cuda") and capability == (12, 0)
            and all(getattr(args, name, 1) == 1 for name in ("tp_size", "pp_size", "dp_size"))
            and is_qwen4(target or {}) and has_nvfp4_moe(target or {}, target_quant)):
        # The pinned SGLang QSA deterministic call requests graph-safe
        # FlashInfer FilteredTopK; it cannot launch on these SM120 cards.
        # The stable tensor selector keeps the same index contract.
        # results/qwen4_sm120_deterministic/REPORT.md
        result.default_env(environ, "AX_QSA_STABLE_TOPK", "1",
                           "Qwen4 NVFP4 deterministic mode on SM120: use the stable QSA selector")
    if environ.get("AX_QWEN4_STABLE_HC") == "1":
        from .ax_qwen4_stable_hc import launch_error

        if error := launch_error(args, capability, is_qwen4(target or {})):
            raise LaunchConfigError(error)
        result.notes.append("Qwen4 stable HC: skip the atomic target mixer; not an exact-output profile")
    if verified and environ.get("AX_GDN_CHAIN_REPLAY") == "1":
        raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified does not cover "
                                "AX_GDN_CHAIN_REPLAY=1 (replay was compared with stock DFlash2, not with AR)")
    if verified and environ.get("AX_NVFP4_VERIFY_PARITY") == "0":
        raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified contradicts AX_NVFP4_VERIFY_PARITY=0")
    if verified and environ.get("AX_AUTO_DEFAULTS", "1") == "0":
        raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified needs the launch defaults "
                                "(AX_AUTO_DEFAULTS=0 skips the qualification check)")
    if environ.get("AX_QUALITY_PROFILE") == "fast":
        result.notes.append("fast profile: this launch makes no exact-output claim")
    if pairing is not None and (not isinstance(pairing, Mapping) or pairing.get("schema") != PAIRING_SCHEMA):
        schema = pairing.get("schema") if isinstance(pairing, Mapping) else type(pairing).__name__
        result.notes.append(f"ignoring the drafter's tendem.json: unknown schema "
                            f"{schema!r} (expected {PAIRING_SCHEMA})")
        pairing = None
    pairing_block = None
    if pairing is not None and algorithm:
        result.notes.extend(pairing_notes(pairing, getattr(args, "model_path", None),
                                          getattr(args, "revision", None)))
    block = pairing_block_size(pairing)
    if (block is not None and algorithm in (TREE_ALGORITHM, "DFLASH")
            and environ.get("AX_AUTO_DEFAULTS", "1") != "0"
            and not verified and not parity_requested(environ) and dflash_block_size(args, None) is None):
        result.args["speculative_num_draft_tokens"] = (
            block, PAIRING_REASON + " (an explicit draft-tokens flag wins)")
        pairing_block = block
        # Let every downstream planner see the record's block just like a CLI flag, including
        # the early Qwen4 branch which otherwise infers its width from the checkpoint.
        args = copy.copy(args)
        args.speculative_num_draft_tokens = block
        drafter_block = dflash_block_size(None, drafter)
        if drafter_block is not None and drafter_block != block:
            result.notes.append(f"the drafter config lists block_size {drafter_block}; drafting {block} "
                                "tokens per round from the pairing record "
                                "(FC1_DRAFT_BLOCK follows the record on the tree route)")
    if environ.get("AX_AUTO_DEFAULTS", "1") != "0" and is_qwen4(target or {}):
        if algorithm == TREE_ALGORITHM:
            raise LaunchConfigError("Qwen4-35B-A3B uses --speculative-algorithm DFLASH; "
                                    "FC1_DFLASH_TREE does not support its QSA and hyper-connections")
        if algorithm == "DFLASH" and not parity_requested(environ) and environ.get("AX_GDN_CHAIN_REPLAY") != "1":
            _plan_qwen4_dflash(result, args)
            _plan_qwen4_thor(result, args, environ, target, target_quant, capability)
            # The single-GPU SM120 admission A/B used the measured widths (results/qwen4_dflash2_followup).
            if _plan_qwen4_width(result, args, target, target_quant, drafter, capability) in (4, 8):
                _plan_dflash_admission(result, args, environ)
            result.notes.append("Qwen4 DFlash2 uses native verification and requires an SGLang build "
                                "with Qwen4 DFlash hidden-state capture")
            # The Qwen4 build's own MoE resolution works on SM120.
            return result
    if (getattr(args, "speculative_algorithm", None) and getattr(args, "disable_prefill_cuda_graph", False)
            and not parity_requested(environ)):
        # Eager prefills take 2-3x as long and each one stalls the running decode batch: on two B200s
        # (Flash Next TP2, MTP3 and MTP7) they cost 26-45% at four clients, on an RTX PRO 6000 (27B NVFP4
        # stock, tree and replay) 7-16% at one client and 16-34% at eight
        # (results/b200x2_flash_next_prefill_graph, results/rtx_pro_6000_prefill_graph).
        result.notes.append("--disable-prefill-cuda-graph: prefills run eagerly and stall the decode batch; "
                            "this cost 16-45% of the 4- and 8-client throughput measured on B200 and RTX PRO "
                            "6000. Drop the flag unless the parity path needs it")
    _plan_nvfp4_humming(result, args, environ, target, target_quant, capability, device_name)
    if environ.get("AX_AUTO_DEFAULTS", "1") != "0":
        _plan_dflash_admission(result, args, environ)
        _plan_gdn_flashinfer_prefill(result, args, environ, target, capability)
        _plan_gdn_prefill_sm100(result, args, environ, target, capability)
    replay = environ.get("AX_GDN_CHAIN_REPLAY") == "1"
    if environ.get("AX_AUTO_DEFAULTS", "1") != "0":
        replay = _plan_tree_replay(result, args, environ, target, drafter, capability) or replay
        _plan_gdn_verify_sm100(result, args, environ, target, capability, replay)
        _plan_gdn_verify_sm120(result, args, environ, target, capability, replay)
    if replay:
        _plan_gdn_chain_replay(result, args, environ, target, drafter, capability)
        _plan_b12x_down128(result, args, environ, target, target_quant, capability)
        if (getattr(args, "speculative_algorithm", None) or "").upper() != TREE_ALGORITHM:
            return result   # the tree server goes on to its own defaults; replay serves its chain rounds
    if environ.get("AX_AUTO_DEFAULTS", "1") == "0":
        return result
    if not target and algorithm and algorithm != TREE_ALGORITHM:
        result.notes.append("could not read the target's config.json: the NVFP4 MoE backend and "
                            "AX_QSA_RING defaults were not derived; set them explicitly if needed")
    target = target or {}

    # NVFP4 MoE on SM110 (Jetson Thor) / SM120: SGLang 0.5.23 `auto` picks FlashInfer TRT-LLM (SM100
    # only) for the runner while preparing weights for another layout ('g1_scale_c' missing).
    if capability and capability[0] in (11, 12) and has_nvfp4_moe(target, target_quant):
        why = f"NVFP4 MoE on SM{capability[0]}{capability[1]}: auto selects TRT-LLM, which needs SM100"
        if getattr(args, "moe_runner_backend", "auto") in (None, "auto"):
            result.args["moe_runner_backend"] = (CUTLASS, why)
        if algorithm and getattr(args, "speculative_moe_runner_backend", None) in (None, "auto"):
            result.args["speculative_moe_runner_backend"] = (CUTLASS, why)

    # Dense NVFP4 on SM12x: SGLang 0.5.23 `auto` picks FlashInfer CUTLASS for the FP4 GEMMs. On the
    # RTX PRO 6000 FlashInfer cute-dsl ran the 27B MLP GEMMs 23-37% faster at 8-64 rows (1% slower at 128)
    # and served stock, tree and replay routes 6-19% faster at one client with identical greedy
    # outputs; on the RTX 5090 the tree gained 4-10% and stock DFlash2 9-14% at one and two requests
    # (results/rtx_pro_6000_fp4_backend). The parity path keeps the CUTLASS kernels it was matched on;
    # MoE targets were not measured.
    if (capability and capability[0] == 12 and is_nvfp4(target, target_quant)
            and not has_nvfp4_moe(target, target_quant) and not parity_requested(environ)
            and getattr(args, "fp4_gemm_runner_backend", None) in (None, "auto")):
        result.args["fp4_gemm_runner_backend"] = (
            CUTEDSL, "dense NVFP4 on SM12x: FlashInfer cute-dsl GEMMs measured faster than auto's CUTLASS")

    if algorithm and algorithm != TREE_ALGORITHM and is_qwen4_exp(target):
        # Stock SGLang 0.5.23 compresses QSA index keys from overwritten ring members whenever a
        # verify window crosses a 4-token group (MTP 1-3 included) and refuses windows above 4.
        result.default_env(environ, "AX_QSA_RING", QSA_RING,
                           "Qwen4-Exp QSA with speculative decoding: fixes the 4-slot pending ring")

    parity = parity_requested(environ)
    if parity:
        error = parity_algorithm_error(algorithm)
        if error:
            raise LaunchConfigError(error)
        if verified:
            from .qualification import lookup, target_key

            route = route_of(algorithm, environ)
            row = lookup(capability, target_key(target, target_quant), route, runtime)
            if not row.admits_verified:
                raise LaunchConfigError(f"ax-engine-sglang: AX_QUALITY_PROFILE=verified refused: {row.reason}. "
                                        f"Unset it (or use fast) to run without an exact-output claim")
            measured = VERIFIED_ENV[route]
            for name, value in measured.items():
                if environ.get(name) not in (None, "", value):
                    raise LaunchConfigError(f"ax-engine-sglang: AX_QUALITY_PROFILE=verified was measured with "
                                            f"{name}={value}, got {environ[name]}; unset it")
            if environ.get("AX_CHAIN_WIDTH_BY_BATCH"):
                raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified was measured with one chain "
                                        "width; unset AX_CHAIN_WIDTH_BY_BATCH")
            if environ.get("AX_CHAIN_SCHEDULE") or (route == "chain" and any(
                    environ.get(name) for name in ("AX_CHAIN_GRAPH_WIDTHS", "AX_CHAIN_DRAFT_WIDTHS"))):
                raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified was measured with chain rounds "
                                        "of width 8 on the server's own graph; unset AX_CHAIN_SCHEDULE, "
                                        "AX_CHAIN_GRAPH_WIDTHS and AX_CHAIN_DRAFT_WIDTHS")
            if environ.get("AX_TREE_SAMPLING") == "1":
                raise LaunchConfigError("ax-engine-sglang: AX_QUALITY_PROFILE=verified was measured with greedy "
                                        "requests; AX_TREE_SAMPLING=1 sends sampled requests to the tree")
            block = dflash_block_size(args, None)
            if route in VERIFIED_BLOCK and block != VERIFIED_BLOCK[route]:
                raise LaunchConfigError(f"ax-engine-sglang: AX_QUALITY_PROFILE=verified ({route}) was measured with "
                                        f"--speculative-num-draft-tokens {VERIFIED_BLOCK[route]}, got {block}")
            chunk = getattr(args, "chunked_prefill_size", None)
            if chunk is None:
                result.args["chunked_prefill_size"] = (
                    VERIFIED_PREFILL_CHUNK, "AX_QUALITY_PROFILE=verified: one prefill pass per prompt, as measured")
            elif 0 < chunk < VERIFIED_PREFILL_CHUNK:
                raise LaunchConfigError(f"ax-engine-sglang: AX_QUALITY_PROFILE=verified needs --chunked-prefill-size "
                                        f"{VERIFIED_PREFILL_CHUNK} or more, got {chunk}: a prompt prefilled in "
                                        f"several chunks changed its first token")
            if not getattr(args, "disable_prefill_cuda_graph", False):
                result.args["disable_prefill_cuda_graph"] = (
                    True, "AX_QUALITY_PROFILE=verified: the RTX 5090 lanes ran without prefill graphs")
            for name, value in measured.items():
                result.default_env(environ, name, value, "AX_QUALITY_PROFILE=verified: the measured lane")
            result.default_env(environ, "AX_NVFP4_VERIFY_PARITY", "1", "AX_QUALITY_PROFILE=verified")
            result.notes.append(f"verified profile ({route}): {row.status}. {row.reason}")
            result.notes.extend(f"verified profile requires: {condition}" for condition in row.conditions)
        wanted = {**PARITY_ARGS, **(PARITY_TREE_ARGS if algorithm == TREE_ALGORITHM else {})}
        for name, (value, flag) in wanted.items():
            given = getattr(args, name, None)
            if given in (None, "auto"):
                result.args[name] = (value, "AX_NVFP4_VERIFY_PARITY=1: the measured parity backend")
            elif given != value:
                raise LaunchConfigError(
                    f"ax-engine-sglang: AX_NVFP4_VERIFY_PARITY=1 needs {flag} {value}, got {given}; "
                    f"the parity patches cover that backend only")
        for name in PARITY_DISABLED:
            if not getattr(args, name, False):
                result.args[name] = (True, "AX_NVFP4_VERIFY_PARITY=1: outputs not matched with it on")
        for name, value in PARITY_ENV.items():
            result.default_env(environ, name, value, "AX_NVFP4_VERIFY_PARITY=1")

    if algorithm != TREE_ALGORITHM:
        return result

    if is_qwen4_exp(target):
        raise LaunchConfigError(
            "ax-engine-sglang: the tree (FC1_DFLASH_TREE) does not support Qwen4-Exp "
            "(Qwen3.8-Flash-Next); use --speculative-algorithm EAGLE (MTP) with AX_QSA_RING=16")

    shape = gdn_shape(target)
    if shape:
        for name, value in zip(("AX_GDN_LAYERS", "AX_GDN_HEADS"), shape):
            given = _int_env(environ, name)
            if given is not None and given != value:
                raise LaunchConfigError(
                    f"ax-engine-sglang: {name}={given} but the target has {value} "
                    f"(Gated-DeltaNet layers / value heads {shape[0]} / {shape[1]}); unset it")
            result.default_env(environ, name, value, "Gated-DeltaNet shape read from the target config")
    elif not all(_int_env(environ, name) is not None for name in ("AX_GDN_LAYERS", "AX_GDN_HEADS")):
        # The fused verifier sizes its GDN buffers from these; the 24 / 32 fallback (Qwen3.5-9B)
        # on a larger target writes out of bounds instead of failing.
        raise LaunchConfigError(
            "ax-engine-sglang: could not read the target's Gated-DeltaNet shape from its config.json; "
            "set AX_GDN_LAYERS and AX_GDN_HEADS (e.g. 48 / 48 for Qwen3.8-27B, 24 / 32 for Qwen3.5-9B)")

    kind = drafter_kind(drafter)
    block = dflash_block_size(args, None)   # either width flag, or the pairing record via the copy above
    drafter_block = dflash_block_size(None, drafter)
    if pairing_block is not None:
        block_reason = PAIRING_REASON
    elif block is None:
        block, block_reason = drafter_block, "drafter config block_size"
    else:
        block_reason = ("--speculative-num-draft-tokens" if getattr(args, "speculative_num_draft_tokens", None)
                        is not None else "--speculative-dflash-block-size")
    if block_reason.startswith("--") and drafter_block is not None and drafter_block != block:
        result.notes.append(f"the drafter config lists block_size {drafter_block}; drafting "
                            f"{block} tokens per round as {block_reason} asks "
                            f"(FC1_DRAFT_BLOCK follows the flag)")
    if block is not None:
        given = _int_env(environ, "FC1_DRAFT_BLOCK")
        if given is not None and given != int(block):
            raise LaunchConfigError(
                f"ax-engine-sglang: FC1_DRAFT_BLOCK={given} but the draft block is {block} "
                f"({block_reason}); they must match")
        result.default_env(environ, "FC1_DRAFT_BLOCK", int(block), block_reason)
    elif _int_env(environ, "FC1_DRAFT_BLOCK") is None:
        # Without it the worker drafts 24 tokens (the DForkTree default), whatever the drafter was trained for.
        raise LaunchConfigError(
            "ax-engine-sglang: no draft block length: pass --speculative-num-draft-tokens "
            "(16 for the measured Qwen3.5-9B and Qwen3.8-27B lanes) or set FC1_DRAFT_BLOCK")

    lattice = environ.get("AX_LATTICE")
    if lattice == "1" and kind == "dflash":
        raise LaunchConfigError("ax-engine-sglang: AX_LATTICE=1 needs a DFlash2 drafter; "
                                "this drafter is DFlash (v1)")
    if lattice in (None, "") and kind == "dflash2":
        result.default_env(environ, "AX_LATTICE", "1", "DFlash2 drafter: build trees from its lattice")
        lattice = "1"
    if lattice in (None, "") and kind is None:
        raise LaunchConfigError(
            "ax-engine-sglang: could not tell the drafter kind from its config.json; set AX_LATTICE=1 "
            "for a DFlash2 drafter, or AX_LATTICE=0 with FC1_NGRAM_PATH for a DFlash (v1) drafter")
    if lattice != "1":
        path = environ.get("FC1_NGRAM_PATH") or "data/ngram_counts.npz"
        if not Path(path).is_file():
            raise LaunchConfigError(
                f"ax-engine-sglang: trees from a DFlash (v1) drafter are scored with an n-gram "
                f"table, but {path} does not exist. Download ngram_counts.npz from the DForkTree "
                f"v0.1.0 release and set FC1_NGRAM_PATH, or use a DFlash2 drafter (AX_LATTICE=1)")

    for name, value in env_defaults(environ, tree=True).items():
        reason = ("AX_NVFP4_VERIFY_PARITY=1: measured parity tree" if parity and name in PARITY_TREE_ENV
                  else "measured tree configuration")
        if name not in PARITY_ENV and name not in result.env:
            result.default_env(environ, name, value, reason)
    if lattice == "1" and not parity and route_of(algorithm, environ) == "tree":   # AX_TREE=0 builds no tree
        result.default_env(environ, "AX_TREE_TEMP", LATTICE_TREE_TEMP,
                           "measured lattice tree shape (+3-4% accepted length at one request)")
        if (capability == (11, 0) and gdn_shape(target) == (48, 48) and gdn_head_dims(target) == (128, 128)
                and _resolved(environ, result, "FC1_FUSED") == "1"
                and _resolved(environ, result, "FC1_TREE_N") in ("16", "32")):
            result.default_env(environ, "AX_GDN_TREE_CONV", "1",
                               "SM110 tree convolution shares weights across four nodes")
            result.default_env(environ, "AX_GDN_TREE_FINISH", "1",
                               "SM110 fused GDN tree verify uses four warps in the final kernel")
            if _int_env(environ, "AX_SSM_POSITIONS"):
                result.default_env(environ, "AX_GDN_TREE_SNAPSHOT", "1",
                                   "SM110 writes all 128 value columns of the accepted state together")
    _plan_btree(result, args, environ, capability, replay and lattice == "1" and not parity)
    if (capability is not None and capability[0] == 12 and replay and lattice == "1" and not parity
            and route_of(algorithm, environ) == "tree"):
        _plan_btree_nodes(result, args, environ, BTREE_NODES_SM120, 4)
    if (capability is not None and capability[0] == 11 and _tree32_launch(args, environ)
            and _thor_tree_pair(target, target_quant, drafter) and tree_rounds_as_measured(args, environ, result)
            # Switching from 32 to 16 nodes changes greedy output even under deterministic inference.
            and not _deterministic_requested(args)
            and all(getattr(args, name, None) in (None, "flashinfer", "triton") for name in ATTENTION_FLAGS)):
        _plan_btree_nodes(result, args, environ, BTREE_NODES_SM110, 5)
        _plan_tree_context(result, args, environ)
    attention = tree_attention_sm110(args, environ, target, target_quant, drafter, capability)
    if attention and tree_rounds_as_measured(args, environ, result):
        if _deterministic_requested(args):   # other launches keep SGLang's FlashInfer attention
            result.args["attention_backend"] = attention
    elif (attention and capability == (11, 0) and lattice == "1" and dflash_block_size(args, drafter) == 16
          and getattr(args, "max_running_requests", None) in (4, 8)
          and all(getattr(args, name, 1) == 1 for name in ("tp_size", "pp_size", "dp_size"))
          and not any(name.startswith(("AX_CHAIN_", "AX_BTREE")) for name in environ)
          and "AX_GDN_CHAIN_REPLAY" not in environ and "AX_SSM_POSITIONS" not in environ):
        result.notes.append(
            "Thor Tendem benchmark: for batched trees, set AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 "
            "AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8 before launching with --disable-radix-cache. "
            "This changes the verification path and can change greedy responses.")

    if (capability == (11, 0) and _deterministic_requested(args) and lattice == "1"
            and gdn_shape(target or {}) == (48, 48) and route_of(algorithm, environ) == "tree"):
        if _single_thor(args, capability) and _thor_tree_pair(target, target_quant, drafter):
            _plan_thor_invariant_mm(result, environ)
        if btree_nodes_setting(environ):
            result.notes.append("AX_BTREE_NODES_BY_BATCH can change greedy outputs across batch sizes "
                                "even under deterministic inference. Set it to 0 to keep a fixed tree.")
        if getattr(args, "chunked_prefill_size", None) != -1:
            result.notes.append("On Thor, splitting a prompt across prefill chunks can change greedy outputs. "
                                "Test --chunked-prefill-size -1 for repeatability and check memory headroom.")

    if getattr(args, "max_running_requests", None) is None:
        reason = ("tree rounds serve one request; the tree's GDN state cache is sized per slot. "
                  "Set --max-running-requests (and AX_CHAIN_* graphs) for multi-user chain rounds")
        result.args["max_running_requests"] = (1, reason)
        if environ.get("AX_CHAIN_WIDTH_BY_BATCH"):
            result.notes.append("AX_CHAIN_WIDTH_BY_BATCH has no effect with one running request: "
                                "set --max-running-requests")
        if _decode_graph_bounds(args) == (None, None) and _decode_graph_backend(args) != "disabled":
            result.args["cuda_graph_max_bs_decode"] = (1, "one running request")
    return result


def read_json(path: str | None, filename: str, revision: str | None = None) -> dict | None:
    """config.json of a local directory or a Hugging Face repository (cache or download)."""
    if not path:
        return None
    try:
        local = Path(path) / filename
        if Path(path).is_dir():
            value = json.loads(local.read_text()) if local.is_file() else None
        else:
            from huggingface_hub import hf_hub_download
            value = json.loads(Path(hf_hub_download(path, filename, revision=revision)).read_text())
        return value if isinstance(value, dict) else None
    except Exception:   # a missing file or no network: fall back to explicit settings
        return None


def device_capability(server_args) -> tuple[int, int] | None:
    """Probe the first SGLang worker's CUDA ordinal in the visible device list."""
    if getattr(server_args, "device", None) not in (None, "cuda"):
        return None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_id = getattr(server_args, "base_gpu_id", None)
            if gpu_id is None:
                gpu_id = 0
            return tuple(torch.cuda.get_device_capability(gpu_id))
    except Exception:
        pass
    return None


def device_memory(server_args) -> int | None:
    """Total bytes on the first SGLang worker's GPU."""
    if getattr(server_args, "device", None) not in (None, "cuda"):
        return None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_id = getattr(server_args, "base_gpu_id", None)
            return torch.cuda.get_device_properties(0 if gpu_id is None else gpu_id).total_memory
    except Exception:
        pass
    return None


def cuda_device_name(server_args) -> str | None:
    if getattr(server_args, "device", None) not in (None, "cuda"):
        return None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_id = getattr(server_args, "base_gpu_id", None)
            return torch.cuda.get_device_name(0 if gpu_id is None else gpu_id)
    except Exception:
        pass
    return None


def describe(result: Plan, environ: Mapping[str, str]) -> str:
    lines = ["ax-engine-sglang: launch settings (auto = derived here; env = set by you)"]
    for name, (value, reason) in sorted(result.env.items()):
        lines.append(f"  {name}={value}  [auto: {reason}]")
    for name, (value, reason) in sorted(result.args.items()):
        flag = {**PARITY_ARGS, **PARITY_TREE_ARGS}.get(name, (None, "--" + name.replace("_", "-")))[1]
        lines.append(f"  {flag} {value}  [auto: {reason}]")
    for name in sorted(k for k in environ if k.startswith(("AX_", "FC1_")) and k not in result.env):
        lines.append(f"  {name}={environ[name]}  [env]")
    lines.extend(f"  note: {note}" for note in result.notes)
    return "\n".join(lines)


def resolve(server_args, *, environ=None, load: Callable = read_json, capability=None, device_name=None,
            declare: Callable | None = None, on_env_change: Callable | None = None) -> Plan:
    """Apply `plan()` to a ServerArgs record once (both resolution hooks call this)."""
    environ = os.environ if environ is None else environ
    if getattr(server_args, "_ax_defaults_resolved", False):
        return Plan()
    if (environ.get("AX_AUTO_DEFAULTS", "1") == "0" and environ.get("AX_GDN_CHAIN_REPLAY") != "1"
            and environ.get("AX_DFLASH_DRAFT_VOCAB") != "1"
            and environ.get("AX_DFLASH_MIXED_GREEDY") != "1"
            and environ.get("AX_THOR_BF16_TILES") != "1"
            and environ.get("AX_NVFP4_HUMMING") != "1"
            and environ.get("AX_QWEN4_MTP3") != "1"
            and environ.get("AX_QWEN4_STABLE_HC") != "1"
            and not verified_requested(environ)):   # plan() refuses verified without the defaults
        server_args._ax_defaults_resolved = True   # private marker, like SGLang's own _resolved_overrides
        return Plan()
    revision = getattr(server_args, "revision", None)
    target = getattr(server_args, "_ax_qwen4_dflash_target", None)
    if target is None:
        target = load(getattr(server_args, "model_path", None), "config.json", revision)
    quant = load(getattr(server_args, "model_path", None), "hf_quant_config.json", revision)
    drafter = load(getattr(server_args, "speculative_draft_model_path", None), "config.json",
                   getattr(server_args, "speculative_draft_model_revision", None))
    pairing = load(getattr(server_args, "speculative_draft_model_path", None), "tendem.json",
                   getattr(server_args, "speculative_draft_model_revision", None))
    early = getattr(server_args, "_ax_attention_choice", False)   # False: resolve_attention() did not run
    launched = server_args
    if early and getattr(server_args, "attention_backend", None) == early[0]:
        # The early declaration is on the record already. plan() takes the attention default only for a
        # launch that names no attention backend, and the early hook declared only for such a launch:
        # plan it as it was launched.
        launched = copy.copy(server_args)
        launched.attention_backend = None
    result = plan(launched, environ, target, drafter, quant,
                  device_capability(server_args) if capability is None else capability,
                  cuda_device_name(server_args) if device_name is None else device_name, pairing=pairing)
    if early is not False:
        # SGLang's attention step has run with the early decision; a config file read differently now
        # (a hub error on one of the two reads) must not move the backend after it.
        if early is None and result.args.get("attention_backend") == TREE_ATTENTION_SM110:
            del result.args["attention_backend"]
        elif early is not None:
            result.args.setdefault("attention_backend", early)
    for name, (value, _) in result.env.items():
        environ[name] = value
    if result.args and declare is not None:
        declare(server_args, SOURCE, **{name: value for name, (value, _) in result.args.items()})
    if result.env and on_env_change is not None:
        on_env_change()
    if (result.env or result.args or result.notes or algorithm_uses_plugin(server_args)
            or environ.get("AX_QUALITY_PROFILE")):
        print(describe(result, environ), file=sys.stderr, flush=True)
    # Set the marker only after a successful plan: a caller that catches an error and reuses the
    # record must still see the defaults planned (and the error raised) at the next hook.
    if environ.get("AX_THOR_BF16_TILES") == "1":
        server_args._ax_bf16_tiles = "AX_THOR_BF16_TILES"
    server_args._ax_defaults_resolved = True
    return result


def resolve_attention(server_args, *, environ=None, load: Callable | None = None, capability=None,
                      declare: Callable | None = None) -> tuple[str, str] | None:
    """Declare the attention backend default before SGLang's attention step reads it.

    Tree launches run `resolve()` at the MoE and speculative steps. SGLang has already chosen
    an attention backend by then, so declare the SM110 default for deterministic trees separately.
    They need this choice at graph configuration. Other trees keep SGLang's own choice."""
    environ = os.environ if environ is None else environ
    load = read_json if load is None else load
    if getattr(server_args, "_ax_attention_choice", False) is not False:
        return None
    server_args._ax_attention_choice = None   # private marker, read by resolve()
    if not _deterministic_requested(server_args) or not tree_attention_candidate(server_args, environ):
        return None   # before the CUDA probe and the config reads
    capability = device_capability(server_args) if capability is None else capability
    if capability is None or capability[0] != 11:
        return None
    try:
        revision = getattr(server_args, "revision", None)
        target = load(getattr(server_args, "model_path", None), "config.json", revision)
        quant = load(getattr(server_args, "model_path", None), "hf_quant_config.json", revision)
        drafter = load(getattr(server_args, "speculative_draft_model_path", None), "config.json",
                       getattr(server_args, "speculative_draft_model_revision", None))
        pairing = load(getattr(server_args, "speculative_draft_model_path", None), "tendem.json",
                       getattr(server_args, "speculative_draft_model_revision", None))
        choice = plan(server_args, environ, target, drafter, quant, capability,
                      pairing=pairing).args.get("attention_backend")
    except Exception:   # noqa: BLE001  (resolve() reads and plans again and raises its error at its own step)
        choice = None
    if choice != TREE_ATTENTION_SM110:
        choice = None
    if choice and declare is not None:
        declare(server_args, SOURCE, attention_backend=choice[0])
    server_args._ax_attention_choice = choice
    return choice


def _verify_qwen4_prefill(server_args) -> None:
    """Check once that the buckets graph_hook declared survived SGLang's graph-config fold.

    0db4f6a printed the intended buckets while SGLang captured the old 4-to-4,096 set; only a
    hand-read of the capture log caught it. Best effort at the first late hook: a config shape this
    reader does not know is skipped, a real mismatch is a loud stderr warning, never a launch error."""
    expected = getattr(server_args, "_ax_qwen4_prefill_check", None)
    if expected is None:
        return
    server_args._ax_qwen4_prefill_check = None
    try:
        from sglang.srt.arg_groups.overrides import resolving_view
        config = resolving_view(server_args).cuda_graph_config
        prefill = config.get("prefill") if isinstance(config, Mapping) else getattr(config, "prefill", None)
        if prefill is None:
            return
        backend = prefill.get("backend") if isinstance(prefill, Mapping) else getattr(prefill, "backend", None)
        if backend == "disabled":
            return
        sizes = prefill.get("bs") if isinstance(prefill, Mapping) else getattr(prefill, "bs", None)
        if sizes is None or sorted(sizes) != sorted(expected):
            print(f"ax-engine-sglang: WARNING: Qwen4 prefill graph buckets resolved to {sizes}, "
                  f"not the declared {list(expected)}; check the capture log before trusting the launch "
                  "defaults", file=sys.stderr, flush=True)
    except Exception:   # noqa: BLE001  (a verification probe must never break the launch)
        return


def algorithm_uses_plugin(server_args) -> bool:
    return (getattr(server_args, "speculative_algorithm", None) or "").upper() == TREE_ALGORITHM


def resolution_hooks_available() -> bool:
    """Whether the installed SGLang exposes server-argument resolution hooks."""
    try:
        importlib.import_module("sglang.srt.arg_groups.resolution_hooks")
    except (ImportError, AttributeError):
        return False
    return True


def install():
    """Run `resolve()` inside SGLang's resolution pipeline."""
    import sglang

    day0 = sglang.__version__ == QWEN4_DAY0_SGLANG
    try:
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    except (ImportError, AttributeError):   # No resolution hooks; explicit settings only
        if not day0:
            raise
        return False
    from .config import get_config, unresolved_table_error
    resolution_registry = importlib.import_module("sglang.srt.arg_groups.resolution_hooks")

    patch_item(vars(resolution_registry), "_HOOKS",
               {name: list(hooks) for name, hooks in resolution_registry._HOOKS.items()})

    def declare(server_args, source, **fields):
        # SGLang builds cuda_graph_config from the graph flags before these hooks run, so a flag
        # set here changes nothing by itself: write the built record too (as SGLang's own late
        # steps do). Found on the first GPU start of the verified profile: prefill graphs were captured.
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

        config = resolving_view(server_args).cuda_graph_config
        if fields.get("disable_prefill_cuda_graph"):
            config = with_phase(config, Phase.PREFILL, backend=Backend.DISABLED)
        if fields.get("cuda_graph_max_bs_decode") is not None:
            config = with_phase(config, Phase.DECODE, max_bs=fields["cuda_graph_max_bs_decode"])
        if config is not resolving_view(server_args).cuda_graph_config:
            fields["cuda_graph_config"] = config
        declare_resolution(server_args, source, **fields)

    def hook(server_args, previous):
        resolve(server_args, declare=declare, on_env_change=get_config.cache_clear)
        _verify_qwen4_prefill(server_args)
        # The plugin may have loaded with a provisional configuration (config.startup_config);
        # read the resolved environment from here on, even when resolution wrote nothing.
        get_config.cache_clear()
        error = unresolved_table_error(get_config())
        if error:
            raise ValueError(error)
        previous(server_args)

    def attention_hook(server_args, previous):
        resolve_attention(server_args, declare=declare_resolution)
        previous(server_args)

    def graph_hook(server_args, previous):
        algorithm = (getattr(server_args, "speculative_algorithm", None) or "").upper()
        if algorithm == TREE_ALGORITHM and _deterministic_requested(server_args):
            # SGLang 1.0 picks FA3 on SM110 before the attention hook.
            # Reuse the existing model, hardware and explicit-backend checks.
            resolve_attention(server_args, declare=declare_resolution)
        elif algorithm == "DFLASH" and os.environ.get("AX_AUTO_DEFAULTS", "1") != "0":
            target = read_json(server_args.model_path, "config.json", getattr(server_args, "revision", None))
            if is_qwen4(target or {}):
                try:
                    from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig  # noqa: F401
                except ImportError:
                    raise LaunchConfigError("Qwen4 DFlash2 requires a Qwen4-capable SGLang build; "
                                            "use the Qwen4 day-0 runtime from the model card") from None
                server_args._ax_qwen4_dflash_target = target
                if not parity_requested(os.environ) and os.environ.get("AX_GDN_CHAIN_REPLAY") != "1":
                    # The measured buckets must reach SGLang before it folds the graph flags into
                    # cuda_graph_config, before the MoE and speculative steps.
                    planned = resolve(server_args, load=read_json, declare=declare_resolution,
                                      on_env_change=get_config.cache_clear)
                    buckets = planned.args.get("cuda_graph_bs_prefill")
                    if buckets is not None:
                        server_args._ax_qwen4_prefill_check = tuple(buckets[0])
                else:
                    result = Plan()
                    _plan_qwen4_dflash(result, server_args)
                    if result.args:
                        declare_resolution(server_args, SOURCE, **{k: v for k, (v, _) in result.args.items()})
        previous(server_args)

    register_resolution_hook("handle_cuda_graph_config")(graph_hook)
    # Both Thor builds run graph config, deterministic inference, attention, then MoE.
    register_resolution_hook("handle_attention_backend_compatibility")(attention_hook)
    # ReplaySSM and the prefill backend must reach linear attention validation and memory sizing.
    register_resolution_hook("handle_moe_kernel_config" if day0 else "handle_linear_attn_backend")(hook)
    register_resolution_hook("handle_speculative_decoding")(hook)
    return True
