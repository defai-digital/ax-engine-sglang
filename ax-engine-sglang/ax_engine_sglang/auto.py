"""`--ax-auto`: fill in the measured drafter and speculative flags for a known target.

    ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto           # DFlash2, or Tendem on a 32 GB card
    ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 --ax-auto tendem    # the Tendem DFlash2 drafter

It writes what a user would otherwise type: the speculative flags, eight request slots, and the width-8
chain settings a multi-request tree server needs. A 32 GB card gets fewer slots and the memory flags that
fit it. `defaults.plan` still derives the rest from the model and the GPU. The option is removed before
SGLang parses the command line.
"""
from __future__ import annotations

import shlex
from typing import Callable, Mapping, NamedTuple

from .defaults import (TREE_ALGORITHM, architecture_names, device_capability, device_memory, gdn_shape,
                       is_nvfp4, read_json, target_config_error)

OPTION = "--ax-auto"
DRAFTERS = ("dflash2", "tendem")
DFLASH2 = "incoai/Qwen3.8-27B-DFlash2"
TENDEM = "AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2"
TENDEM_NVFP4 = TENDEM + "-NVFP4"
DRAFT_BLOCK = 16
SLOTS = 8
# A Jetson Thor shares its memory with the CPU. SGLang's default fraction (0.83) left about 11 GB there: one
# of three starts stalled for over ten minutes re-reading evicted file pages. These are the README settings.
THOR_MEMORY_NVFP4, THOR_MEMORY_BF16 = "0.70", "0.80"
# FlashInfer compiles its kernels on the first start with one job per core, and one compiler process took
# 3.4 GB there. Sixteen of them need more than the 35 GB a loaded server leaves (a first start hung a host).
THOR_COMPILE_JOBS = "4"
# On an RTX 5090 (32 GB) eight slots ran out of memory with either drafter. These settings served requests
# there (results/wheel_smoke_1.0.1, results/sglang_1_0_1_port): slots, memory fraction, KV tokens. The KV
# tokens are shared by all running requests.
SMALL_CARD_BYTES = 36 << 30
SMALL_CARD = {"tendem": (4, "0.94", 16384), "dflash2": (2, "0.90", 8192)}
SMALL_CARD_CHUNK = 512
# The launch benchmarks/sglang/run_tendem_thor.sh and the tree32 lane of bench_27b_nvfp4.py use. The plugin
# reads them before SGLang resolves its arguments, so the launch defaults cannot supply them.
CHAIN_ENV = {"AX_TREE": "1", "AX_LATTICE": "1", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
             "AX_CHAIN_DRAFT_WIDTHS": "8", "AX_SSM_POSITIONS": "8"}
# Settings that choose another chain or tree configuration: with one of them set, CHAIN_ENV is left out.
CUSTOM_ENV = (*CHAIN_ENV, "AX_CHAIN_SCHEDULE", "AX_CHAIN_WIDTH_BY_BATCH", "AX_DRAFT_MODEL")


class Launch(NamedTuple):
    argv: list[str]
    added: list[str] = []
    env: dict[str, str] = {}
    notes: list[str] = []


class AutoLaunchError(ValueError):
    """The launch cannot be completed automatically. The message says what to pass instead."""


def take_option(argv) -> tuple[str | None, list[str], bool]:
    """(drafter family or None, argv without the option, whether the user named the family)."""
    family, rest, tokens, named = None, [], list(argv), False
    following_model = None
    while tokens:
        token = tokens.pop(0)
        name, equals, value = token.partition("=")
        if name != OPTION:
            rest.append(token)
            continue
        if family is not None:
            raise AutoLaunchError(f"{OPTION} was given twice")
        previous_model = rest[0] if rest and not rest[0].startswith("-") else None
        for index, argument in enumerate(rest):
            option, attached, model = argument.partition("=")
            if option in ("--model-path", "--model"):
                previous_model = model if attached else rest[index + 1] if index + 1 < len(rest) else None
        named = bool(equals)
        if not equals:
            value = DRAFTERS[0]
            bare = [not following.startswith("-") for following in tokens[:2]]
            # A bare word after the option is the target unless a target was already given. In that
            # case it is a mistyped family, except for a redundant copy of the same target.
            if tokens and tokens[0] == previous_model and tokens[0] not in DRAFTERS and bare != [True, True]:
                tokens.pop(0)
            elif tokens and (tokens[0] in DRAFTERS or bare == [True, True] or bare[0] and previous_model):
                value, named = tokens.pop(0), True
            elif tokens and bare[0]:
                following_model = tokens.pop(0)
        if value not in DRAFTERS:
            raise AutoLaunchError(f"{OPTION} takes {' or '.join(DRAFTERS)}, not {value!r}")
        family = value
        if tokens and following_model is None and not tokens[0].startswith("-"):
            if previous_model is None:
                following_model = tokens.pop(0)
            elif tokens[0] == previous_model:
                tokens.pop(0)
    if following_model is not None:
        rest.insert(0, following_model)
    return family, rest, named


def drafter_for(family: str, target, quant) -> str:
    """The drafter repository measured with this target."""
    if ("Qwen3_5ForConditionalGeneration" not in architecture_names(target)
            or gdn_shape(target) != (48, 48)):
        raise AutoLaunchError(
            f"{OPTION} supports Qwen3.8-27B targets. For another model pass the speculative flags "
            "from the README, or drop the option to serve without a drafter")
    if family == "dflash2":
        return DFLASH2
    return TENDEM_NVFP4 if is_nvfp4(target, quant) else TENDEM


def custom_chain(environ: Mapping[str, str]) -> bool:
    """Whether the user already configures the chain or tree rounds."""
    return (any(environ.get(name) for name in CUSTOM_ENV)
            or environ.get("AX_POLICY_MODE") not in (None, "", "static"))


def expand(argv, environ: Mapping[str, str], load: Callable = read_json,
           capability: Callable = device_capability, memory: Callable = device_memory) -> Launch:
    """The completed launch. Without the option argv comes back unchanged and nothing is added.

    Flags already on the command line and variables already in the environment are kept."""
    family, argv, named = take_option(argv)
    if family is None or "-h" in argv or "--help" in argv:
        return Launch(argv)
    from .doctor import parse

    options = parse(argv)
    if not options.model_path:
        raise AutoLaunchError(f"{OPTION} needs a model: ax-engine-sglang serve MODEL {OPTION}")
    if any(token.partition("=")[0] == "--config" for token in options.unchecked):
        raise AutoLaunchError(f"{OPTION} does not read --config files: pass the flags on the command line")
    if options.speculative_algorithm is not None:
        raise AutoLaunchError(f"{OPTION} chooses the speculative algorithm: drop {OPTION} or --speculative-algorithm")
    if environ.get("AX_AUTO_DEFAULTS") == "0":
        raise AutoLaunchError(f"{OPTION} needs the launch defaults: unset AX_AUTO_DEFAULTS=0")
    target = load(options.model_path, "config.json", options.revision)
    if not target:
        raise AutoLaunchError(f"{OPTION} could not read config.json of {options.model_path}: "
                              "check the path, the revision or the network")
    quant = load(options.model_path, "hf_quant_config.json", options.revision)
    config_error = target_config_error(target, quant)
    if config_error:
        raise AutoLaunchError(f"{OPTION} found invalid target config.json of {options.model_path}: {config_error}")
    # `--sm` checks another GPU, and with more than one GPU per server each card holds a part of the weights.
    total = memory(options) if options.sm is None and options.tp_size == options.pp_size == 1 else None
    small = total is not None and total < SMALL_CARD_BYTES
    if small and not named and options.speculative_draft_model_path is None:
        family = "tendem"      # its drafter is 1.8 GB smaller, which leaves room for four slots instead of two
    drafter = drafter_for(family, target, quant)
    if small and not is_nvfp4(target, quant):
        raise AutoLaunchError(f"{options.model_path} does not fit this {total / 2**30:.0f} GiB GPU: "
                              "use RadixArk/Qwen3.8-27B-NVFP4")
    added = ["--speculative-algorithm", TREE_ALGORITHM]
    if options.speculative_draft_model_path is None:
        added += ["--speculative-draft-model-path", drafter]
    if options.speculative_num_draft_tokens is None and options.speculative_dflash_block_size is None:
        added += ["--speculative-num-draft-tokens", str(DRAFT_BLOCK)]
    slots = options.max_running_requests
    if slots is not None and slots < 1:
        raise AutoLaunchError(f"--max-running-requests must be at least 1, not {slots}")
    if slots is None:
        slots = SMALL_CARD[family][0] if small else SLOTS
        added += ["--max-running-requests", str(slots)]
    if all(value is None for value in (options.cuda_graph_max_bs_decode, options.cuda_graph_bs_decode,
                                       options.cuda_graph_config)):
        added += ["--cuda-graph-max-bs-decode", str(slots)]
    env = {} if slots < 2 or custom_chain(environ) else dict(CHAIN_ENV)
    fraction_set = any(token.startswith("--mem-f") for token in options.unchecked)
    notes = []
    if small:
        _, fraction, tokens = SMALL_CARD[family]
        if not fraction_set:
            added += ["--mem-fraction-static", fraction]
        if not any(token.startswith("--max-t") for token in options.unchecked):
            added += ["--max-total-tokens", str(tokens)]
            notes.append(f"{total / 2**30:.0f} GiB GPU: running requests share {tokens:,} tokens of context, so "
                         "keep prompts and replies short. Lower --max-running-requests to give each one more")
        if options.chunked_prefill_size is None:
            added += ["--chunked-prefill-size", str(SMALL_CARD_CHUNK)]
        if not options.disable_radix_cache:
            added.append("--disable-radix-cache")
    if (options.sm or capability(options)) == (11, 0):
        if not fraction_set:
            added += ["--mem-fraction-static", THOR_MEMORY_NVFP4 if is_nvfp4(target, quant) else THOR_MEMORY_BF16]
        if not environ.get("MAX_JOBS"):
            env["MAX_JOBS"] = THOR_COMPILE_JOBS
    return Launch([*argv, *added], added, env, notes)


def describe(launch: Launch) -> str:
    settings = [f"{name}={value}" for name, value in launch.env.items()]
    lines = [f"{OPTION} added {shlex.join([*settings, *launch.added])}", *launch.notes]
    return "\n".join(f"ax-engine-sglang: {line}" for line in lines)
