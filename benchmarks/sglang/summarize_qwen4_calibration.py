#!/usr/bin/env python3
"""Recompute Qwen4 default-to-default variation from matching calibration receipts."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench_qwen4_dflash2 import compare_tokens
from tune_qwen4_optuna import BASELINE, PROFILES, SEED, TrialError, by_clients, compare_pair, load_prompts
from tune_qwen4_optuna import prefill_replays, profile_matches_gpu, prompt_hash, quality_checked, resolve_server

ROLES = ("reference", "candidate")


def read(path):
    return json.loads(path.read_text())


def manifest_key(manifest):
    return {key: manifest[key] for key in (
        "config_sha256", "gpu", "python", "repo_revision", "sampling_seed",
        "screen_prompt_sha256", "worktree_dirty",
    )}


def acceptance(path):
    raw = read(path)
    if not isinstance(raw, list) or len(raw) != 1:
        raise ValueError(f"{path}: expected one worker's speculative average")
    value = raw[0]
    if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{path}: invalid speculative average")
    return value


def summarize(paths):
    """Validate provenance and compare the observed launches, without fitting a noise model."""
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("expected distinct calibration directories")
    settings = reference_manifest = profile = None
    pairs = []
    for path in paths:
        manifest = read(path / "manifest.json")
        source = manifest_key(manifest)
        current_profile = manifest["arguments"]["profile"]
        primary, context = PROFILES[current_profile]
        if reference_manifest is None:
            reference_manifest, profile = source, current_profile
        elif source != reference_manifest or profile != current_profile:
            raise ValueError(f"{path}: calibration provenance differs")
        if not manifest["arguments"].get("calibrate") or source["worktree_dirty"]:
            raise ValueError(f"{path}: expected a clean-revision A/A calibration")
        if source["sampling_seed"] != SEED:
            raise ValueError(f"{path}: manifest sampling seed differs from the benchmark seed")
        if not profile_matches_gpu(profile, source["gpu"]["name"]):
            raise ValueError(f"{path}: GPU name does not match benchmark profile")
        gpu_uuid = source["gpu"]["uuid"]
        if not isinstance(gpu_uuid, str) or not gpu_uuid.startswith("GPU-"):
            raise ValueError(f"{path}: invalid manifest GPU UUID")
        expected = [1, primary, primary, 1]
        inputs = load_prompts(path / "screen-prompts.json", context)
        sha = prompt_hash(inputs)
        if sha != source["screen_prompt_sha256"]:
            raise ValueError(f"{path}: recorded prompt digest differs")
        launch_info, receipts = {}, {}
        for role in ROLES:
            lane = path / "calibration" / role
            launch = read(lane / "launch.json")
            if launch["concurrency"] != expected or launch["argv"][-1] != "ax-defaults":
                raise ValueError(f"{lane}: unexpected workload order or serving route")
            resolved = read(lane / "resolved.json")
            env = launch["environment"]
            if env.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
                raise ValueError(f"{lane}: launch GPU UUID does not match calibration manifest")
            if env["AX_QSA_SHORT_CONTEXT"] != "0" or env["QWEN4_BENCH_PROFILE"] != profile:
                raise ValueError(f"{lane}: expected native QSA and the manifest's benchmark profile")
            try:
                resolve_server(resolved, BASELINE, primary, context, Path(env["TARGET"]), Path(env["DRAFT"]))
            except TrialError as error:
                raise ValueError(f"{lane}: {error}") from error
            if settings is None:
                settings = resolved
            elif settings != resolved:
                raise ValueError(f"{lane}: resolved server settings differ")
            receipts[role] = quality_checked(read(lane / "passes.json"), expected, sha)
            launch_info[role] = dict(accept_length=acceptance(lane / "accept-length.json"),
                                     prefill_batches=prefill_replays(lane / "server.log"))
        result = compare_pair(*(receipts[role] for role in ROLES), primary, 1.0, 0.0)
        # A/A is a variation diagnostic, not an eligibility decision.
        for c, values in result["by_clients"].items():
            values.pop("ttft_ok")
            for role in ROLES:
                passes = by_clients(receipts[role])[int(c)]
                tokens = compare_tokens(*passes)
                prefixes = [d["output_position"] for d in tokens["differences"]]
                prefixes += [passes[0]["max_tokens"]] * tokens["identical"]
                ranked = sorted((row for measured in passes for row in measured["requests"]),
                                key=lambda row: row["ttft_s"])
                tail = ranked[math.ceil(0.95 * len(ranked)) - 1]
                values[role].update(median_repeat_prefix_tokens=median(prefixes),
                                    p95_request_input_tokens=len(inputs[tail["index"]]))
        pairs.append(dict(directory=path.name, launches=launch_info, by_clients=result["by_clients"]))

    aggregates = {}
    for c in ("1", str(primary)):
        rows = [pair["by_clients"][c] for pair in pairs]
        rates = [row[role]["output_tok_s"] for row in rows for role in ROLES]
        ttfts = [row[role]["p95_ttft_ms"] for row in rows for role in ROLES]
        repeated = [row[role] for row in rows for role in ROLES]
        aggregates[c] = dict(
            launch_rate_range=[min(rates), max(rates)],
            launch_p95_ttft_ms_range=[min(ttfts), max(ttfts)],
            paired_throughput_pct=[100 * (row["throughput_ratio"] - 1) for row in rows],
            within_launch_exact=sum(row["same_output"] for row in repeated),
            within_launch_comparisons=sum(row["repeat_total"] for row in repeated),
            paired_exact=sum(row["same_output"] for row in rows),
            paired_comparisons=sum(row["compared"] for row in rows),
            timed_requests=sum(row["requests"] for row in repeated),
        )
    return dict(profile=profile, runs=2 * len(pairs), provenance=reference_manifest,
                resolved=settings, pairs=pairs, observed_by_clients=aggregates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", nargs="+", type=Path, help="directories created by --calibrate, in order")
    args = parser.parse_args()
    try:
        result = summarize(args.calibration)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
