"""Opt-in SGLang plugin for same-forward Qwen4 commit checks. Never time this launch."""

import argparse
from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ax-engine-sglang"))
from ax_engine_sglang.contracts import plan_greedy_commit

_registered = False


def live_gdn_slots(pool, req_pool_indices):
    return pool.translate_mamba_indices(pool.get_mamba_indices(req_pool_indices)).long()


def summarize(records, *, draft_layers=5, width=4, require_graph=False, require_batch_size=None,
              expected_requests=None):
    """Fail if a path was not observed, or if any recorded comparison failed."""
    lengths, batch_sizes, rejected_by_batch, previous = Counter(), Counter(), Counter(), {}
    observed_requests = {}
    totals = Counter()
    for number, record in enumerate(records):
        if record["round"] != number or not record["rows"]:
            raise ValueError(f"round {number}: missing or out-of-order round")
        if type(record["replayed_graph"]) is not bool:
            raise ValueError(f"round {number}: replayed_graph must be boolean")
        rows, gdns, layers = record["rows"], record["gdn"], record["draft_kv"]
        if (len(gdns) != 1 or len(layers) != draft_layers
                or sorted(layer["layer"] for layer in layers) != list(range(draft_layers))):
            raise ValueError(f"round {number}: missing or duplicate GDN/KV observations")
        if any(len(row["draft"]) != width - 1 or len(row["predicted"]) != width for row in rows):
            raise ValueError(f"round {number}: draft and prediction rows must match the verification width")
        commits = [plan_greedy_commit(row["draft"], row["predicted"], len(row["predicted"]), ())
                   for row in rows]
        committed = [commit.accepted_drafts + 1 for commit in commits]
        if any(not 1 <= n <= width for n in committed):
            raise ValueError(f"round {number}: commit length outside verification width")
        rejected = len(rows) * width - sum(committed)
        gdn = gdns[0]
        if (gdn["steps"] != [n - 1 for n in committed] or not gdn["conv"]
                or any(type(gdn[key]) is not bool for key in ("slot_mapping_checked", "source_mapping_checked"))
                or not gdn["slot_mapping_checked"] or not gdn["source_mapping_checked"]):
            raise ValueError(f"round {number}: GDN commit step or conv coverage mismatch")
        checks = [gdn["temporal"], *gdn["conv"]]
        for layer in layers:
            if (layer["committed"] != committed or layer["width"] != width
                    or layer["rejected_rows"] != rejected
                    or any(type(layer[key]) is not bool for key in ("rejected_unchanged", "location_mapping_checked"))
                    or not layer["rejected_unchanged"] or not layer["location_mapping_checked"]
                    or len(layer["written"]) != 2):
                raise ValueError(f"round {number}: draft KV prefix or rollback mismatch")
            checks.extend(layer["written"])
            totals["layer_rejected_rows"] += layer["rejected_rows"]
        if any(type(c["elements"]) is not int or c["elements"] < 1
               or any(type(c[key]) is not bool for key in ("finite", "equal"))
               or not c["finite"] or not c["equal"] for c in checks):
            raise ValueError(f"round {number}: GDN or draft KV tensor mismatch")
        seen = set()
        for row, post, commit in zip(rows, record["published_lengths"], commits, strict=True):
            rid = row["request"]
            if rid not in previous:
                if row["output_before"] != 1:
                    raise ValueError(f"round {number}: first observed decode did not follow prefill")
                observed_requests[rid] = row["budget"] + 1
            if rid in seen or (rid in previous and previous[rid] !=
                               (row["anchor"], row["pre_len"], row["budget"])):
                raise ValueError(f"round {number}: request continuity mismatch")
            seen.add(rid)
            n = commit.accepted_drafts + 1
            visible = commit.emitted[:row["budget"]]
            if (type(row["ignore_eos"]) is not bool or not row["ignore_eos"] or row["budget"] <= 0
                    or row["expected_tokens"] != commit.emitted or row["expected_commit_len"] != n
                    or row["output_before"] + row["budget"] != observed_requests[rid]
                    or row["visible"] != visible or type(row["finished"]) is not bool
                    or row["finished"] != (len(visible) == row["budget"])
                    or row["worker_tokens"] != commit.emitted
                    or row["commit_len"] != n or post != row["pre_len"] + n):
                raise ValueError(f"round {number}: greedy commit or visible budget mismatch")
            previous[rid] = None if row["finished"] else (visible[-1], post, row["budget"] - n)
            lengths[n] += 1
        totals["rounds"] += 1
        batch_sizes[len(rows)] += 1
        rejected_by_batch[len(rows)] += rejected
        totals["replayed_rounds"] += bool(record["replayed_graph"])
        totals["draft_layer_writes"] += len(layers)
        totals["tensor_comparisons"] += len(checks)
    if not totals["rounds"] or not totals["layer_rejected_rows"]:
        raise ValueError("no live rounds or no rejected KV rows exercised")
    if any(v is not None for v in previous.values()):
        raise ValueError("capture ended before every observed request finished")
    if expected_requests is not None and observed_requests != expected_requests:
        raise ValueError("observed request IDs or token budgets differ from the client workload")
    if require_graph and totals["replayed_rounds"] != totals["rounds"]:
        raise ValueError("expected every observed verify round to replay a CUDA graph")
    if require_batch_size is not None and not batch_sizes[require_batch_size]:
        raise ValueError(f"never verified an actual batch of size {require_batch_size}")
    if require_batch_size is not None and not rejected_by_batch[require_batch_size]:
        raise ValueError(f"no rejected rows in an actual batch of size {require_batch_size}")
    return {**totals, "commit_lengths": dict(sorted(lengths.items())),
            "batch_sizes": dict(sorted(batch_sizes.items())),
            "rejected_rows_by_batch_size": dict(sorted(rejected_by_batch.items())),
            "requests": len(previous), "finished_requests": sum(v is None for v in previous.values())}


def register():
    global _registered
    if _registered:
        return
    import torch
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
    from sglang.srt.managers.scheduler_components.batch_result_processor import SchedulerBatchResultProcessor
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.speculative import dflash_worker_v2 as dflash

    out = Path(os.environ["AX_QWEN4_COMMIT_PROBE"])
    limit = int(os.environ.get("AX_QWEN4_COMMIT_ROUNDS", "32"))
    active, expected_slots, expected_locations, rounds = None, None, None, 0
    kv_writes = {}
    waiting = {}
    reference = None
    if raw_sizes := os.environ.get("AX_QWEN4_STATE_REFERENCE"):
        from qwen4_state_reference import StateReference
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

        reference = StateReference(int(n) for n in raw_sizes.split(","))
        hc_policy = os.environ.get("AX_QWEN4_ATOMIC_HC_DIAGNOSTIC", "native")
        if hc_policy not in ("native", "paired"):
            raise ValueError("expected native or paired HC diagnostic policy")
        if hc_policy != "native":
            from sglang.srt.layers import hyperconnection

            native_hc_supported = hyperconnection.fused_hc_mix_supported
            native_hc_mix = hyperconnection.fused_hc_mix
            reference.hc_policy = hc_policy

            def fallback_hc(*args, **kw):
                eligible = native_hc_supported(*args, **kw)
                if eligible and reference.hc_policy == "bypass":
                    reference.hc_bypasses += 1
                    return False
                return eligible

            def count_hc_mix(*args, **kw):
                reference.hc_native_calls += 1
                return native_hc_mix(*args, **kw)

            hyperconnection.fused_hc_mix_supported = fallback_hc
            hyperconnection.fused_hc_mix = count_hc_mix

    def emit(record):
        with out.open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")

    def compare(got, expected):
        return {
            "elements": got.numel(),
            "finite": bool(torch.isfinite(got).all() and torch.isfinite(expected).all()),
            "equal": bool(torch.equal(got, expected)),
        }

    def wrap(owner, name, fn):
        original = getattr(owner, name)

        @wraps(original)
        def run(*a, **kw):
            return fn(original, *a, **kw)

        setattr(owner, name, run)

    def forward(original, worker, batch, *a, **kw):
        nonlocal active, expected_slots, expected_locations, rounds
        if waiting:
            raise RuntimeError("previous commit round did not reach the scheduler")
        if not batch.forward_mode.is_decode():
            return original(worker, batch, *a, **kw)
        if rounds >= limit:
            raise RuntimeError("commit probe reached its round limit before the workload ended")
        active = {"round": rounds, "gdn": [], "draft_kv": []}
        try:
            if reference is not None:
                reference.begin(batch)
            if worker.draft_kv_ring is not None or worker.use_compact_draft_cache:
                raise RuntimeError("commit probe requires a non-windowed draft without a KV ring")
            pool = worker.target_worker.model_runner.req_to_token_pool
            req_indices = batch.req_pool_indices[:len(batch.reqs)].long()
            expected_slots = live_gdn_slots(pool, req_indices)
            positions = batch.seq_lens[:, None] + torch.arange(worker.block_size, device=req_indices.device)
            virtual = pool.req_to_token[req_indices[:, None], positions.long()]
            expected_locations = worker.draft_model_runner.runner_ids.ids_in(IdSpaceKind.FULL, virtual).long()
            result = original(worker, batch, *a, **kw)
            if "rows" not in active:
                raise RuntimeError("decode round did not reach the checked acceptance path")
            active["published_lengths"] = result.new_seq_lens.tolist()
            active["replayed_graph"] = bool(result.can_run_cuda_graph)
            for req, row in zip(batch.reqs, active["rows"], strict=True):
                if req.rid in waiting:
                    raise RuntimeError("commit probe requires non-overlapped scheduling")
                row["request"] = req.rid
                waiting[req.rid] = active
            rounds += 1
            return result
        finally:
            if reference is not None:
                reference.end()
            active = None
            expected_slots = None
            expected_locations = None

    def decode_output(original, processor, batch, result, *a, **kw):
        before = {req.rid: len(req.output_ids_through_stop) for req in batch.reqs if req.rid in waiting}
        if before.keys() != waiting.keys() or (waiting and len(before) != len(batch.reqs)):
            raise RuntimeError("scheduler did not receive every verified row")
        value = original(processor, batch, result, *a, **kw)
        if before:
            records = {}
            for req in batch.reqs:
                if req.rid not in before:
                    continue
                record = waiting.pop(req.rid)
                records[record["round"]] = record
                row = next(row for row in record["rows"] if row["request"] == req.rid)
                row["output_before"] = before[req.rid]
                row["budget"] = req.sampling_params.max_new_tokens - before[req.rid]
                row["visible"] = list(req.output_ids_through_stop[before[req.rid]:])
                row["finished"] = req.finished()
                row["ignore_eos"] = req.sampling_params.ignore_eos
            for record in records.values():
                emit(record)
        return value

    def accept(original, worker, **kw):
        if active is None:
            return original(worker, **kw)
        if kw.get("cutoff_verify_lens") is not None or dflash.SIMULATE_ACC_LEN > 0:
            raise RuntimeError("commit probe requires real, fixed-width verify")
        if kw["sampling_info"] is not None and not kw["sampling_info"].is_all_greedy:
            raise RuntimeError("commit probe only supports greedy verification")
        candidates, pre = kw["candidates"].tolist(), kw["prefix_lens"].tolist()
        target = kw.get("target_predict")
        if target is None:
            target = kw["next_token_logits"].argmax(dim=-1)
        predicted = target.reshape(kw["bs"], -1).tolist()
        result = original(worker, **kw)
        _, lengths, _, tokens, *_ = result
        lengths, tokens = lengths.tolist(), tokens.tolist()
        active["rows"] = []
        for inp, pred, start, length, emitted in zip(candidates, predicted, pre, lengths, tokens, strict=True):
            expected = plan_greedy_commit(inp[1:], pred, len(pred), ())
            active["rows"].append({"anchor": inp[0], "pre_len": start, "commit_len": length,
                                   "draft": inp[1:], "predicted": pred, "worker_tokens": emitted[:length],
                                   "expected_tokens": expected.emitted,
                                   "expected_commit_len": expected.accepted_drafts + 1})
        return result

    def scatter(original, caches, slots, steps, track_slots, track_steps, *, src_indices_raw=None):
        if active is None:
            return original(caches, slots, steps, track_slots, track_steps, src_indices_raw=src_indices_raw)
        if caches.intermediate_ssm is None or track_slots is not None or track_steps is not None:
            raise RuntimeError("commit probe requires native GDN snapshots and radix cache off")
        live, chosen = slots.to(torch.long), steps.to(torch.long)
        if src_indices_raw is not None:
            raise RuntimeError("commit probe requires positional GDN scratch rows, without pipeline parallelism")
        source = torch.arange(live.numel(), device=live.device)
        if bool(((live < 0) | (chosen < 0)).any()):
            raise RuntimeError("commit probe received padded or uncommitted rows")
        if not torch.equal(live, expected_slots):
            raise RuntimeError("GDN commit slots differ from the target request pool mapping")
        expected = caches.intermediate_ssm[:, source, chosen].to(caches.temporal.dtype).clone()
        pairs = [(state, window) for state, window in zip(caches.conv, caches.intermediate_conv_window, strict=True)
                 if state.numel()]
        conv = [(state, window[:, source, chosen].to(state.dtype).clone()) for state, window in pairs]
        result = original(caches, slots, steps, track_slots, track_steps, src_indices_raw=src_indices_raw)
        active["gdn"].append({
            "steps": steps.tolist(), "slot_mapping_checked": True, "source_mapping_checked": True,
            "temporal": compare(caches.temporal[:, live], expected),
            "conv": [compare(state[:, live], want) for state, want in conv],
        })
        if reference is not None:
            reference.compare_committed(caches, live, steps, active)
        return result

    def append_kv(original, worker, **kw):
        if active is None:
            return original(worker, **kw)
        if kw.get("swa_cache_loc") is not None or worker._use_aux_graph or worker._aux_pending:
            raise RuntimeError("commit probe requires synchronous full-attention draft KV append")
        width = expected_locations.shape[1]
        mask = torch.arange(width, device=expected_locations.device) < kw["commit_lens"][:, None]
        accepted = expected_locations[mask]
        rejected = expected_locations[~mask]
        all_slots = expected_locations.flatten().tolist()
        if min(all_slots) <= 0 or len(set(all_slots)) != len(all_slots):
            raise RuntimeError("commit probe requires distinct non-sink physical draft locations")
        router = worker.draft_model_runner.token_to_kv_pool.layer_router
        originals = {}
        for layer in worker.draft_model.layers:
            route = router.layer(layer.self_attn.attn.layer_id)
            key = (id(route.view), route.view_layer_id)
            buffers = route.kv()
            originals[key] = (buffers, [buf[rejected].clone() for buf in buffers])
        try:
            result = original(worker, **kw)
            if kv_writes.keys() != originals.keys():
                raise RuntimeError("draft KV writes did not match the expected layer routes")
            for key, (buffers, before) in originals.items():
                want, lengths = kv_writes[key]
                active["draft_kv"].append({
                    "layer": key[1], "width": width, "committed": lengths,
                    "location_mapping_checked": True, "rejected_rows": rejected.numel(),
                    "written": [compare(buf[accepted], src) for buf, src in zip(buffers, want, strict=True)],
                    # Unallocated rows may still hold NaNs. Compare raw bits.
                    "rejected_unchanged": all(torch.equal(buf[rejected].contiguous().view(torch.uint8),
                                                          old.contiguous().view(torch.uint8))
                                              for buf, old in zip(buffers, before, strict=True)),
                })
            if reference is not None:
                reference.compare_kv(worker, originals, accepted, kw, active)
            return result
        finally:
            kv_writes.clear()

    def write_kv(original, pool, layer, loc_2d, commit_lens, cache_k, cache_v,
                 k_scale=None, v_scale=None, layer_id_override=None):
        args = (pool, layer, loc_2d, commit_lens, cache_k, cache_v, k_scale, v_scale, layer_id_override)
        if active is None:
            return original(*args)
        if pool.is_quantized_kv_cache or pool.use_hnd:
            raise RuntimeError("commit probe requires ordinary NHD draft KV storage")
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        key = (id(pool), layer_id)
        if key in kv_writes or not torch.equal(loc_2d, expected_locations):
            raise RuntimeError("duplicate draft KV write or location differs from request token table")
        mask = torch.arange(loc_2d.shape[1], device=loc_2d.device) < commit_lens[:, None]
        buffers = pool.get_kv_buffer(layer_id)
        if any(buf.dtype != torch.bfloat16 or src.dtype != buf.dtype
               for buf, src in zip(buffers, (cache_k, cache_v), strict=True)):
            raise RuntimeError("commit probe only compares unscaled BF16 inputs and storage")
        expected = [src.reshape(*loc_2d.shape, *buf.shape[1:])[mask].clone()
                    for buf, src in zip(buffers, (cache_k, cache_v), strict=True)]
        kv_writes[key] = (expected, commit_lens.tolist())
        return original(*args)

    wrap(dflash.DFlashWorkerV2, "forward_batch_generation", forward)
    wrap(dflash.DFlashWorkerV2, "_accept_block", accept)
    wrap(dflash.DFlashWorkerV2, "_append_target_hidden_decode", append_kv)
    wrap(SchedulerBatchResultProcessor, "process_batch_result_decode", decode_output)
    wrap(hybrid, "scatter_mamba_states_after_mtp_verify", scatter)
    wrap(MHATokenToKVPool, "set_kv_buffer_prefix_valid", write_kv)
    if reference is not None:
        def target_forward(original, runner, fb, pp_proxy_tensors):
            if (active is not None and not runner.is_draft_worker and fb.forward_mode.is_target_verify()
                    and len(reference.current) in reference.pair_sizes - reference.paired
                    and all(rid in reference.saved for rid in reference.current)):
                return reference.compare_next_logits(original, runner, fb, pp_proxy_tensors, active)
            return original(runner, fb, pp_proxy_tensors)

        def trace_attn(original, layer, hidden_states, *a, **kw):
            reference.trace_stage("residual_input", layer, hidden_states)
            output = original(layer, hidden_states, *a, **kw)
            reference.trace_stage("attention_input", layer, output)
            return output

        def trace_ffn(original, layer, hidden_states, *a, **kw):
            reference.trace_stage("ffn_input", layer, hidden_states)
            output = original(layer, hidden_states, *a, **kw)
            reference.trace_stage("ffn_output", layer, output)
            return output

        wrap(GDNAttnBackend, "forward_extend", reference.capture_layer)
        wrap(ModelRunner, "_forward_raw", target_forward)
        wrap(Qwen4ExpLayerExtensionMixin, "_prepare_attn_stage", trace_attn)
        wrap(Qwen4ExpLayerExtensionMixin, "_run_ffn_stage", trace_ffn)
    _registered = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--draft-layers", type=int, default=5)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--require-graph", action="store_true")
    parser.add_argument("--require-batch-size", type=int)
    parser.add_argument("--requests", type=Path, help="JSON object mapping client request IDs to token budgets")
    args = parser.parse_args()
    try:
        if args.draft_layers < 1 or args.width < 2 or (
            args.require_batch_size is not None and args.require_batch_size < 1
        ):
            raise ValueError("expected positive layer/batch counts and a verification width of at least two")
        expected = json.loads(args.requests.read_text()) if args.requests else None
        if args.requests and (not isinstance(expected, dict) or not expected
                              or any(type(n) is not int or n < 2 for n in expected.values())):
            raise ValueError("expected request IDs mapped to token budgets of at least two")
        result = summarize((json.loads(line) for line in args.receipt.read_text().splitlines()),
                           draft_layers=args.draft_layers, width=args.width, require_graph=args.require_graph,
                           require_batch_size=args.require_batch_size, expected_requests=expected)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
