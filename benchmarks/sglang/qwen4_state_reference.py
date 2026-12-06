"""Independent tensor replay and paired next-forward diagnostic for native Qwen4."""

import argparse
from copy import copy
from dataclasses import fields
import json
import math
from pathlib import Path


def replay_prefix(temporal, conv, mixed, a, b, weight, bias, a_log, dt_bias,
                  dimensions, lengths, *, round_beta, round_state):
    """Recompute only the accepted GDN inputs using tensor ops, not verify snapshots."""
    import torch
    from torch.nn import functional as F

    batch, width, channels = mixed.shape
    q_heads, k_heads, v_heads, key_dim, value_dim = dimensions
    if (q_heads != k_heads or v_heads % k_heads
            or temporal.shape != (batch, v_heads, value_dim, key_dim)
            or conv.shape != (batch, channels, weight.shape[1] - 1)
            or weight.shape[0] != channels or len(lengths) != batch
            or any(not 1 <= n <= width for n in lengths)):
        raise ValueError("unexpected Qwen4 GDN state or prefix layout")
    live = torch.tensor(lengths, device=mixed.device)
    state = temporal.float()
    window = conv
    weight = weight.float()
    for pos in range(max(lengths)):
        enabled = live > pos
        step = mixed[:, pos, :].to(window.dtype)
        taps = torch.cat((window, step.unsqueeze(-1)), dim=-1)
        filtered = (taps.float() * weight).sum(-1)
        if bias is not None:
            filtered = filtered + bias.float()
        filtered = F.silu(filtered).to(mixed.dtype).float()
        _, k, v = filtered.split((q_heads * key_dim, k_heads * key_dim, v_heads * value_dim), dim=-1)
        k = k.reshape(batch, k_heads, key_dim)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        k = k.repeat_interleave(v_heads // k_heads, dim=1)
        v = v.reshape(batch, v_heads, value_dim)
        gate = torch.exp(-a_log.float().exp() * F.softplus(a[:, pos, :].float() + dt_bias.float()))
        beta = b[:, pos, :].float().sigmoid()
        if round_beta:
            beta = beta.to(b.dtype).float()
        decayed = state * gate[:, :, None, None]
        residual = (v - (decayed * k[:, :, None, :]).sum(-1)) * beta[:, :, None]
        updated = torch.addcmul(decayed, residual[..., None], k[:, :, None, :])
        if round_state:
            updated = updated.to(temporal.dtype).float()
        state = torch.where(enabled[:, None, None, None], updated, state)
        window = torch.where(enabled[:, None, None], taps[..., 1:], window)
    return state.to(temporal.dtype), window


def metrics(got, want, *, logits=False):
    """Compare finite tensors without an invented acceptance tolerance."""
    import torch

    if got.shape != want.shape or got.dtype != want.dtype or not got.numel():
        raise ValueError("reference tensor shape or dtype mismatch")
    a, b = got.float(), want.float()
    if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
        raise ValueError("reference comparison contains non-finite values")
    delta = (a - b).abs()
    result = dict(elements=a.numel(), unequal=int((a != b).sum()), dtype=str(got.dtype),
                  max_abs=float(delta.max()), sum_abs=float(delta.sum(dtype=torch.float64)))
    if logits:
        best = a.topk(2, dim=-1).values
        margins = (best[..., 0] - best[..., 1]).reshape(-1)
        different = a.argmax(-1).reshape(-1) != b.argmax(-1).reshape(-1)
        result.update(rows=different.numel(), top1_diff=int(different.sum()),
                      min_margin=float(margins.min()),
                      max_changed_margin=float(margins[different].max()) if bool(different.any()) else None)
    return result


def summarize_reference(records, *, gdn_layers, draft_layers, pair_sizes, require_hc_pair=False):
    """Check coverage before reporting observations. A noisy pair is unqualified."""
    aggregate = {}
    pairs = {}
    state_lengths = set()

    def checked(m):
        if (type(m["elements"]) is not int or m["elements"] < 1 or type(m["unequal"]) is not int
                or not 0 <= m["unequal"] <= m["elements"] or not isinstance(m["dtype"], str)
                or not all(math.isfinite(m[k]) and m[k] >= 0 for k in ("max_abs", "sum_abs"))
                or (m["max_abs"] == 0) != (m["unequal"] == 0)
                or (m["sum_abs"] == 0) != (m["unequal"] == 0)
                or not m["max_abs"] <= m["sum_abs"]):
            raise ValueError("invalid tensor metrics")
        return m

    def add(name, m):
        m = checked(m)
        total = aggregate.setdefault(name, dict(tensors=0, exact_tensors=0, elements=0, unequal=0,
                                                max_abs=0.0, sum_abs=0.0, dtype=m["dtype"]))
        if total["dtype"] != m["dtype"]:
            raise ValueError("tensor comparison dtype changed")
        total["tensors"] += 1
        total["exact_tensors"] += int(m["unequal"] == 0)
        for key in ("elements", "unequal", "sum_abs"):
            total[key] += m[key]
        total["max_abs"] = max(total["max_abs"], m["max_abs"])

    for round_index, record in enumerate(records):
        if record["round"] != round_index or record["replayed_graph"] is not False:
            raise ValueError("state reference requires contiguous, eager-only rounds")
        state_lengths.update(row["expected_commit_len"] for row in record["rows"])
        for key, count, fields in (("state_reference", gdn_layers, ("temporal", "conv")),
                                   ("kv_reference", draft_layers, ("k", "v"))):
            layers = record[key]
            if [layer["layer"] for layer in layers] != list(range(count)):
                raise ValueError(f"round {round_index}: incomplete {key} coverage")
            for layer in layers:
                for field in fields:
                    add(field, layer[field])
        pair = record.get("next_logits_reference")
        if pair is None:
            continue
        bs = len(record["rows"])
        flat_ids = [token for row in record["rows"] for token in (row["anchor"], *row["draft"])]
        flat_pos = [row["pre_len"] + i for row in record["rows"] for i in range(len(row["draft"]) + 1)]
        if bs in pairs or pair["input_ids"] != flat_ids or pair["positions"] != flat_pos:
            raise ValueError("paired target verify received different or duplicate frozen inputs")
        temporal_swap, conv_swap = (checked(pair[k]) for k in ("temporal_swap", "conv_swap"))
        observations = {k: checked(pair[k]) for k in ("native_repeat", "native_serving", "gdn_intervention")}
        for value in observations.values():
            if (value["rows"] != len(flat_ids) or type(value["top1_diff"]) is not int
                    or not 0 <= value["top1_diff"] <= value["rows"]
                    or (value["unequal"] == 0 and value["top1_diff"] != 0)):
                raise ValueError("incomplete paired logits coverage")
        if len({(v["dtype"], v["elements"]) for v in observations.values()}) != 1:
            raise ValueError("paired logits size or dtype differs across lanes")
        divergence = pair.get("native_first_divergence")
        if divergence is not None:
            if divergence["stage"] not in ("residual_input", "attention_input", "ffn_input", "ffn_output"):
                raise ValueError("unknown layer trace stage")
            checked(divergence["metrics"])
        bypasses = pair.get("atomic_hc_bypasses", 0)
        if type(bypasses) is not int or bypasses < 0:
            raise ValueError("invalid atomic HC bypass count")
        pairs[bs] = dict(round=round_index, native_controls_exact=all(
            observations[k]["unequal"] == 0 for k in ("native_repeat", "native_serving")),
            temporal_swap=temporal_swap, conv_swap=conv_swap, native_first_divergence=divergence,
            atomic_hc_bypasses=bypasses, **observations)
        if (split := pair.get("same_prestate_hc")) is not None:
            counts = split["dispatch"]
            if (set(counts) != {"a1", "a2", "fallback1", "fallback2", "serving"}
                    or any(len(count) != 2 or any(type(n) is not int or n < 0 for n in count)
                           for count in counts.values())
                    or any(counts[k][0] == 0 or counts[k][1] != 0 for k in ("a1", "a2", "serving"))
                    or any(counts[k][0] != 0 or counts[k][1] != counts["a1"][0]
                           for k in ("fallback1", "fallback2"))):
                raise ValueError("paired HC directions did not take their intended dispatch")
            delta = checked(split["fallback_repeat"])
            if delta["rows"] != len(flat_ids) or delta["elements"] != observations["native_repeat"]["elements"]:
                raise ValueError("incomplete fallback logit rows")
            fallback_divergence = split["fallback_first_divergence"]
            if fallback_divergence is not None:
                checked(fallback_divergence["metrics"])
            pairs[bs]["same_prestate_hc"] = split
        elif require_hc_pair:
            raise ValueError("missing same-prestate HC comparison")
    if not aggregate or pairs.keys() != set(pair_sizes):
        raise ValueError("missing planned batch sizes for the paired next-forward diagnostic")
    for total in aggregate.values():
        total["mean_abs"] = total.pop("sum_abs") / total["elements"]
    return {"committed_payloads": aggregate, "observed_commit_lengths": sorted(state_lengths),
            "next_logits_by_batch": pairs}


class StateReference:
    """Lives only in the non-overlap diagnostic worker, never in timed runs."""

    def __init__(self, pair_sizes):
        self.pair_sizes = set(pair_sizes)
        if not self.pair_sizes or min(self.pair_sizes) < 1:
            raise ValueError("expected one or more positive paired batch sizes")
        self.paired = set()
        self.saved = {}
        self.current = None
        self.current_indices = None
        self.round = -1
        self.saved_at = None
        self.layers = {}
        self.probing = False
        self.trace = None
        self.hc_policy = "native"
        self.hc_bypasses = 0
        self.hc_native_calls = 0

    def begin(self, batch):
        self.round += 1
        self.current = tuple(req.rid for req in batch.reqs)
        self.current_indices = batch.req_pool_indices.clone()
        self.layers.clear()

    def end(self):
        self.current = None
        self.current_indices = None
        self.layers.clear()

    def trace_stage(self, name, layer, activation):
        if self.trace is not None:
            self.trace.append((layer.layer_id, name, activation.detach().clone()))

    @staticmethod
    def first_trace_difference(reference, candidate):
        comparable = [(layer, stage) for layer in range(40) for stage in
                      ("residual_input", "attention_input", "ffn_input", "ffn_output")]
        for trace in (reference, candidate):
            if [(layer, stage) for layer, stage, _ in trace] != comparable:
                raise RuntimeError("paired diagnostic did not trace all 40 target decoder layers")
        for (layer, stage, a), (_, _, b) in zip(reference, candidate, strict=True):
            diff = metrics(a, b)
            if diff["unequal"]:
                return dict(layer=layer, stage=stage, metrics=diff)
        return None

    def capture_layer(self, original, backend, layer, forward_batch, mixed_qkv, a, b, **kw):
        import torch

        if self.current is None or self.probing or not forward_batch.forward_mode.is_target_verify():
            return original(backend, layer, forward_batch, mixed_qkv, a, b, **kw)
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

        meta = backend.forward_metadata
        cache = backend.state_layer_cache(layer.layer_id)
        bs, width = len(self.current), forward_batch.spec_info.draft_token_num
        slot = meta.mamba_cache_indices[:bs].long().clone()
        kernel = backend.kernel_dispatcher.verify_kernel
        route = backend.state_layer(layer.layer_id).view_layer_id
        if (route in self.layers or type(kernel) is not TritonGDNKernel or cache.temporal.dtype != torch.float32
                or meta.retrieve_parent_token is not None or meta.retrieve_next_token is not None
                or layer.activation not in ("silu", "swish") or width != 4
                or len(cache.conv) != 1 or a.shape[0] != bs * width):
            raise RuntimeError("unsupported eager Qwen4 GDN diagnostic layout")
        self.layers[route] = (
            cache.temporal[slot], cache.conv[0][slot], mixed_qkv.reshape(bs, width, -1).clone(),
            a.reshape(bs, width, -1).clone(), b.reshape(bs, width, -1).clone(), layer.conv_weights,
            layer.bias, layer.A_log, layer.dt_bias,
            (layer.num_q_heads, layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim),
            bool(kernel._recurrent_kwargs.get("round_beta_to_input_dtype")
                 or (kernel._match_packed_verify and b.dtype == torch.bfloat16)), slot,
        )
        return original(backend, layer, forward_batch, mixed_qkv, a, b, **kw)

    def compare_committed(self, caches, slots, steps, record):
        import torch

        self.saved = {}
        self.saved_at = None
        expected_layers = set(range(caches.temporal.shape[0]))
        if not expected_layers or self.layers.keys() != expected_layers:
            raise RuntimeError("reference did not observe every eager GDN layer")
        lengths = [step + 1 for step in steps.tolist()]
        comparison, per_layer = [], []
        for index in sorted(self.layers):
            *inputs, round_beta, observed_slots = self.layers[index]
            if not torch.equal(observed_slots, slots):
                raise RuntimeError("verify and commit disagree on live GDN slots")
            state, conv = replay_prefix(*inputs, lengths, round_beta=round_beta, round_state=False)
            comparison.append(dict(layer=index, temporal=metrics(caches.temporal[index, slots], state),
                                   conv=metrics(caches.conv[0][index, slots], conv)))
            per_layer.append((state, conv))
        record["state_reference"] = comparison
        states, convs = (torch.stack(x) for x in zip(*per_layer, strict=True))
        native, native_conv = caches.temporal[:, slots], caches.conv[0][:, slots]
        self.saved = {
            rid: (slot, row["pre_len"] + n, states[:, i], convs[:, i], native[:, i], native_conv[:, i])
            for i, (rid, slot, row, n) in enumerate(zip(
                self.current, slots.tolist(), record["rows"], lengths, strict=True))
        }
        self.saved_at = self.round
        self.layers.clear()

    def compare_kv(self, worker, actual, accepted, kw, record):
        """Independent of fused KV materialization, using the eager per-layer projection."""
        import torch

        draft = worker.draft_model
        width = kw["cache_loc_2d"].shape[1]
        mask = torch.arange(width, device=accepted.device) < kw["commit_lens"][:, None]
        if not torch.equal(accepted, kw["cache_loc_2d"][mask]):
            raise RuntimeError("draft KV prefix inputs disagree with independent location mapping")
        hidden = draft.project_target_hidden(kw["target_hidden"])
        outputs = []
        for layer_id, layer in enumerate(draft.layers):
            attn = layer.self_attn
            router = worker.draft_model_runner.token_to_kv_pool.layer_router
            route = router.layer(attn.attn.layer_id)
            key = (id(route.view), route.view_layer_id)
            if key not in actual:
                raise RuntimeError("reference draft KV layer was not observed")
            layer_hidden = draft.prepare_context_hidden_for_kv(layer, hidden)
            k, v = attn.kv_proj_only(layer_hidden)
            k = attn.apply_k_rope(kw["positions"], attn.apply_k_norm(k))
            out = []
            for stored, projected in zip(actual[key][0], (k, v), strict=True):
                comparable = projected.reshape(*mask.shape, *stored.shape[1:])[mask]
                out.append(metrics(stored[accepted], comparable))
            outputs.append(dict(layer=layer_id, k=out[0], v=out[1]))
        record["kv_reference"] = outputs

    def compare_next_logits(self, original, runner, fb, pp_proxy_tensors, record):
        """A1/A2: native controls, B: only previous GDN commit differs, A3: serving."""
        import torch
        from qwen4_commit_probe import live_gdn_slots
        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        bs = len(self.current)
        pool = runner.token_to_kv_pool
        if (type(pool) is not QSATokenToKVPool or runner.decode_cuda_graph_runner is not None
                or not isinstance(fb.spec_info, DFlashVerifyInput) or fb.spec_info.draft_token_num != 4
                or fb.spec_info.custom_mask is not None or fb.spec_info.ragged_verify_layout is not None
                or pp_proxy_tensors is not None or fb.batch_size != bs):
            raise RuntimeError("paired logits require eager native QSA and no decode graph runner")
        if not torch.equal(fb.req_pool_indices, self.current_indices):
            raise RuntimeError("paired verify request rows differ from the scheduler")
        field_names = ("input_ids", "positions", "mrope_positions", "req_pool_indices", "seq_lens",
                       "seq_lens_cpu", "out_cache_loc", "out_cache_loc_virtual")
        tensors = {field.name: value.clone() for field in fields(fb)
                   if isinstance((value := getattr(fb, field.name)), torch.Tensor)}
        frozen = {name: tensors[name] for name in field_names if name in tensors}
        plan = fb.iteration_ids
        if (plan is None or plan.write_virtual is None or fb.iteration_cols is not None
                or not torch.equal(plan.req_pool_indices, frozen["req_pool_indices"])
                or not torch.equal(plan.seq_lens, frozen["seq_lens"])):
            raise RuntimeError("paired logits require a fixed full-window target address plan")
        virtual = plan.write_virtual.clone()
        cpu_lens = plan.seq_lens_cpu.clone() if plan.seq_lens_cpu is not None else None
        spec_inputs = {field.name: value.clone() for field in fields(fb.spec_info)
                       if isinstance((value := getattr(fb.spec_info, field.name)), torch.Tensor)}
        linear = runner.attn_backend.linear_attn_backend
        caches = linear.state_pool.get_speculative_mamba2_params_all_layers()
        slots = live_gdn_slots(runner.req_to_token_pool, fb.req_pool_indices)
        preceding = [self.saved[rid] for rid in self.current]
        if (self.saved_at != self.round - 1
                or list(zip(slots.tolist(), fb.seq_lens.tolist(), strict=True)) != [row[:2] for row in preceding]):
            raise RuntimeError("paired verify did not start from the preceding GDN commit")
        state, conv, native, native_conv = (torch.stack(x, dim=1) for x in
                                           zip(*(row[2:] for row in preceding), strict=True))
        if not (torch.equal(caches.temporal[:, slots], native) and torch.equal(caches.conv[0][:, slots], native_conv)):
            raise RuntimeError("native GDN state changed between commit and the paired verify")
        temporal_swap = metrics(native, state)
        conv_swap = metrics(native_conv, conv)
        # The target writes full K/V and three QSA buffers. Verify scratch is
        # write-only for the fixed native linear chain. Restore persistent PLE
        # too, even though verify is not expected to commit its scratch.
        full = pool.full_kv_pool
        buffers = [*full.k_buffer, *full.v_buffer, *pool.qsa_key_state_buffer_pool,
                   *pool.qsa_compressed_k_buffer_pool, pool.qsa_rope_position_buffer,
                   caches.temporal, *caches.conv]
        for part, name in ((NGRAM_PART, "context"), (SHORT_CONV_PART, "conv_state")):
            view = pool.layer_router.part_view(part)
            if view is not None and (buffer := getattr(view, name)) is not None:
                buffers.append(buffer)
        snapshots = [x.clone() for x in buffers]
        hc_bypasses_at_entry = self.hc_bypasses
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()

        def restore():
            for tensor, saved in zip(buffers, snapshots, strict=True):
                tensor.copy_(saved)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)

        def assert_frozen(arm):
            if any(not torch.equal(getattr(arm, name), value) for name, value in frozen.items()):
                raise RuntimeError("target verify modified frozen inputs, lengths, or addresses")

        dispatch = {}

        def counts():
            return self.hc_native_calls, self.hc_bypasses

        def record_dispatch(name, before):
            dispatch[name] = [a - b for a, b in zip(counts(), before, strict=True)]

        def lane(lane_name, reference=False, trace=False):
            restore()
            if reference:
                caches.temporal[:, slots] = state
                caches.conv[0][:, slots] = conv
            compare_temporal, compare_conv = (state, conv) if reference else (native, native_conv)
            if not (torch.equal(caches.temporal[:, slots], compare_temporal)
                    and torch.equal(caches.conv[0][:, slots], compare_conv)):
                raise RuntimeError("paired lane did not install its intended GDN state")
            arm = copy(fb)
            for name, value in tensors.items():
                setattr(arm, name, value.clone())
            arm.spec_info = copy(fb.spec_info)
            for name, value in spec_inputs.items():
                setattr(arm.spec_info, name, value.clone())
            fresh = runner.runner_ids.plan(
                req_pool_indices=arm.req_pool_indices, seq_lens=arm.seq_lens,
                seq_lens_cpu=None if cpu_lens is None else cpu_lens.clone(),
                write_virtual=virtual.clone(), read_extent=plan.read_extent,
            )
            fresh.bind(arm, runner.runner_ids)
            arm.spec_info.iteration_ids = fresh
            arm.forward_metadata_ready = False
            assert_frozen(arm)
            self.trace = [] if trace else None
            before = counts()
            try:
                result = original(runner, arm, pp_proxy_tensors)
                stages = self.trace
            finally:
                self.trace = None
            assert_frozen(arm)
            if result.can_run_graph or result.logits_output.next_token_logits is None:
                raise RuntimeError("paired lane did not return eager target logits")
            record_dispatch(lane_name, before)
            return result.logits_output.next_token_logits.clone(), stages

        self.probing = True
        policy = self.hc_policy
        split = None
        try:
            a1, trace1 = lane("a1", trace=True)
            a2, trace2 = lane("a2", trace=True)
            b, _ = lane("gdn_intervention", reference=True)
            if policy == "paired":
                self.hc_policy = "bypass"
                f1, ftrace1 = lane("fallback1", trace=True)
                f2, ftrace2 = lane("fallback2", trace=True)
                split = dict(fallback_repeat=metrics(f1, f2, logits=True),
                             fallback_first_divergence=self.first_trace_difference(ftrace1, ftrace2))
        finally:
            restore()
            self.probing = False
            self.hc_policy = policy
        fb.forward_metadata_ready = False
        before = counts()
        result = original(runner, fb, pp_proxy_tensors)
        record_dispatch("serving", before)
        assert_frozen(fb)
        if result.can_run_graph:
            raise RuntimeError("serving arm did not use the eager target path")
        a3 = result.logits_output.next_token_logits
        record["next_logits_reference"] = dict(
            input_ids=frozen["input_ids"].tolist(), positions=frozen["positions"].tolist(),
            temporal_swap=temporal_swap, conv_swap=conv_swap,
            native_first_divergence=self.first_trace_difference(trace1, trace2),
            atomic_hc_bypasses=self.hc_bypasses - hc_bypasses_at_entry,
            native_repeat=metrics(a1, a2, logits=True), native_serving=metrics(a1, a3, logits=True),
            gdn_intervention=metrics(a1, b, logits=True),
        )
        if split is not None:
            split["dispatch"] = {k: v for k, v in dispatch.items() if k != "gdn_intervention"}
            record["next_logits_reference"]["same_prestate_hc"] = split
        self.paired.add(bs)
        return result


def main():
    from qwen4_commit_probe import summarize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--gdn-layers", type=int, default=30)
    parser.add_argument("--draft-layers", type=int, default=5)
    parser.add_argument("--pair-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--require-hc-pair", action="store_true")
    args = parser.parse_args()
    try:
        if min(args.gdn_layers, args.draft_layers, *args.pair_sizes) < 1:
            raise ValueError("layer counts and batch sizes must be positive")
        records = [json.loads(line) for line in args.receipt.read_text().splitlines()]
        commits = summarize(records, draft_layers=args.draft_layers, require_batch_size=max(args.pair_sizes),
                            expected_requests=json.loads(args.requests.read_text()))
        reference = summarize_reference(records, gdn_layers=args.gdn_layers, draft_layers=args.draft_layers,
                                        pair_sizes=args.pair_sizes, require_hc_pair=args.require_hc_pair)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({"commit_checks": commits, **reference}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
