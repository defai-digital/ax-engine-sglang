"""Trace one Qwen4 AR prefill canary and substitute layer-zero outputs.

Use install() in an isolated copy of the pinned SGLang Qwen4 model module
before launching an eager, TP1, non-atomic HC server. The optional second
intervention also substitutes the GDN output projection. Never use for timing.
"""

import argparse
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from probe_qwen4_prefill_canary import EXPECTED_WORKLOAD


SOLO = (11,)
GROUP = (11, 12, 13, 14)
PLAN_COMPARE = ("solo", "group", "group", "solo")
PLAN = ("solo", "group", "replace", "replace", "group", "solo")
PLAN_WITH_PROJECTION = ("solo", "group", "replace", "replace_project",
                        "replace_project", "replace", "group", "solo")
GDN_INPUT_STAGES = ("0.hc_used", "0.gdn_input", "0.gdn_qkvz", "0.gdn_ba",
                    "0.conv_input", "0.conv_output", "0.recurrence_q",
                    "0.recurrence_k", "0.recurrence_v", "0.recurrence_g",
                    "0.recurrence_beta", "0.recurrence_output", "0.gdn_normalized")


def read_workload(path):
    prompts = json.loads(Path(path).read_text())
    if sha256(json.dumps(prompts).encode()).hexdigest() != EXPECTED_WORKLOAD:
        raise ValueError("use the pinned Qwen4 Optuna screen workload")
    return prompts


def drive(prompts, send, plan=PLAN):
    receipts = []
    for step, lane in enumerate(plan):
        indices = SOLO if lane == "solo" else GROUP
        ids = [f"ax-boundary-{step}-{index}" for index in indices]
        rows = send({
            "rid": ids, "input_ids": [prompts[index] for index in indices],
            "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
            "return_logprob": True, "top_logprobs_num": 5,
        })
        if len(rows) != len(ids):
            raise ValueError("unexpected response count")
        for row, rid in zip(rows, ids, strict=True):
            meta = row["meta_info"]
            if (meta["id"] != rid or meta["completion_tokens"] != 1
                    or len(row["output_ids"]) != 1 or len(meta["output_top_logprobs"]) != 1
                    or len(meta["output_top_logprobs"][0]) != 5):
                raise ValueError(f"invalid token receipt for {rid}")
        receipts.append({"lane": lane, "indices": indices, "token_ids": [r["output_ids"][0] for r in rows],
                         "top_five_canary": rows[0]["meta_info"]["output_top_logprobs"][0]})
    return receipts


def audit(trace, client, *, required_plan=None):
    """Require matching HTTP/worker receipts and independent controls before interpretation."""
    plans = {len(plan): plan for plan in (PLAN_COMPARE, PLAN, PLAN_WITH_PROJECTION)}
    plan = plans.get(len(trace), PLAN)
    if (len(trace) != len(plan) or len(client) != len(plan)
            or (required_plan is not None and plan != required_plan)):
        raise ValueError("incomplete prefill probe")
    if plan != plan[::-1]:
        raise ValueError("expected mirrored prefill controls")
    keys = list(trace[0]["stages"])
    required = {"0.layer_input", "0.hc_norm", "0.hc_raw", "0.hc_used", "0.gdn_input", "0.gdn_qkvz",
                "0.gdn_output", "39.layer_output", "logits"}
    dual = plan == PLAN_WITH_PROJECTION
    implementation = trace[0].get("projection_implementation")
    if dual:
        required.update(GDN_INPUT_STAGES, {"0.hc_residual", "0.gdn_project_raw",
                                          "0.gdn_project_used", "0.ffn_norm", "0.ffn_input"})
        if implementation is None:
            raise ValueError("missing projection implementation")
    if not required.issubset(keys):
        raise ValueError("missing prefill boundary stages")
    for step, (record, http, lane) in enumerate(zip(trace, client, plan, strict=True)):
        indices = SOLO if lane == "solo" else GROUP
        lengths = [128] if lane == "solo" else [128, 160, 208, 256]
        if (record["step"] != step or record["lane"] != lane or http["lane"] != lane
                or tuple(record["indices"]) != indices or tuple(http["indices"]) != indices
                or record["lengths"] != lengths or list(record["stages"]) != keys
                or record.get("projection_implementation") != implementation
                or len(http["token_ids"]) != len(indices)
                or record["greedy_id"] != http["token_ids"][0]):
            raise ValueError(f"inconsistent prefill receipt at step {step}")
    for i in range(len(plan) // 2):
        j = len(plan) - 1 - i
        if (trace[i]["stages"] != trace[j]["stages"]
                or client[i]["top_five_canary"] != client[j]["top_five_canary"]
                or client[i]["token_ids"] != client[j]["token_ids"]):
            raise ValueError(f"within-lane controls drifted at steps {i} and {j}")

    arms = {lane: trace[step] for step, lane in enumerate(plan[:len(plan) // 2])}
    solo, baseline = (arms[lane]["stages"] for lane in ("solo", "group"))
    first_after_hc = None
    if "replace" in arms:
        intervened = arms["replace"]["stages"]
        upstream = ("0.layer_input", "0.hc_residual", "0.hc_norm", "0.hc_raw")
        for stage in (key for key in upstream if key in keys):
            if baseline[stage] != intervened[stage]:
                raise ValueError(f"substitution changed a stage upstream of the intervention: {stage}")
        for stage in ("0.hc_used", "0.gdn_input"):
            if solo[stage] != intervened[stage]:
                raise ValueError(f"substitution did not restore {stage}")
        first_after_hc = next((key for key in keys if key != "0.hc_raw" and intervened[key] != solo[key]), None)
    first_after_both = None
    if dual:
        patched = arms["replace_project"]["stages"]
        for key in GDN_INPUT_STAGES:
            if patched[key] != intervened[key] or patched[key] != solo[key]:
                raise ValueError(f"projection substitution did not preserve its inputs: {key}")
        if patched["0.gdn_project_raw"] != intervened["0.gdn_project_raw"]:
            raise ValueError("projection substitution changed the raw projection")
        for key in ("0.gdn_project_used", "0.gdn_output"):
            if patched[key] != solo[key]:
                raise ValueError(f"projection substitution did not restore {key}")
        first_after_both = next(
            (key for key in keys if key not in {"0.hc_raw", "0.gdn_project_raw"}
             and patched[key] != solo[key]), None
        )
    return {
        "tokens": {lane: record["greedy_id"] for lane, record in arms.items()},
        "companion_tokens": {lane: client[step]["token_ids"][1:]
                             for step, lane in enumerate(arms) if lane != "solo"},
        "projection_implementation": implementation,
        "first_difference_baseline": next((key for key in keys if baseline[key] != solo[key]), None),
        "first_difference_after_replacement": first_after_hc,
        "first_difference_after_both": first_after_both,
        "stages": {
            key: {lane: record["stages"][key] for lane, record in arms.items()}
            for key in keys
            if key.startswith("0.") or key == "logits"
        },
    }


def install(model_class, mixin, linear_class, attention_class, gdn_class):
    import torch
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend, GDNKernelDispatcher

    workload = read_workload(os.environ["AX_PREFILL_BOUNDARY_PROMPTS"])
    path = Path(os.environ["AX_PREFILL_BOUNDARY_TRACE"])
    if os.environ.get("AX_PREFILL_BOUNDARY_COMPARE") == "1":
        plan = PLAN_COMPARE
    else:
        plan = PLAN_WITH_PROJECTION if os.environ.get("AX_PREFILL_BOUNDARY_SECOND") == "1" else PLAN
    replay_dir = os.environ.get("AX_PREFILL_BOUNDARY_REPLAY")
    if replay_dir and plan != PLAN_WITH_PROJECTION:
        raise ValueError("operator replay requires both substitutions")
    count = len(workload[SOLO[0]])
    inputs = {i: tuple(workload[i]) for i in GROUP}
    state = {"step": 0, "record": None, "layer": None, "solo": None, "solo_projection": None}
    refs = {}

    def capture(kind, **values):
        if not replay_dir:
            return
        lane = state["record"]["lane"]
        wanted = "replace" if kind == "gdn-project" else "replace_project"
        step = state["step"]
        if step >= len(plan) // 2 or lane not in ("solo", wanted):
            return
        # CPU copies avoid keeping the live forward's storage pinned. The trace
        # and independent replay verify that the copies are numerically faithful.
        payload = {key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                   for key, value in values.items()}
        dest = Path(replay_dir) / f"{kind}-{lane}.pt"
        with dest.open("xb") as handle:
            torch.save(payload, handle)

    def digest(tensor):
        return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    def stage(key, value, *, per_sequence=False):
        record = state["record"]
        if record is None:
            return
        expected = len(record["lengths"]) if per_sequence else sum(record["lengths"])
        if value.shape[0] != expected:
            raise RuntimeError(f"{key} has shape {value.shape}, expected {expected} rows")
        x = value[:1 if per_sequence else count].detach().cpu().clone()
        if key in record["stages"]:
            raise RuntimeError(f"duplicate trace stage {key}")
        if record["step"] == 0:
            refs[key] = x
        y = refs[key]
        if x.shape != y.shape or x.dtype != y.dtype or not torch.isfinite(x).all():
            raise RuntimeError(f"invalid comparison at {key}")
        record["stages"][key] = {
            "different": int(torch.count_nonzero(x != y)), "elements": x.numel(),
            "max_abs": float((x.float() - y.float()).abs().max()), "sha256": digest(x),
        }

    parent = model_class.forward

    @wraps(parent)
    def model(self, input_ids, positions, forward_batch, *args, **kwargs):
        lengths = list(forward_batch.extend_seq_lens_cpu or ())
        expect = {tuple(len(inputs[i]) for i in group): group for group in (SOLO, GROUP)}
        actual = expect.get(tuple(lengths))
        if (actual is None or state["step"] >= len(plan)
                or not forward_batch.logical_forward_mode.is_extend_without_speculative()):
            return parent(self, input_ids, positions, forward_batch, *args, **kwargs)
        tokens = tuple(forward_batch.input_ids.tolist())
        if tokens != tuple(token for i in actual for token in inputs[i]):
            return parent(self, input_ids, positions, forward_batch, *args, **kwargs)
        expected_positions = [j for length in lengths for j in range(length)]
        if positions.tolist() != expected_positions or any(forward_batch.extend_prefix_lens_cpu):
            raise RuntimeError("unexpected positions, cached prefix, or prefill count")
        if state["record"] is not None:
            raise RuntimeError("canary tracing requires a serial, non-reentrant forward")
        step = state["step"]
        lane = plan[step]
        if (actual == SOLO) != (lane == "solo"):
            raise RuntimeError(f"step {step} has the wrong actual prefill group {actual}")
        record = {"lane": lane, "step": step, "lengths": lengths, "indices": actual, "stages": {}}
        state.update(record=record, layer=None)
        try:
            output = parent(self, input_ids, positions, forward_batch, *args, **kwargs)
            stage("logits", output.next_token_logits, per_sequence=True)
            record["greedy_id"] = int(output.next_token_logits[0].argmax())
            with path.open("a") as file:
                file.write(json.dumps(record, allow_nan=False) + "\n")
            state["step"] += 1
            return output
        finally:
            state.update(record=None, layer=None)

    def layer_forward(original):
        @wraps(original)
        def forward(self, *args, **kwargs):
            if state["record"] is None:
                return original(self, *args, **kwargs)
            layer = self.layer_id
            state["layer"] = layer
            try:
                residual = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                stage(f"{layer}.layer_input", residual)
                out = original(self, *args, **kwargs)
                stage(f"{layer}.layer_output", out)
                return out
            finally:
                state["layer"] = None
        return forward

    plain_mix = mixin._attn_mix

    @wraps(plain_mix)
    def attn_mix(self, residual):
        mixed, mix_state = plain_mix(self, residual)
        record = state["record"]
        if record is None:
            return mixed, mix_state
        layer = self.layer_id
        if not getattr(self.attn_hyper_connection, "_ax_qwen4_stable_hc", False):
            raise RuntimeError("expected the non-atomic target HC route")
        if layer == 0:
            if mix_state[2] is not None:
                raise RuntimeError("unexpected layer-zero HC partials on the prefill canary")
            stage("0.hc_residual", mix_state[0])
        stage(f"{layer}.hc_norm", mix_state[1])
        stage(f"{layer}.hc_raw", mixed)
        if layer == 0 and record["step"] == 0:
            state["solo"] = mixed.detach().clone()
        if layer == 0 and record["lane"] in ("replace", "replace_project"):
            if (record["stages"]["0.hc_norm"]["different"]
                    or record["stages"]["0.hc_residual"]["different"] or state["solo"] is None):
                raise RuntimeError("cannot substitute HC output for a different normalized input")
            mixed = mixed.clone()
            mixed[:count].copy_(state["solo"])
        stage(f"{layer}.hc_used", mixed)
        return mixed, mix_state

    plain_gdn = gdn_class.forward
    plain_proj = gdn_class._forward_input_proj
    plain_ffn = mixin._ffn_mix
    plain_conv = GDNAttnBackend._convolve_prefill
    plain_extend = GDNKernelDispatcher.extend

    @wraps(plain_gdn)
    def gdn(self, hidden_states, forward_batch):
        layer = state["layer"]
        if layer is None:
            return plain_gdn(self, hidden_states, forward_batch)
        stage(f"{layer}.gdn_input", hidden_states)
        handles = []
        if layer == 0:
            def trace_norm(_module, _inputs, value):
                stage("0.gdn_normalized", value.reshape(hidden_states.shape[0], -1))

            def trace_projection(module, actual_inputs, output):
                y, bias = output
                record = state["record"]
                record["projection_implementation"] = {
                    "quant_method": type(module.quant_method).__name__,
                    "dtype": str(module.weight.dtype),
                    "weight_shape": list(module.weight.shape),
                }
                if replay_dir and (bias is not None or module.bias is not None
                                   or type(module.quant_method).__name__ != "UnquantizedLinearMethod"
                                   or module.weight.dtype != torch.bfloat16):
                    raise RuntimeError("expected a bias-free BF16 GDN projection")
                if replay_dir:
                    stage("0.gdn_project_input", actual_inputs[0])
                stage("0.gdn_project_raw", y)
                if replay_dir:
                    capture("gdn-project", inputs=actual_inputs[0], output=y, weight=module.weight)
                if record["step"] == 0:
                    state["solo_projection"] = y.detach().clone()
                if record["lane"] == "replace_project":
                    if bias is not None or record["stages"]["0.gdn_normalized"]["different"]:
                        raise RuntimeError("cannot substitute projection with different input or bias")
                    y = y.clone()
                    y[:count].copy_(state["solo_projection"])
                stage("0.gdn_project_used", y)
                return y, bias

            handles = [self.norm.register_forward_hook(trace_norm),
                       self.out_proj.register_forward_hook(trace_projection)]
        try:
            out = plain_gdn(self, hidden_states, forward_batch)
        finally:
            for handle in handles:
                handle.remove()
        stage(f"{layer}.gdn_output", out)
        return out

    @wraps(plain_proj)
    def projection(self, hidden_states):
        qkvz, ba = plain_proj(self, hidden_states)
        layer = state["layer"]
        if layer is not None:
            stage(f"{layer}.gdn_qkvz", qkvz)
            stage(f"{layer}.gdn_ba", ba)
        return qkvz, ba

    @wraps(plain_ffn)
    def ffn_mix(self, residual):
        mixed, mix_state = plain_ffn(self, residual)
        if replay_dir and self.layer_id == 0 and state["record"] is not None:
            hc = self.mlp_hyper_connection
            if not getattr(hc, "_ax_qwen4_stable_hc", False) or mix_state[2] is not None:
                raise RuntimeError("unexpected layer-zero FFN HC path")
            stage("0.ffn_residual_input", residual)
            stage("0.ffn_residual_returned", mix_state[0])
            capture("ffn-hc", inputs=mix_state[1], output=mixed,
                    residual=residual, down=hc.input_mix_weight_down.weight,
                    up=hc.input_mix_weight_up.weight, streams=hc.hc_count)
        stage(f"{self.layer_id}.ffn_norm", mix_state[1])
        stage(f"{self.layer_id}.ffn_input", mixed)
        return mixed, mix_state

    @wraps(plain_conv)
    def conv(self, layer, forward_batch, mixed_qkv, *args, **kwargs):
        traced = state["layer"] == 0 and layer.layer_id == 0
        if traced:
            stage("0.conv_input", mixed_qkv)
        out = plain_conv(self, layer, forward_batch, mixed_qkv, *args, **kwargs)
        if traced:
            stage("0.conv_output", out)
        return out

    @wraps(plain_extend)
    def extend(self, q, k, v, g, beta, **kwargs):
        traced = state["layer"] == 0 and kwargs.get("layer_id") == 0
        if traced:
            for label, value in (("q", q[0]), ("k", k[0]), ("v", v[0]),
                                 ("g", None if g is None else g[0]),
                                 ("beta", None if beta is None else beta[0])):
                if value is not None:
                    stage(f"0.recurrence_{label}", value)
        out = plain_extend(self, q, k, v, g, beta, **kwargs)
        if traced:
            stage("0.recurrence_output", out[0][0])
        return out

    model_class.forward = model
    linear_class.forward = layer_forward(linear_class.forward)
    attention_class.forward = layer_forward(attention_class.forward)
    mixin._attn_mix, mixin._ffn_mix = attn_mix, ffn_mix
    gdn_class.forward, gdn_class._forward_input_proj = gdn, projection
    GDNAttnBackend._convolve_prefill = conv
    GDNKernelDispatcher.extend = extend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="pinned prompt list, or client JSON with --audit-trace")
    parser.add_argument("--port", type=int, default=32987)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--second-projection", action="store_true")
    mode.add_argument("--compare-only", action="store_true", help="trace mirrored solo/group, without substitutions")
    parser.add_argument("--audit-trace", type=Path, help="audit this saved worker JSONL instead of sending requests")
    args = parser.parse_args()
    plan = PLAN_COMPARE if args.compare_only else PLAN_WITH_PROJECTION if args.second_projection else None
    if args.audit_trace:
        trace = [json.loads(line) for line in args.audit_trace.read_text().splitlines()]
        result = audit(trace, json.loads(args.input.read_text()), required_plan=plan)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if not 1 <= args.port <= 65535:
        parser.error("use a valid loopback port")

    def send(data):
        req = Request(f"http://127.0.0.1:{args.port}/generate", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            return json.load(response)

    print(json.dumps(drive(read_workload(args.input), send, plan or PLAN), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
