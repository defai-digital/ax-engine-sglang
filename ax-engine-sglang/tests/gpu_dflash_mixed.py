"""Exercise the pinned Qwen4 or Tendem selector without loading model weights.

Run in a fresh process on an idle Thor. Add --tendem on the 1.0.1 build.
SGLANG_PLUGINS=benchmark-no-plugins python ax-engine-sglang/tests/gpu_dflash_mixed.py
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch


def check_sampler_pool():
    """Check the day-0 host flags against the device mask through request slot reuse."""
    from sglang.srt.sampling.sampler_params import SamplerParamsPool
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams, TOP_K_ALL
    from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask

    pool = SamplerParamsPool(num_rows=8, device="cuda")

    def write(slot, top_k):
        params = (SamplingParams(temperature=0) if top_k == 1 else
                  SamplingParams(temperature=.8, top_k=top_k, top_p=.9 if top_k > 1 else 1.))
        pool.write([SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot), sampling_params=params)])

    def check(slots, expected):
        info = SamplingBatchInfo(vocab_size=248320)
        host = torch.tensor(slots)
        info.set_sampler_params(pool.gather(host.cuda(), host))
        mask = resolve_greedy_mask(bs=len(slots), sampling_info=info, device=info.top_ks.device)
        greedy = [k == 1 for k in expected]
        if (info.top_ks.tolist() != expected or mask.tolist() != greedy
                or info.is_any_greedy != any(greedy) or info.is_all_greedy != all(greedy)):
            raise AssertionError(f"inconsistent sampler state for {slots} and {expected}")

    write(3, 20)
    write(4, -1)
    check([3, 4], [20, TOP_K_ALL])
    write(7, 1)
    check([3, 4, 7], [20, TOP_K_ALL, 1])
    check([7, 3, 4], [1, 20, TOP_K_ALL])
    check([7, 3], [1, 20])
    # Keep the same gather keys while changing both host and device flags.
    write(3, 1)
    check([7, 3], [1, 1])
    write(7, -1)
    check([7, 3], [TOP_K_ALL, 1])
    write(3, 2)
    check([7, 3], [TOP_K_ALL, 2])
    check([7], [TOP_K_ALL])


def check_sampling_flags():
    """SGLang 1.0.1 gathers fresh facts in the current request slot order."""
    from sglang.srt.sampling.sampling_params import SamplingParams, TOP_K_ALL
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

    pool = SamplingParamsPool(num_rows=8, vocab_size=248320, device="cuda")

    def write(slot, top_k):
        params = (SamplingParams(temperature=0) if top_k == 1 else
                  SamplingParams(temperature=.8, top_k=top_k, top_p=.9 if top_k > 1 else 1.))
        pool.write([SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot), sampling_params=params,
                                    penalty_index=None, logit_bias_entries=None, filler_seed=None)])

    def check(slots, expected):
        host = torch.tensor(slots)
        info = pool.gather(host.cuda(), host)
        greedy = [k == 1 for k in expected]
        if (info.top_ks.tolist() != expected or (info.top_ks <= 1).tolist() != greedy
                or info.facts.any_greedy != any(greedy) or info.facts.all_greedy != all(greedy)):
            raise AssertionError(f"inconsistent sampler state for {slots} and {expected}")

    write(3, 20)
    write(4, -1)
    write(7, 1)
    check([3, 4, 7], [20, TOP_K_ALL, 1])
    check([7, 3], [1, 20])
    write(3, 1)
    check([7, 3], [1, 1])
    write(7, -1)
    check([7, 3], [TOP_K_ALL, 1])


def example(batch, width, *, mode, top_k, reverse, cutoff, day0):
    """Tied maxima, one-ULP differences, hard masks and interleaved request types."""
    device = "cuda"
    vocab = 248320
    rows = torch.arange(batch, device=device)
    sampled = rows % 4 == 3
    if mode != "mixed":
        sampled.fill_(mode == "sampling")
    starts = 111 + torch.arange(batch * width, device=device).reshape(batch, width)
    ids = starts[:, :, None] + torch.arange(16, device=device) * 15379
    ids[1] = ids[1].flip(-1)
    scores = torch.zeros((batch, width, 16), device=device)
    scores[:, :, :2] = 4.
    scores[2, :, 1] = 4.000000476837158
    logits = torch.full((batch, width, vocab), -20., device=device)
    if batch == 8:
        logits[4].fill_(float("-inf"))
        scores[4, :, 1:] = float("-inf")
        scores[5, :, 1] = 3.999999761581421
    scores[3::4, :, :6] = torch.tensor([3., 2.75, 2.5, 2., 1.75, 1.5], device=device)
    # Two equal maxima straddling a 1024-element boundary. On the
    # pinned stack, sparse radix top-k can return the higher index first.
    # Make the first proposal the lower ID to exercise acceptance and trim.
    generator = torch.Generator(device=device).manual_seed(42)
    logits[0, 0].normal_(generator=generator).clamp_(max=5.)
    ids[0, 0, :2] = torch.tensor([1023, 1024], device=device)
    scores[0, 0, :2] = 9.
    logits.scatter_(2, ids, scores)
    # More than k equal maxima, including one at the other end of the row.
    # A tie break among just the k retained candidates can miss the first maximum.
    logits[1, :, 13::5000] = 4.
    proposals = ids[:, :-1].contiguous()
    candidates = torch.cat((starts[:, :1], proposals[:, :, 0]), dim=1)
    candidates[2, 1:-1] = proposals[2, :-1, 1]
    probs = (proposals == candidates[:, 1:, None]).float()
    lens = (1 + rows % width).to(torch.int32)
    if reverse:
        candidates, proposals, probs, logits, sampled, lens = (
            t.flip(0) for t in (candidates, proposals, probs, logits, sampled, lens))
    from sglang.srt.sampling.sampling_params import TOP_K_ALL
    info = SimpleNamespace(
        temperatures=torch.where(sampled, .8, 1.).reshape(batch, 1), sampling_seed=None,
        top_ks=torch.where(sampled, top_k if top_k > 0 else TOP_K_ALL, 1).int(),
        top_ps=torch.where(sampled, .9 if top_k > 0 else 1., 1.),
        is_any_greedy=mode != "sampling", is_all_greedy=mode == "greedy",
        need_top_k_sampling=True, need_top_p_sampling=top_k > 0 and mode != "greedy", need_min_p_sampling=False,
    )
    if not day0:
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts

        info = SamplingBatchInfo(
            vocab_size=vocab, temperatures=info.temperatures, top_ks=info.top_ks, top_ps=info.top_ps,
            min_ps=torch.zeros_like(info.top_ps),
            facts=SamplingFacts.from_top_ks(
                int(info.top_ks.min()), int(info.top_ks.max()),
                need_top_p=info.need_top_p_sampling, need_min_p=False),
        )
    kwargs = dict(candidates=candidates, next_token_logits=logits.reshape(-1, vocab),
                  candidate_ids=proposals, q_rows=probs, sampling_info=info,
                  cutoff_verify_lens=lens if cutoff else None,
                  draft_input=SimpleNamespace(max_top_k=top_k if top_k > 0 else None, uniform_top_k_value=None))
    # Independent greedy oracle including first-index ties and cap trim.
    pred = logits.argmax(dim=-1)
    raw = (pred[:, :-1] == candidates[:, 1:]).int().cumprod(-1).sum(-1)
    length = torch.minimum(raw, lens - 1) if cutoff else raw
    return kwargs, sampled, (length.int(), pred[rows, length], (raw - length).int())


def graph_times(methods, replays=25):
    """Time only selector acceptance. Alternate call order after capture and warmup."""
    graphs = [torch.cuda.CUDAGraph() for _ in methods]
    for graph, fn in zip(graphs, methods):
        with torch.cuda.graph(graph):
            fn()
        graph.replay()
    samples = [[] for _ in graphs]
    for trial in range(12):
        for index in ([0, 1] if trial % 2 == 0 else [1, 0]):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[index].replay()
            end.record()
            end.synchronize()
            samples[index].append(round(start.elapsed_time(end) * 1000 / replays, 4))
    return {label: dict(median_us=median(times), samples_us=times)
            for label, times in zip(("native", "wrapped"), samples)}


def check(native, wrapped, batch, width, mode, top_k, reverse, cutoff, seeds, seeded=True, *, day0):
    from flashinfer.sampling import get_seed_and_offset
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy

    kwargs, sampling, oracle = example(batch, width, mode=mode, top_k=top_k,
                                       reverse=reverse, cutoff=cutoff, day0=day0)
    logits = kwargs["next_token_logits"]
    original_logits = logits.clone()
    greedy = AcceptGreedy.execute(
        candidates=kwargs["candidates"], target_logits=None, target_predict=logits.argmax(-1),
        verify_num_draft_tokens=width, cutoff_verify_lens=kwargs["cutoff_verify_lens"],
    )
    if len(greedy) != 3 or any(not torch.equal(a, b) for a, b in zip(greedy, oracle)):
        raise AssertionError("independent oracle disagrees with greedy acceptance")
    generator = torch.cuda.default_generators[torch.cuda.current_device()]
    # Use independent input storage and dense proposal buffers in both
    # comparisons and graph replays. Each worker reuses its own buffers.
    other, _, _ = example(batch, width, mode=mode, top_k=top_k, reverse=reverse, cutoff=cutoff, day0=day0)
    if seeded:
        # Deterministic serving sets this field on every launch. It selects a
        # different top-p adjustment from the unseeded fast path.
        for request in (kwargs, other):
            info = request["sampling_info"]
            seeds_by_row = torch.arange(batch, device="cuda") + 42
            if day0:
                info.sampling_seed = seeds_by_row
            else:
                info.sampling_seeds = seeds_by_row
    workers = [SimpleNamespace(_draft_probs_buf=None, _block_verification=day0) for _ in range(2)]
    methods = [lambda: native(workers[0], **kwargs), lambda: wrapped(workers[1], **other)]
    for fn in methods:
        fn()
    torch.cuda.synchronize()
    errors, native_differences = [], []
    tokens = []
    for seed in range(seeds):
        # Native acceptance reuses its working buffers. Clone before invoking the other path.
        generator.manual_seed(seed)
        control = tuple(t.clone() for t in methods[0]())
        state = generator.get_state()
        offset = get_seed_and_offset(7, generator=generator)
        draws = torch.rand((batch, width), device="cuda")
        generator.manual_seed(seed)
        result = methods[1]()
        if not torch.equal(state, generator.get_state()) or offset != get_seed_and_offset(7, generator=generator):
            raise AssertionError(f"changed Philox state at seed {seed}")
        if len(control) != len(result) or len(result) != 3:
            raise AssertionError("unexpected return arity")
        changed = [(draws != torch.rand_like(draws)).any()]
        for actual, expected, ref in zip(result, oracle, control):
            if actual.shape != ref.shape or actual.device != ref.device or actual.dtype != ref.dtype:
                raise AssertionError("return contract changed")
            target = torch.where(sampling, ref, expected) if mode == "mixed" else ref
            changed.append((actual != target).any())
        errors.append(torch.stack(changed))
        if mode == "mixed":
            different = (control[0] != oracle[0]) | (control[1] != oracle[1]) | (control[2] != oracle[2])
            native_differences.append((different & ~sampling).sum())
            # With a nonzero accepted length the first generated token is the first proposal.
            first = kwargs["candidates"][:, 1]
            tokens.append(torch.stack([torch.where(x[0] > 0, first, x[1]) for x in (control, result)]))

    counts = torch.stack(errors).sum(0).tolist()
    if any(counts) or any(w._draft_probs_buf.count_nonzero().item() for w in workers):
        raise AssertionError(f"uniform, length, bonus and trim errors {counts}, or leaked proposal mass")
    summary = dict(batch=batch, width=width, mode=mode, top_k=top_k, reverse=reverse,
                   cutoff=cutoff, seeded=seeded, seeds=seeds, errors=counts)
    if tokens:
        summary["native_greedy_differences"] = torch.stack(native_differences).sum().item()
        sampled = torch.stack(tokens)[:, :, sampling]
        if not torch.equal(sampled[:, 0], sampled[:, 1]):
            raise AssertionError("sampled first tokens changed")
        hist = Counter(sampled[:, 0].flatten().tolist())
        if seeds >= 100 and len(hist) <= batch // 4:
            raise AssertionError("sampling control has no diversity")
        summary["sampled_first_token_counts"] = dict(hist)
    if mode == "mixed" and top_k == 20 and not reverse and not cutoff:
        summary["graph"] = graph_times(methods)
    if (not torch.equal(logits, original_logits) or not torch.equal(other["next_token_logits"], original_logits)
            or any(w._draft_probs_buf.count_nonzero().item() for w in workers)):
        raise AssertionError("selector contaminated processed logits or proposal buffer")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tendem", action="store_true", help="test the native width-eight replay chain on 1.0.1")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    from ax_engine_sglang.ax_dflash_mixed import wrap_selector
    from ax_engine_sglang.compat import check_sglang
    from ax_engine_sglang.config import PluginConfig
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    version = check_sglang(PluginConfig(allow_untested_sglang=not args.tendem, dflash_mixed_greedy=True,
                                        gdn_chain_replay=args.tendem))
    if torch.cuda.get_device_capability() != (11, 0):
        raise RuntimeError("Run this selector check on SM110")
    publish(ServerArgs(model_path="dummy", enable_deterministic_inference=True, device="cuda"), role="scheduler")
    native = DFlashWorkerV2._selector_sampling_accept
    wrapped = wrap_selector(native, day0=not args.tendem)
    rows = []
    controls = min(args.seeds, 100)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if args.tendem:
            check_sampling_flags()
        else:
            check_sampler_pool()
        for batch in (4, 8):
            for width in ((8,) if args.tendem else (4, 8)):
                for sample in [("mixed", 20, False, False, args.seeds), ("mixed", 20, True, True, args.seeds),
                               ("mixed", 2, True, False, controls), ("mixed", 2, False, False, controls),
                               ("greedy", 2, False, False, controls),
                               ("mixed", -1, True, False, controls), ("greedy", 2, True, True, controls),
                               ("mixed", 20, True, False, controls, False),
                               ("sampling", 20, False, True, controls)]:
                    rows.append(check(native, wrapped, batch, width, *sample, day0=not args.tendem))
                    print(batch, width, *sample, "OK", flush=True)
    torch.cuda.synchronize()
    differences = sum(r.get("native_greedy_differences", 0) for r in rows)
    if args.output:
        args.output.write_text(json.dumps(dict(sglang=version, sampler_pool_checked=not args.tendem,
                                               sampling_flags_checked=args.tendem, block_verification=not args.tendem,
                                               native_greedy_differences=differences, rows=rows), indent=2) + "\n")
    for top_k in (-1, 2, 20):
        if args.seeds >= 100 and not any(row.get("native_greedy_differences", 0) for row in rows
                                         if row["top_k"] == top_k and row["seeded"]):
            raise AssertionError(f"native control did not reproduce a greedy tie divergence at top_k={top_k}")


if __name__ == "__main__":
    main()
