"""GPU check (not part of the CPU suite): ax_btree_kernels against the one-request fused kernels.

    PYTHONPATH=ax-engine-sglang:ax-engine-sglang/ax_engine_sglang \
        AX_LATTICE=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1 FC1_TREE_N=16 FC1_DRAFT_BLOCK=16 AX_BTREE=4 \
        python ax-engine-sglang/tests/gpu_btree_kernels.py

FC1_TREE_N sets the tree size (16 by default, 32 for the wider batched trees).
Compare convolution output and windows with independently gathered inputs. Each batched
GDN result, its saved keys/values/gains and its snapshots must match the one-request kernels.
A padded row (slot -1) must not modify any state slot or convolution window.
"""
import os

import torch
import triton
import triton.language as tl

import ax_btree
import ax_btree_kernels as TKB
import fc1_fused
import tree_kernels as TK
from ax_engine_sglang.ax_gdn_verify_tiles import tree_conv_tile, tree_gdn_launch

torch.manual_seed(0)
dev = "cuda"
B, N, Hk, Hv, Dk, Dv = 3, int(os.environ.get("FC1_TREE_N", "16")), 16, 48, 128, 128
C = 2 * Hk * Dk + Hv * Dv
SLOTS, LAYERS = 9, 2
failures = []


def check(name, got, want):
    if not torch.equal(got, want):
        diff = (got.float() - want.float()).abs().max().item()
        failures.append(f"{name}: max abs diff {diff}")
    print(f"{name}: {'ok' if torch.equal(got, want) else 'DIFFERENT'}")


def random_parents(batch, nodes):
    rows = []
    for _ in range(batch):
        parent = [-1] + [int(torch.randint(0, i, (1,))) for i in range(1, nodes)]
        rows.append(parent)
    return torch.tensor(rows, device=dev)


@triton.jit
def _reference_conv(Samples, Weight, Bias, Y, CHANNELS: tl.constexpr, HAS_BIAS: tl.constexpr):
    # Inputs are already gathered. Use the same FP32 accumulation and SiLU
    # as the original kernel so the BF16 result can be compared bit for bit.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    c = i % CHANNELS
    acc = tl.full((128,), 0, tl.float32)
    for j in tl.static_range(4):
        value = tl.load(Samples + i * 4 + j).to(tl.float32)
        weight = tl.load(Weight + c * 4 + j).to(tl.float32)
        acc += value * weight
    if HAS_BIAS:
        acc += tl.load(Bias + c).to(tl.float32)
    tl.store(Y + i, acc / (1 + tl.exp(-acc)))


def conv_reference(state, x, indices, weight, bias):
    samples = torch.cat((state, x), 1)[:, indices.long()].transpose(0, 1).contiguous()
    out = torch.empty(N, C, device=dev, dtype=x.dtype)
    assert out.numel() % 128 == 0
    _reference_conv[out.numel() // 128,](samples, weight.contiguous(), None if bias is None else bias.contiguous(),
                                          out, C, bias is not None)
    return out, samples[:, :, 1:]


anc, depth, nxt, sib, cidx = ax_btree.tree_arrays(random_parents(B, N))
slots = torch.tensor([5, 2, 7], device=dev, dtype=torch.int32)
inter = torch.tensor([1, 0, 3], device=dev, dtype=torch.int32)

# convolution
conv_state = torch.randn(SLOTS, C, 3, device=dev, dtype=torch.bfloat16)
x = torch.randn(B, C, N, device=dev, dtype=torch.bfloat16)
weight = torch.randn(C, 4, device=dev, dtype=torch.bfloat16)
bias = torch.randn(C, device=dev, dtype=torch.bfloat16)
window_b = torch.zeros(SLOTS, N, C, 3, device=dev, dtype=torch.bfloat16)
window_1 = torch.zeros_like(window_b)
out_b = TKB.tree_conv(x, conv_state, weight, bias, cidx.int().contiguous(), slots, inter, window_b)
for b in range(B):
    want, history = conv_reference(conv_state[slots[b]], x[b], cidx[b], weight, bias)
    window_1[inter[b]] = history
    check(f"conv out request {b}", out_b[b].view(torch.uint8), want.view(torch.uint8))
check("conv windows", window_b.view(torch.uint8), window_1.view(torch.uint8))


def check_conv_slots():
    # Leave a sentinel before the logical pool and padding around every
    # three-value window. Use the projection's 16384-element row pitch.
    pool = torch.randn(SLOTS + 1, C, 5, device=dev, dtype=x.dtype)
    state = pool[1:, :, 1:4]
    rows = torch.randn(B, N, 16384, device=dev, dtype=x.dtype)[:, :, :C].transpose(1, 2)
    weights = weight.T.contiguous().T
    indices = cidx.int().repeat_interleave(2, dim=-1)[..., ::2]
    strided_bias = bias.repeat_interleave(2)[::2]
    for src, dst in ((-1, 1), (1, -1), (-1, -1), (0, 1)):
        sources = torch.tensor([src, 2, 4], device=dev, dtype=slots.dtype).repeat_interleave(2)[::2]
        targets = torch.tensor([dst, 0, 3], device=dev, dtype=slots.dtype).repeat_interleave(2)[::2]
        for batch in (1, B):
            actual = torch.full((SLOTS + 1, N, C, 5), -123, device=dev, dtype=x.dtype)
            expected = actual.clone()
            idx = indices[0] if batch == 1 else indices
            offset = strided_bias if batch == 1 else None
            y = TKB.tree_conv(rows[:batch], state, weights, offset, idx, sources[:batch], targets[:batch],
                              actual[1:, :, :, 1:4])
            for i in range(batch):
                source, target = int(sources[i]), int(targets[i])
                want, hist = conv_reference(state[max(source, 0)], rows[i], indices[i], weights, offset)
                check(f"conv input {src=} {dst=} {batch=} {i=}", y[i].view(torch.uint8), want.view(torch.uint8))
                if source >= 0 and target >= 0:
                    expected[1 + target, :, :, 1:4] = hist
            check(f"conv slots {src=} {dst=} {batch=}", actual.view(torch.uint8), expected.view(torch.uint8))
            if torch.cuda.get_device_capability() == (11, 0) and N in (16, 32):
                # Exercise grouped nodes even on the strided cases that default to one.
                actual.fill_(-123)
                grouped = TKB.tree_conv(rows[:batch], state, weights, offset, idx, sources[:batch], targets[:batch],
                                        actual[1:, :, :, 1:4], node_tile=4)
                check(f"grouped output {src=} {dst=} {batch=}", grouped.view(torch.uint8), y.view(torch.uint8))
                check(f"grouped history {src=} {dst=} {batch=}", actual.view(torch.uint8), expected.view(torch.uint8))

    if torch.cuda.get_device_capability() == (11, 0) and N in (16, 32):
        for batch in (1, B):
            tile = tree_conv_tile((11, 0), rows[:batch], conv_state, weight, None, window_b, torch)
            assert tile == 4
            idx = cidx[0].int() if batch == 1 else cidx.int()
            plain = torch.zeros_like(window_b)
            wide = torch.zeros_like(window_b)
            args = (rows[:batch], conv_state, weight, None, idx, slots[:batch], inter[:batch])
            reference = TKB.tree_conv(*args, plain)
            grouped = TKB.tree_conv(*args, wide, node_tile=tile)
            check(f"serving projection output {batch=}", grouped.view(torch.uint8), reference.view(torch.uint8))
            check(f"serving projection history {batch=}", wide.view(torch.uint8), plain.view(torch.uint8))


check_conv_slots()

# GDN tree verify
y = out_b.reshape(B * N, C)
aa = torch.randn(B * N, Hv, device=dev, dtype=torch.bfloat16)
bb = torch.randn(B * N, Hv, device=dev, dtype=torch.bfloat16)
A_log = torch.randn(Hv, device=dev)
dt_bias = torch.randn(Hv, device=dev)
neg = -A_log.float().exp()
pool = torch.randn(SLOTS, Hv, Dv, Dk, device=dev) * 0.1
state = pool[0].transpose(-1, -2)
kb = torch.empty(B * Hv, N, Dk, device=dev)
vb = torch.empty(B * Hv, N, Dv, device=dev)
gb = torch.empty(B * Hv, N, device=dev)
o_b = TKB.tree_gdn(y, aa, bb, A_log, dt_bias, state, anc, B, Hk, Hv, Dk, Dv, aux=(kb, vb, gb), neg_exp_A=neg,
                   state_indices=slots, state_slot_stride=pool.stride(0))


def check_finish(name, kernel, args, rows, indices, ref):
    q = rows[:, :Hk * Dk].view(1, -1, Hk, Dk)
    v = rows[:, 2 * Hk * Dk:].view(1, -1, Hv, Dv)
    for inverse in (False, True):
        launch = tree_gdn_launch(torch.cuda.get_device_capability(), N, q, v, pool, torch,
                                 finish=True, inverse=inverse)
        if not launch:
            return
        assert launch.get("direct_rows", False) == inverse
        aux = tuple(torch.empty_like(x) for x in ref[1:])
        out = kernel(*args, aux=aux, neg_exp_A=neg, state_indices=indices,
                     state_slot_stride=pool.stride(0), **launch)
        for field, got, want in zip(("out", "keys", "values", "gains"), (out, *aux), ref):
            check(f"{name} {inverse=} {field} bits", got.view(torch.uint8), want.view(torch.uint8))


check_finish("batched finish", TKB.tree_gdn, (y, aa, bb, A_log, dt_bias, state, anc, B, Hk, Hv, Dk, Dv),
             y, slots, (o_b, kb, vb, gb))
if N == 32 and torch.cuda.get_device_capability() == (11, 0):
    # The wider tile starts at four rows. Repeat the existing rows with the
    # same noncontiguous slot IDs so every output has an eight-warp reference.
    y6 = y.repeat(2, 1)
    args6 = (y6, aa.repeat(2, 1), bb.repeat(2, 1), A_log, dt_bias, state, anc.repeat(2, 1, 1),
             B * 2, Hk, Hv, Dk, Dv)
    check_finish("wide finish", TKB.tree_gdn, args6, y6, slots.repeat(2),
                 (o_b.repeat(2, 1, 1), kb.repeat(2, 1, 1), vb.repeat(2, 1, 1), gb.repeat(2, 1)))
for b in range(B):
    k1 = torch.empty(Hv, N, Dk, device=dev)
    v1 = torch.empty(Hv, N, Dv, device=dev)
    g1 = torch.empty(Hv, N, device=dev)
    rows = slice(b * N, (b + 1) * N)
    o_1 = TK.tree_gdn_split(y[rows], aa[rows], bb[rows], A_log, dt_bias, state, anc[b], Hk, Hv, Dk, Dv,
                            aux=(k1, v1, g1), neg_exp_A=neg, state_indices=slots[b:b + 1],
                            state_slot_stride=pool.stride(0))
    check(f"gdn out request {b}", o_b[rows], o_1)
    check(f"gdn keys request {b}", kb[b * Hv:(b + 1) * Hv], k1)
    check(f"gdn values request {b}", vb[b * Hv:(b + 1) * Hv], v1)
    check(f"gdn gains request {b}", gb[b * Hv:(b + 1) * Hv], g1)
    check_finish(f"single finish request {b}", TK.tree_gdn_split,
                 (y[rows], aa[rows], bb[rows], A_log, dt_bias, state, anc[b], Hk, Hv, Dk, Dv),
                 y[rows], slots[b:b + 1], (o_1, k1, v1, g1))

# commit snapshots (capacity 4 > B: the batched aux arrays keep unused request rows)
KM = 4
keys = torch.randn(LAYERS, KM, Hv, N, 128, device=dev)
values = torch.randn_like(keys)
gains = torch.randn(LAYERS, KM, Hv, N, device=dev) * 0.1
anc_cap = torch.eye(N, device=dev).repeat(KM, 1, 1)
anc_cap[:B] = anc
temporal = torch.randn(LAYERS, SLOTS, Hv, 128, 128, device=dev) * 0.1
steps = 8 if N == 16 else 16
accept = torch.full((B, steps), -1, device=dev, dtype=torch.long)
ends = torch.empty(B, device=dev, dtype=torch.long)
for b in range(B):   # a root path: node 0, then children down to some depth
    path, node = [0], 0
    while len(path) < steps:
        kids = [c for c in range(N) if c > 0 and int(anc[b, c, node]) == 1 and int(depth[b, c]) == len(path)]
        if not kids:
            break
        node = kids[0]
        path.append(node)
    path = path[:1 + b * 2] if b < B - 1 else path
    accept[b, :len(path)] = torch.tensor(path, device=dev) + b * N
    ends[b] = path[-1]
out_b = torch.zeros(LAYERS, SLOTS, N, Hv, 128, 128, device=dev)
out_1 = torch.zeros_like(out_b)
padded = torch.tensor([5, -1, 7], device=dev, dtype=torch.int32)
TKB.snapshots(temporal, keys, values, gains, anc_cap, accept, ends, padded, inter, out_b, Hv, N)
for b in (0, 2):
    local = torch.where(accept[b:b + 1] >= 0, accept[b:b + 1] - b * N, -1).contiguous()
    fc1_fused.snapshots[LAYERS * Hv, 4, 4](temporal, keys[:, b].contiguous(), values[:, b].contiguous(),
                                           gains[:, b].contiguous(), anc[b].contiguous(), local, ends[b:b + 1],
                                           padded[b:b + 1], inter[b:b + 1], out_1, N, steps, *temporal.stride(),
                                           *out_1.stride(), GH=Hv, num_warps=4)
check("snapshot bits (request 1 padded)", out_b.view(torch.uint8), out_1.view(torch.uint8))

# Leave one real slot before each view so even a broken negative-index
# guard writes inside the allocation. The leading slot is also a sentinel.
for source, destination in ((-1, 1), (1, -1)):
    sentinel = temporal.clone()
    state_view = sentinel[:, 1:]
    sources = torch.tensor([source], device=dev, dtype=torch.int32)
    destinations = torch.tensor([destination], device=dev, dtype=torch.int32)
    fc1_fused.snapshots[LAYERS * Hv, 4, 4](
        state_view, keys[:, 0].contiguous(), values[:, 0].contiguous(), gains[:, 0].contiguous(),
        anc[0], accept[:1], ends[:1], sources, destinations, state_view, N, steps, *state_view.stride(),
        *state_view.stride()[:2], 0, *state_view.stride()[2:], GH=Hv, num_warps=4)
    check(f"invalid single slot {source} to {destination}", sentinel.view(torch.uint8), temporal.view(torch.uint8))

# AX_SSM_POSITIONS: the accepted state written in place into the slot's persistent state (node stride 0)
capped = temporal.clone()
TKB.snapshots(capped, keys, values, gains, anc_cap, accept, ends, padded, padded,
              capped.unsqueeze(2).expand(LAYERS, SLOTS, N, Hv, 128, 128), Hv, N)
expected = temporal.clone()
for b in (0, 2):
    expected[:, int(padded[b])] = out_b[:, int(inter[b]), int(ends[b])]
check("snapshot bits in place (AX_SSM_POSITIONS, request 1 padded)", capped.view(torch.uint8),
      expected.view(torch.uint8))

# Radix-cache checkpoint under AX_SSM_POSITIONS (fc1_fused.track_checkpoint): the state at a node on the
# accepted path goes to the request's track slot, from the slot's state before the accepted state is
# written in place. Request 0 crosses a checkpoint at its second accepted node (or its only one),
# request 1 is padded, request 2 crosses none.
track = torch.tensor([int(accept[0, min(1, int((accept[0] >= 0).sum()) - 1)]), 0, -1], device=dev)
track_slots = torch.tensor([1, 3, 4], device=dev, dtype=torch.int64)
out_t = torch.zeros_like(out_b)
TKB.snapshots(temporal, keys, values, gains, anc_cap, accept, track, padded, inter, out_t, Hv, N)
tracked = temporal.clone()
view = tracked.unsqueeze(2).expand(LAYERS, SLOTS, N, Hv, 128, 128)
TKB.snapshots(tracked, keys, values, gains, anc_cap, accept, track, padded, track_slots, view, Hv, N)
TKB.snapshots(tracked, keys, values, gains, anc_cap, accept, ends, padded, padded, view, Hv, N)
expected[:, 1] = out_t[:, int(inter[0]), int(track[0])]
check("checkpoint to the track slot, then the accepted state in place", tracked.view(torch.uint8),
      expected.view(torch.uint8))
if torch.equal(expected[:, 1], expected[:, int(padded[0])]) and int(track[0]) != int(ends[0]):
    failures.append("the checkpoint case does not tell the tracked node from the accepted one")

no_track = temporal.clone()
track_slots[0] = -1
TKB.snapshots(no_track[:, 1:], keys, values, gains, anc_cap, accept, track, padded, track_slots,
              no_track[:, 1:].unsqueeze(2).expand_as(view[:, 1:]), Hv, N)
check("negative destination, padded source and missing endpoint", no_track.view(torch.uint8),
      temporal.view(torch.uint8))

if torch.cuda.get_device_capability() == (11, 0):
    # Compare the whole allocation, including untouched layers and slots. The
    # checkpoint write keeps the small tile before the wider in-place update.
    track_slots[0] = 1
    wide = temporal.clone()
    target = wide.unsqueeze(2).expand_as(view)
    TKB.snapshots(wide, keys, values, gains, anc_cap, accept, track, padded, track_slots, target, Hv, N)
    TKB.snapshots(wide, keys, values, gains, anc_cap, accept, ends, padded, padded, target, Hv, N, value_tile=128)
    check("wide snapshot after a checkpoint", wide.view(torch.uint8), tracked.view(torch.uint8))

    for width in (1, 8, 15, 16):
        positions = torch.arange(width, dtype=torch.int32, device=dev)
        path = (positions[None, :] + N * torch.arange(B, device=dev, dtype=torch.int32)[:, None])
        if width > 2:
            path[2, 1] = -1
        last = torch.full((B,), width - 1, device=dev, dtype=torch.int32)
        triangle = torch.ones_like(anc_cap).tril_()
        narrow = temporal.clone()
        wide = temporal.clone()
        for state, tile in ((narrow, 32), (wide, 128)):
            TKB.snapshots(state, keys, values, gains, triangle, path, last, padded, padded,
                          state.unsqueeze(2).expand_as(view), Hv, N, value_tile=tile)
        check(f"batched snapshot width {width}", wide.view(torch.uint8), narrow.view(torch.uint8))
        single = temporal.clone()
        fc1_fused.snapshots[TKB.snapshot_grid(LAYERS * Hv, 1, 128)](
            single, keys[:, 0].contiguous(), values[:, 0].contiguous(), gains[:, 0].contiguous(),
            triangle[0], path[:1], last[:1], padded[:1], padded[:1], single, N, width, *single.stride(),
            *single.stride()[:2], 0, *single.stride()[2:], GH=Hv, BV=128, num_warps=4)
        index = int(padded[0])
        check(f"single snapshot width {width}", single[:, index].view(torch.uint8), narrow[:, index].view(torch.uint8))

print("FAILED: " + "; ".join(failures) if failures else "all batched kernels match the one-request kernels")
raise SystemExit(1 if failures else 0)
