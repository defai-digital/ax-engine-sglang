"""Batched DFlash2 lattice trees: one draft tree per request for rounds of 2..K requests (AX_BTREE).

The tree round (`fc1_branch64.verify_branch`) serves one request. This module holds the pieces a
batched tree round needs that do not depend on SGLang:

- `beam_tree_batched`: `tree_ops.beam_tree` with a leading request dimension and the lattice
  scoring (no path function), selecting the same nodes for every request;
- `tree_arrays`: parent -> ancestor matrix, depth, first child and next sibling per request, the
  arrays `ax_lattice.LatticeBuilder` derives for one request;
- `tree_mask_reference`: the verify mask SGLang's tree attention reads at bs > 1, the
  concatenation over requests of the row-major `N x (prefix_i + N)` blocks
  (prefix columns visible, tree columns from the ancestor matrix).

Selection depends only on each request's own lattice, so a request's tree is the one the batch-1
builder would draft for it.
"""
from __future__ import annotations

import logging

import torch

NEG = float("-inf")
logger = logging.getLogger(__name__)


def beam_tree_batched(c0, logc, nodes, lmax=99, chain_first=False, positions=None, with_rank=False,
                      *, need_spine=True):
    """c0 (B, M) anchor-row log-probs, logc (B, S-1, M, M) transition log-probs.

    Returns, per request, the N-1 selected nodes sorted by depth as in `tree_ops.beam_tree`:
    ss (B, N-1) depth, cand (B, N-1) candidate index at that depth, parent (B, N-1) index of the
    parent among the selected nodes (-1 = the anchor), flag (B, N-1) on the greedy spine
    (None when the caller needs only topology and scores)."""
    B, M = c0.shape
    S = logc.shape[1] + 1 if positions is None else positions
    W = max(nodes - 1, M)
    dev = c0.device
    big = 10000.0 if chain_first else 0.0
    ar_m = torch.arange(M, device=dev)
    pad = W - M
    sc = torch.cat((c0.float(), torch.full((B, pad), NEG, device=dev)), 1)
    cand = torch.cat((ar_m.expand(B, M), torch.zeros((B, pad), dtype=torch.long, device=dev)), 1)
    par = torch.full((B, W), -1, dtype=torch.long, device=dev)
    # A path takes at most S non-greedy edges. Without a tighter limit or a
    # spine bonus, topk's scores already are the next beam's running scores.
    track = need_spine or chain_first or lmax < S
    if track:
        top0 = ar_m[None, :] == c0.argmax(-1, keepdim=True)
        fl = torch.cat((top0, torch.zeros((B, pad), dtype=torch.bool, device=dev)), 1)
        lv = torch.cat(((~top0).long(), torch.full((B, pad), lmax + 1, dtype=torch.long, device=dev)), 1)
        key = torch.where((lv <= lmax) & (sc > NEG), sc + big * fl.float(), torch.full_like(sc, NEG))
        fls = [fl]
    else:
        key = torch.where(sc > NEG, sc, NEG)
    keys, pars, cands = [key], [par], [cand]
    for s in range(1, S):
        lc = logc[:, s - 1].float().gather(1, cand[:, :, None].expand(B, W, M))      # (B, W, M)
        sc_c = sc[:, :, None] + lc
        live = key[:, :, None] > NEG
        if track:
            is_top = ar_m[None, None, :] == lc.argmax(-1, keepdim=True)
            fl_c = fl[:, :, None] & is_top
            lv_c = lv[:, :, None] + (~is_top).long()
            key_c = torch.where((lv_c <= lmax) & live, sc_c + big * fl_c.float(), NEG)
        else:
            key_c = torch.where(live, sc_c, NEG)
        key, idx = key_c.reshape(B, -1).topk(W, dim=-1)
        if track:
            sc = sc_c.reshape(B, -1).gather(1, idx)
            fl = fl_c.reshape(B, -1).gather(1, idx)
            lv = lv_c.reshape(B, -1).gather(1, idx)
            fls.append(fl)
        else:
            sc = key
        par, cand = idx // M, idx % M
        keys.append(key)
        pars.append(par)
        cands.append(cand)
    K = torch.stack(keys, 1).reshape(B, -1)            # (B, S * W)
    Pb = torch.stack(pars, 1).reshape(B, -1)
    Cb = torch.stack(cands, 1).reshape(B, -1)
    _, gi = K.topk(nodes - 1, dim=-1)
    ss, bi = gi // W, gi % W
    order = torch.argsort(ss * W + torch.arange(nodes - 1, device=dev)[None, :], dim=-1)
    ss, bi = ss.gather(1, order), bi.gather(1, order)
    flat = ss * W + bi
    inv = torch.zeros((B, S * W), dtype=torch.long, device=dev)
    inv.scatter_(1, flat, torch.arange(1, nodes, device=dev).expand(B, -1).contiguous())
    pb = Pb.gather(1, flat)
    up = inv.gather(1, (ss - 1).clamp(min=0) * W + pb.clamp(min=0))
    parent = torch.where(ss == 0, torch.zeros_like(ss), up) - 1
    spine = torch.stack(fls, 1).reshape(B, -1).gather(1, flat) if need_spine else None
    if with_rank:
        # topk returns the selected nodes best first: `order` is each depth-sorted node's place in that
        # ranking. A path's score falls with depth, so the best R nodes are the tree a search for R
        # nodes selects (the beam keeps them: an ancestor never scores below its descendant). Equal
        # scores can order differently in the two searches; the adaptive node policy, which reads the
        # ranks, counts tokens over many rounds and does not need them exact.
        return ss, Cb.gather(1, flat), parent, spine, order
    return ss, Cb.gather(1, flat), parent, spine


def tree_arrays(parent_full, conv_width=4):
    """parent_full (B, N) with -1 at the anchor (node 0) and parents before children.

    Returns anc (B, N, N) float ancestor-or-self matrix, depth (B, N), nxt (B, N) first child,
    sib (B, N) next sibling (-1 when none), as `ax_lattice.LatticeBuilder.run` builds them, and cidx
    (B, N, conv_width), `tree_ops.tree_struct`'s convolution inputs per node (oldest first: column
    conv_width - 1 + a for the node's ancestor a, a smaller column for the request's conv state)."""
    B, N = parent_full.shape
    dev = parent_full.device
    u = torch.arange(N, device=dev)
    P = torch.zeros((B, N, N), device=dev)
    P[:, 1:, :].scatter_(2, parent_full[:, 1:, None].clamp(min=0), 1.0)
    eye = torch.eye(N, device=dev).expand(B, N, N)
    anc, pk = eye + P, P @ P
    for _ in range(max(0, (N - 1).bit_length() - 1)):
        anc = anc @ (eye + pk)
        pk = pk @ pk
    anc = (anc > 0.5).float()
    depth = anc.sum(-1).long() - 1
    cols, power = [], eye
    for r in range(conv_width):
        if r > 0:
            power = power @ P
        cols.append(torch.where(r <= depth, conv_width - 1 + power.argmax(-1), conv_width - 1 - (r - depth)))
    cidx = torch.stack(cols[::-1], -1)
    children = (parent_full[:, None, :] == u[None, :, None]) & (u[None, None, :] > 0)
    nxt = torch.where(children, u[None, None, :], N).min(-1).values
    sibling = (parent_full[:, :, None] == parent_full[:, None, :]) & (u[None, None, :] > u[None, :, None])
    sib = torch.where(sibling, u[None, None, :], N).min(-1).values
    return anc, depth, torch.where(nxt < N, nxt, -1), torch.where(sib < N, sib, -1), cidx


def can_fuse_search(cand_ids, c0, logc, anchors, nodes, chain_first, positions, lmax, capability):
    """Only the unpruned 15-position, top-16 lattice has a Thor kernel."""
    if (capability != (11, 0) or nodes not in (16, 32) or chain_first or positions is not None
            or lmax < 15 or cand_ids.ndim != 3):
        return False
    batch = cand_ids.shape[0]
    return (1 <= batch <= 8 and cand_ids.shape == (batch, 15, 16) and cand_ids.is_contiguous()
            and cand_ids.dtype in (torch.int32, torch.int64)
            and c0.shape == (batch, 16) and logc.shape == (batch, 14, 16, 16)
            and logc.stride()[-2:] == (16, 1) and c0.dtype == logc.dtype == torch.float32
            and anchors.shape == (batch,) and anchors.dtype == torch.long and anchors.is_contiguous()
            and cand_ids.device == anchors.device == logc.device == c0.device)


def _supported_search(cand_ids, c0, logc, anchors, nodes, chain_first, positions, lmax):
    if not cand_ids.is_cuda or torch.version.hip is not None:
        return False
    return can_fuse_search(cand_ids, c0, logc, anchors, nodes, chain_first, positions, lmax,
                           torch.cuda.get_device_capability(cand_ids.device))


def build_trees(cand_ids, c0, logc, anchors, nodes, chain_first=False, positions=None, lmax=99, with_rank=False,
                *, fused=False):
    """Draft trees for B requests: tokens (B, N) with the anchor at node 0, parent (B, N) with -1 at
    the anchor, and the arrays of `tree_arrays` (anc, depth, nxt, sib, cidx). cand_ids (B, S, M) are the
    lattice candidates. with_rank appends rank (B, N): each node's place among the selected nodes by
    score, 0 for the best, and -1 for the anchor."""
    if fused and _supported_search(cand_ids, c0, logc, anchors, nodes, chain_first, positions, lmax):
        from ax_engine_sglang import ax_btree_search
        with torch.cuda.device(cand_ids.device):
            return ax_btree_search.build_trees(cand_ids, c0, logc, anchors, nodes, with_rank)
    ss, cidx, parent, _, *rank = beam_tree_batched(c0, logc, nodes, lmax, chain_first, positions, with_rank,
                                                  need_spine=False)
    B = cand_ids.shape[0]
    M = cand_ids.shape[2]
    picked = cand_ids.reshape(B, -1).gather(1, ss * M + cidx)
    tokens = torch.cat((anchors.reshape(B, 1).to(picked.dtype), picked), 1)
    parent_full = torch.cat((torch.full((B, 1), -1, dtype=torch.long, device=parent.device), parent + 1), 1)
    if with_rank:
        rank_full = torch.cat((torch.full((B, 1), -1, dtype=torch.long, device=parent.device), rank[0]), 1)
        return (tokens, parent_full, *tree_arrays(parent_full), rank_full)
    return (tokens, parent_full, *tree_arrays(parent_full))


def warmup_search(cand, c0, logc, root, nodes, chain_first, *, lmax, with_rank=False):
    """Validate the opt-in kernel on live inputs once, outside graph capture."""
    args = cand, c0, logc, root, nodes, chain_first
    fused = _supported_search(*args, None, lmax)
    outputs = build_trees(*args, lmax=lmax, with_rank=with_rank, fused=fused)
    if fused:
        reference = build_trees(*args, lmax=lmax, with_rank=with_rank)
        if not all(x.dtype == y.dtype and torch.equal(x, y)
                   for x, y in zip(outputs, reference, strict=True)):
            logger.warning("ax_btree: fused warmup differed from PyTorch, disabling for this graph")
            fused = False
            outputs = reference
    logger.info("ax_btree: %s search for batch %d, %d nodes",
                "fused" if fused else "PyTorch", cand.shape[0], nodes)
    return outputs, fused


def tree_mask_reference(prefix, anc):
    """Concatenated row-major N x (prefix_i + N) masks; prefix (B,) host or device ints."""
    blocks = []
    for p, a in zip(prefix.tolist(), anc):
        n = a.shape[0]
        blocks.append(torch.cat((torch.ones((n, int(p)), dtype=torch.bool, device=a.device), a.bool()), 1).flatten())
    return torch.cat(blocks)


def _mask_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(Out, Anc, Prefix, Total, N: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(1)
        # At most eight requests. Compute the packed offset here instead
        # of launching separate length, cumsum and subtraction kernels.
        rows = tl.arange(0, 8)
        prev = tl.load(Prefix + rows, mask=rows < b, other=0).to(tl.int64)
        start = N * (tl.sum(prev, axis=0) + b * N)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        p = tl.load(Prefix + b).to(tl.int64)
        width = p + N
        inb = offs < N * width
        row = offs // width
        col = offs - row * width
        in_tree = col >= p
        a = tl.load(Anc + b * N * N + row * N + (col - p), mask=inb & in_tree, other=0.0)
        val = (~in_tree) | (a > 0.5)
        tl.store(Out + start + offs, val.to(tl.uint8), mask=inb & (start + offs < Total))

    return kernel


_KERNEL = None


def tree_mask(buffer, prefix, anc, bound_cpu):
    """GPU tree_mask_reference without a host read of the prefix lengths.

    prefix (B,) device lengths; bound_cpu (B,) host upper bounds of them, which size the launch
    and the buffer (uint8/bool, at least sum N * (bound_i + N) entries). Request b's block starts
    at N * sum_{j<b} (prefix_j + N), the offset SGLang's verify mask packer reads it from."""
    global _KERNEL
    import triton
    if _KERNEL is None:
        _KERNEL = _mask_kernel()
    B, N, _ = anc.shape
    if not 1 <= B <= 8 or prefix.shape != (B,) or bound_cpu.shape != (B,) or bound_cpu.device.type != "cpu":
        raise ValueError("ax_btree: expected one prefix and CPU bound per request, at most eight requests")
    lengths = bound_cpu.tolist()
    longest = N * (max(lengths) + N)
    total = N * (sum(lengths) + B * N)
    if buffer.numel() < total:
        raise RuntimeError(f"ax_btree: mask buffer of {buffer.numel()} entries, {total} needed")
    if total >= 2 ** 31:
        raise RuntimeError(f"ax_btree: mask of {total} entries exceeds the supported size")
    block = 1024
    _KERNEL[(triton.cdiv(longest, block), B)](
        buffer.view(torch.uint8), anc.contiguous().float(), prefix.contiguous(), total, N=N, BLOCK=block)
    return buffer[:total]


def lattice_logc_batched(lat, tail, temp=1.0, penalty=0.0, use_tail=True):
    """`ax_lattice.lattice_logc` per request: lat (B, S, K, K), tail (B, S) -> c0 (B, K), logc (B, S-1, K, K)."""
    from ax_engine_sglang.ax_lattice import tree_scores
    lp = tree_scores(lat, tail, temp, penalty, use_tail)
    return lp[:, 0, 0], lp[:, 1:]


class LatticeBuffers:
    """Keep the draft graph's output storage alive and validate it before tree replay."""

    def __init__(self, sampler, bs):
        self.sampler = sampler
        self.buffers = sampler.fc1_cand, sampler.fc1_lat, sampler.fc1_tail
        if any(buffer.shape[0] < bs for buffer in self.buffers):
            raise ValueError(f"ax_btree: sampler buffers have fewer than {bs} rows")
        self.owner = getattr(sampler, "_ax_lattice_buffers", None)
        if self.owner is not None and (
                len(self.owner) != len(self.buffers)
                or any(saved is not live for saved, live in zip(self.owner, self.buffers))):
            raise RuntimeError("ax_btree: sampler lattice attributes no longer point to the draft buffers")
        self.signatures = self._signatures()

    def _signatures(self):
        # In-place transpose_ and set_ can keep both data_ptr and shape.
        return tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in self.buffers)

    def check(self):
        s = self.sampler
        if (getattr(s, "_ax_lattice_buffers", None) is not self.owner
                or s.fc1_cand is not self.buffers[0] or s.fc1_lat is not self.buffers[1]
                or s.fc1_tail is not self.buffers[2] or self._signatures() != self.signatures):
            raise RuntimeError("ax_btree: sampler lattice buffers changed after CUDA graph capture; "
                               "rebuild the draft and tree graphs together")

    def check_sampler(self, sampler):
        if sampler is not self.sampler:
            raise RuntimeError("ax_btree: draft sampler changed after builder construction; "
                               "rebuild the draft and tree graphs together")


class BatchedLatticeBuilder:
    """`ax_lattice.LatticeBuilder` for `bs` requests: one CUDA graph over the first `bs` rows of the
    selector sampler's lattice buffers (written by this round's draft graph). The sampler buffers are
    read in place; only the root needs a private copy. Captured and non-captured builders reject a
    different sampler, and captured builders reject rebound or resized sampler storage."""

    def __init__(self, sampler, bs, nodes, chain_first=False, graph=True, with_rank=False):
        self.sampler, self.bs, self.nodes, self.chain_first = sampler, bs, nodes, chain_first
        self.with_rank, self.rank = with_rank, None
        from ax_engine_sglang.ax_lattice import tree_shape
        from ax_engine_sglang.config import get_config
        self.shape = tree_shape()
        self.fused_build = False
        self.graph = None
        self._bind()
        self.root = torch.zeros(bs, device=self.cand.device, dtype=torch.long)
        # Read-only, just like the stock DFlash verifier's cached retrieve_index.
        self.retrieve_index = torch.arange(bs * nodes, device=self.cand.device).view(bs, nodes)
        # The sampler owns these rows. Warm up on the live layout before
        # capture without mutating it or advancing the sampling RNG.
        self.run(check_search=graph and get_config().btree_fused_build)
        if graph:
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.run()

    def _bind(self):
        self.inputs = LatticeBuffers(self.sampler, self.bs)
        self.cand, self.lat, self.tail = (buffer[:self.bs] for buffer in self.inputs.buffers)

    def check_sampler(self, sampler):
        self.inputs.check_sampler(sampler)

    def run(self, *, check_search=False):
        temp, penalty, use_tail, lmax = self.shape
        c0, logc = lattice_logc_batched(self.lat, self.tail, temp, penalty, use_tail)
        args = self.cand, c0, logc, self.root, self.nodes, self.chain_first
        with_rank = getattr(self, "with_rank", False)
        if check_search:
            outputs, self.fused_build = warmup_search(*args, lmax=lmax, with_rank=with_rank)
        else:
            outputs = build_trees(*args, lmax=lmax, with_rank=with_rank,
                                  fused=getattr(self, "fused_build", False))
        self.tokens, self.parent, self.anc, self.depth, self.nxt, self.sib, self.cidx, *rank = outputs
        if rank:
            self.rank = rank[0]

    def __call__(self, root):
        if self.graph is None:
            self._bind()
        else:
            self.inputs.check()
        self.root.copy_(root.reshape(self.bs))
        if self.graph is None:
            self.run()
        else:
            self.graph.replay()
        return self.tokens, self.depth, self.parent, self.anc, self.nxt, self.sib


def mask_buffer(owner, entries, device):
    """Two alternating mask buffers per worker, so round k's mask is never rewritten by round k + 1
    while a consumer of round k may still run (as ax_fast.tree_mask)."""
    if not 0 < entries < 2 ** 31:
        raise RuntimeError(f"ax_btree: unsupported mask size {entries}")
    bufs = owner.__dict__.setdefault("_ax_btree_masks", [None, None])
    owner._ax_btree_slot = getattr(owner, "_ax_btree_slot", 0) ^ 1
    buf = bufs[owner._ax_btree_slot]
    if buf is None or buf.numel() < entries:
        # With a host upper bound only the live prefix is used. Initialize
        # spare capacity once so a graph copy never reads uninitialized bytes.
        buf = bufs[owner._ax_btree_slot] = torch.zeros(max(2 * entries, 1 << 20), dtype=torch.bool, device=device)
    return buf
