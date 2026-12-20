"""SM110 DFlash2 beam expansion and tree metadata for 16 candidates at 15 positions.

Keep PyTorch's two top-k selections and their tie order. Each beam edge packs
the parent beam slot and the candidate as parent * 16 + candidate. Only the
selected edges need to be unpacked to construct the verification tree.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(scores, edges, transitions, out, batch_stride, W: tl.constexpr):
    b = tl.program_id(0)
    col = tl.arange(0, 256 if W == 16 else 512)
    row = col // 16
    valid = row < W
    score = tl.load(scores + b * W + row, mask=valid, other=-float("inf"))
    edge = tl.load(edges + b * W + row, mask=valid, other=0).to(tl.int32)
    # A step view can be sliced or broadcast over the batch.
    base = transitions + b.to(tl.int64) * batch_stride
    step = tl.load(base + (edge % 16) * 16 + col % 16, mask=valid, other=0.0)
    total = tl.where(score > -float("inf"), score + step, -float("inf"))
    tl.store(out + b * W * 16 + col, total, mask=valid)


@triton.jit
def _tree(best, edges, cand, root, tokens, parents, ancestors, depths, children, siblings, conv, ranks,
          W: tl.constexpr, N: tl.constexpr, S: tl.constexpr, STEPS: tl.constexpr):
    b = tl.program_id(0)
    u = tl.arange(0, N)
    # Sort by depth then top-k rank. Reserve slot zero for the anchor.
    pos = tl.load(best + b * (N - 1) + u - 1, mask=u > 0, other=0).to(tl.int32)
    by_depth = tl.sort(tl.where(u > 0, (pos // W + 1) * N + u, 0))
    order = by_depth % N
    flat = tl.gather(pos, order, axis=0)
    level = flat // W
    edge = tl.load(edges + b * (S * W) + flat).to(tl.int32)
    token = tl.load(cand + b * (S * 16) + level * 16 + edge % 16)
    token = tl.where(u == 0, tl.load(root + b).to(token.dtype), token)

    # A missing predecessor maps to the anchor, like beam_tree_batched's
    # zero-initialized inverse map. The anchor points to itself for walks.
    prev = (level - 1) * W + edge // 16
    match = (flat[None, :] == prev[:, None]) & (u[None, :] > 0)
    parent = tl.sum(tl.where(match, u[None, :], 0), axis=1)
    p = tl.where(u == 0, -1, parent)
    child = (p[None, :] == u[:, None]) & (u[None, :] > 0)
    sibling = (p[None, :] == p[:, None]) & (u[None, :] > u[:, None])
    nxt = tl.min(tl.where(child, u[None, :], N), axis=1)
    sib = tl.min(tl.where(sibling, u[None, :], N), axis=1)

    # Each node's ancestor set fits in one word. Each doubling step adds
    # the next 1, 2, 4, ... ancestors and skips that many parents.
    bit = tl.full((N,), 1, tl.uint32) << u.to(tl.uint32)
    bits = bit
    jump = parent
    for _ in tl.static_range(STEPS):
        bits = bits | tl.gather(bits, jump, axis=0)
        jump = tl.gather(jump, jump, axis=0)
    anc = (bits[:, None] & bit[None, :]) != 0
    depth = tl.sum(anc.to(tl.int32), axis=1) - 1
    ptr = b * N + u
    tl.store(tokens + ptr, token)
    tl.store(parents + ptr, p)
    tl.store(ancestors + ptr[:, None] * N + u[None, :], anc.to(tl.float32))
    tl.store(depths + ptr, depth)
    tl.store(children + ptr, tl.where(nxt < N, nxt, -1))
    tl.store(siblings + ptr, tl.where(sib < N, sib, -1))
    if ranks is not None:
        tl.store(ranks + ptr, order - 1)
    # Convolution columns 0..2 are prior state. Nodes start at column 3.
    node = u
    for r in tl.static_range(4):
        tl.store(conv + ptr * 4 + 3 - r, tl.where(depth >= r, 3 + node, 3 - r + depth))
        node = tl.gather(parent, node, axis=0)


def build_trees(cand_ids, c0, logc, anchors, nodes, with_rank=False):
    """Unconstrained beam search for the layouts checked by the batched builder."""
    batch, positions, k = cand_ids.shape
    width = max(nodes - 1, k)
    dev = cand_ids.device
    pad = width - k
    scores = torch.cat((c0, c0.new_full((batch, pad), -float("inf"))), 1)
    scores = torch.where(scores > -float("inf"), scores, -float("inf"))
    # Masked rows can still be returned by topk when all scores are -inf.
    # The reference assigns candidate zero to the padding of the first beam.
    edge = torch.cat((torch.arange(k, device=dev).expand(batch, k),
                      torch.zeros((batch, pad), device=dev, dtype=torch.long)), 1)
    work = scores.new_empty((batch, width * k))
    keys, edges = [scores], [edge]
    for step in range(positions - 1):
        _expand[(batch,)](scores, edge, logc[:, step], work, logc.stride(0), width)
        scores, edge = work.topk(width, dim=-1)
        keys.append(scores)
        edges.append(edge)
    best = torch.stack(keys, 1).view(batch, -1).topk(nodes - 1, dim=-1).indices
    links = torch.stack(edges, 1)
    tokens = cand_ids.new_empty((batch, nodes))
    parent = links.new_empty((batch, nodes))
    anc = scores.new_empty((batch, nodes, nodes))
    depth, nxt, sib = (torch.empty_like(parent) for _ in range(3))
    cidx = links.new_empty((batch, nodes, 4))
    rank = torch.empty_like(parent) if with_rank else None
    result = (tokens, parent, anc, depth, nxt, sib, cidx)
    _tree[(batch,)](best, links, cand_ids, anchors, *result, rank, width, nodes, positions,
                    (nodes - 1).bit_length(), num_warps=1)
    return result + ((rank,) if with_rank else ())
