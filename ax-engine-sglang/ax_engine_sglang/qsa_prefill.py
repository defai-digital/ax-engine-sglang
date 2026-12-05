"""Build expanded QSA indices for the bounded SM120 prefill shortcut."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_indices(positions, lengths, out, pos_stride, len_stride,
                     RATIO: tl.constexpr, TOPK: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    position = tl.load(positions + row * pos_stride)
    length = tl.load(lengths + row * len_stride)
    visible = position + 1
    # All complete blocks have ascending IDs. Upstream packs the query's
    # partial block after those IDs, even for a padded query beyond length.
    complete_groups = tl.maximum(tl.minimum(visible, length), 0) // RATIO
    full_tokens = tl.minimum(complete_groups * RATIO, TOPK)
    tail_start = visible // RATIO * RATIO
    tail = tail_start + (col - full_tokens)
    valid_tail = (col >= full_tokens) & (tail >= 0) & (tail < visible) & (tail < length)
    index = tl.where(col < full_tokens, col, tl.where(valid_tail, tail, -1))
    tl.store(out + row * WIDTH + col, index, mask=col < WIDTH)


def prefill_indices(positions, lengths, ratio, token_topk):
    if positions.ndim != 1 or lengths.shape != positions.shape or lengths.device != positions.device:
        raise ValueError("QSA prefill requires one position and length per query on the same device")
    rows = positions.numel()
    width = token_topk + ratio - 1
    output = torch.empty((rows, width), dtype=torch.int32, device=lengths.device)
    if rows:
        with torch.cuda.device(lengths.device):
            _prefill_indices[(rows,)](positions, lengths, output, positions.stride(0),
                                      lengths.stride(0), ratio, token_topk, width,
                                      triton.next_power_of_2(width), num_warps=8)
    return output
