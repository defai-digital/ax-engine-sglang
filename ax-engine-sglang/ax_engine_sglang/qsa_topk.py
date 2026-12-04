"""Stable QSA selection without the 128-KiB FilteredTopK shared-memory requirement.

This opt-in correctness fallback uses fixed tensor shapes, including during CUDA
graph replay. It returns selected blocks in logical order. Longer rows select
the highest scores with smaller relative indices winning ties.
"""


def stable_topk(logits, row_starts, row_ends, topk):
    import torch

    if logits.ndim != 2 or topk <= 0:
        raise ValueError("QSA selection needs a score matrix and positive topk")
    rows, columns = logits.shape
    if row_starts.numel() != rows or row_ends.numel() != rows:
        raise ValueError("QSA row bounds must match the score matrix")
    if not rows or not columns:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    # SGLang supplies valid [start, end) intervals within the matrix.
    starts = row_starts.to(device=logits.device, dtype=torch.long).reshape(rows, 1)
    ends = row_ends.to(device=logits.device, dtype=torch.long).reshape(rows, 1)
    lengths = ends - starts
    logical = torch.arange(topk, device=logits.device, dtype=torch.int32).reshape(1, topk)
    short = torch.where(logical < lengths, logical, -1)
    if columns <= topk:
        # Every valid block is selected. The native short-row path never reads its scores.
        return short
    relative = torch.arange(columns, device=logits.device).reshape(1, columns)
    absolute = starts + relative
    valid = relative < lengths
    scores = logits.gather(1, absolute.clamp(0, columns - 1))
    scores = torch.where(valid, scores, float("-inf"))
    # Valid columns precede padding, including when their scores are -inf.
    selected = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :topk]
    ordered = selected.sort(dim=1).values.to(torch.int32)
    return torch.where(lengths <= topk, short, ordered)
