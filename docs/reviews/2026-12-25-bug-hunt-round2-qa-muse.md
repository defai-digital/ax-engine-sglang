**Finding 1**

1. **Severity: High — `branch_pages` emits negative draft lengths when a prefix is shorter than the draft window.**

2. References:
   - [ax_verify_attention.py](ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py:21) — `steps` can go negative
   - [ax_verify_attention.py](ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py:22) — `visible` is empty for those rows
   - [ax_verify_attention.py](ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py:29) — appends raw `steps`, not visible counts
   - [ax_verify_attention.py](ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py:85) — call site passes live `bounds` and `draft_token_num`, `None` on capture
   - [test_verify_attention.py](ax-engine-sglang/tests/test_verify_attention.py:19) — only covers `size >= width`

3. Input and behavior:
   - Call `branch_pages(torch.tensor([10]), [0,1], 8, None)` (one request, prefix `size=1`, `width=8`).
   - Observed: `steps=[-6,-5,-4,-3,-2,-1,0,1]`, `lengths` negative, `indptr=[0,-6,-11,-15,-18,-20,-21,-21,-20]` decreasing, `sum(lengths)=-20` but `pages=[10]` has length 1. `wrapper.plan` in `setup` would receive an invalid indptr.
   - Required: `lengths=[0,0,0,0,0,0,0,1]` (i.e. `visible.sum(1)` as in the masked branch), `indptr=[0,0,0,0,0,0,0,0,1]`, `pages=[10]`, with `sum(lengths)==len(pages)` and monotonic `indptr`.
   - Reachability: `setup` builds `bounds` from `spec.generate_attn_arg_prefill(..., paged_kernel_lens=batch.seq_lens)`. A short prompt (e.g. prefix 1) with 8 drafts gives `size<width`. Capture uses `None`; eager also uses `None` when SGLang returns no mask.

4. Smallest regression test:
   ```python
   def test_short_prefix_with_dummy_causal_mask(self):
       indices = torch.tensor([10], dtype=torch.int32)
       indptr, pages = branch_pages(indices, [0,1], 8, None)
       self.assertEqual(indptr.tolist(), [0,0,0,0,0,0,0,0,1])
       self.assertEqual(pages.tolist(), [10])
   ```

5. Fix direction: in the `mask is None` branch use visible counts for lengths, e.g. `steps = visible.sum(dim=1)` after computing `visible`, matching the masked path. For `size>=width` this equals current `steps`, preserving existing behavior.
