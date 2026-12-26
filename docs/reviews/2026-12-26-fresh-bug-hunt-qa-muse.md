BUG

Doctor accepts invalid CUDA-graph batch sizes and reports the launch as checkable instead of rejecting them.

- [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:186): `--flag=-1` / `=0` goes through `int(attached)` with no positivity check, so `[-1]` and `[0]` are stored.
- [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:191): the space form consumes only `isdecimal()` tokens, so `"0"` is accepted as `[0]`, `"-1"` ends the list, and a flag with no numbers stores `[]` at [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:194) without validation.
- [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:336): `diagnose()` validates `--page-size` and `--prefill-max-requests` as positive but never checks `cuda_graph_bs_decode` / `cuda_graph_bs_prefill`.
- [config.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py:571): `server_args_error()` only checks those sizes for `AX_BTREE` launches, so non-btree launches silently pass with `[-1]`, `[0]`, or `[]`.

Smallest reproduction (pure Python, no GPU):

```python
from ax_engine_sglang.doctor import parse
parse(["target", "--cuda-graph-bs-decode=-1"]).cuda_graph_bs_decode  # [-1], accepted
parse(["target", "--cuda-graph-bs-decode=0"]).cuda_graph_bs_decode   # [0], accepted
parse(["target", "--cuda-graph-bs-decode"]).cuda_graph_bs_decode     # [], accepted
parse(["target", "--cuda-graph-bs-decode", "0"]).cuda_graph_bs_decode  # [0], accepted
```

Observed: all four parse without error, and for a non-btree route `diagnose()` adds no error for them (only the btree path rejects via “batch size 1”); the prefill note at [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:346) can even print “covers -1 tokens”.

Required: reject a present list flag unless it has at least one integer batch size and every size is >= 1, consistent with the existing `--page-size`, `--prefill-max-requests`, and DFLASH-block positivity checks. SGLang needs positive sizes to capture graphs; `0`, negative, and empty are definitionally invalid.

Minimal fix direction: after [doctor.py](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py:194) collects `sizes` for a present list flag, require non-empty and all `>= 1`, else fail via `arg_parser.error()` (matching the existing `=abc` integer error) or append a `diagnose()` error (matching `--page-size`). Keep the “stop at first non-decimal” behaviour for trailing positionals; only the stored sizes gain the positivity/non-empty check.

Regression-test direction: in `DoctorTests`, assert `parse()` rejects `-1`, `0`, and empty for both `--cuda-graph-bs-decode` and `--cuda-graph-bs-prefill` in equals and space forms, while `[1, 8]` still parses and a valid launch still diagnoses clean.

Reproductions ran: none. Shell execution is disabled in this session, so I ran no Python; confirmation is by deterministic code inspection of `parse()` (`int`, `isdecimal`, list assignment) and the absence of downstream checks outside the btree path.
