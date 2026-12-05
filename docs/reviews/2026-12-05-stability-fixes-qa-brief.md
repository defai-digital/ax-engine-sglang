# QA brief: review the uncommitted round-two stability fixes (2026-12-05)

Read-only review. Do not edit files. Repository: ax-engine-sglang.

The working tree contains UNCOMMITTED changes (`git diff HEAD`, plus this brief). They implement the
consensus findings of the second QA round (docs/reviews/2026-12-05-stability-qa-*.md, six reviewers).
Review the diff itself: `git diff HEAD -- ax-engine-sglang benchmarks results`.

## What the diff does

1. `defaults.py::_plan_qwen4_width`: decouples the bounded prefill graph buckets (32/64/128/256,
   breakable) from the width-four default. Previously an explicit width flag or a slot count outside
   4/8 returned early and lost the bucket bound (the 32 GB RTX 5090 4,096-token capture OOM). Now
   every single-GPU SM120 Qwen4 DFlash2 launch gets the buckets unless prefill graphs are explicitly
   configured. Return-value semantics (which widths get the admission default) are unchanged.
2. `defaults.py::_verify_qwen4_prefill`: graph_hook records the declared buckets on
   `server_args._ax_qwen4_prefill_check`; the first late hook compares them against
   `resolving_view(server_args).cuda_graph_config` and prints a loud stderr WARNING on mismatch.
   Best effort: unknown config shapes and all exceptions are swallowed.
3. `defaults.py::resolve`: `_ax_defaults_resolved` is now set only after a successful plan/declare,
   so a caller that catches an error and reuses the record still resolves at the next hook.
4. `graph_hook` now passes `on_env_change=get_config.cache_clear` to resolve().
5. `defaults.py::_plan_btree_nodes`: the decode-graph guard now also reads structured
   `cuda_graph_config={"decode": {"bs": ..., "max_bs": ...}}` (flat flags win), matching doctor's rules.
6. `qsa_short_context.py`: the eligibility guard is split into `unsupported` vs table-width; the first
   forward logs either "active" or "stays on the native path" with row_width/token_topk. No behavior
   change beyond logging.
7. `run_qwen4_5090.sh`: `AX_QSA_SHORT_CONTEXT` default flipped 1 -> 0 (opt-in) for both AX routes.
8. Docs: results/sm120_qwen4_launch_defaults/REPORT.md gains a correction (on the PRO 6000 the
   short-QSA path never engaged at --context-length 2048, so those rows are A/A noise); plugin README
   documents the forward-level verdict log.

Tests: 510 pass (3 new tests, 2 updated). CPU-only machine; no GPU verification happened.

## Questions

A. Correctness of the new `_plan_qwen4_width` control flow: any launch shape that now gets a WRONG
   default, or loses one it had? Check the resolved/admission return semantics against
   `_plan_dflash_admission` and the updated tests.
B. `_verify_qwen4_prefill`: is the Mapping/getattr extraction of the built cuda_graph_config sound for
   SGLang 0.5.23's real record (not just the test fake)? Is warning-only the right severity, and is
   once-per-launch at the MoE hook the right point? Could the probe misfire on a legitimate launch
   (e.g. SGLang normalizes/reorders the bucket list, adds sizes, or the parity/replay branch)?
C. The marker move in resolve(): any path that now resolves twice or re-runs side effects (env writes,
   describe() printing, declare) where it previously did not?
D. The structured decode guard in _plan_btree_nodes: consistent with doctor's parsing
   (doctor.py / test_decode_graph_rules_match_the_plugin)? Any shape it misreads?
E. The qsa_short_context split guard: is the logged verdict accurate in all branches (row_width=0,
   unsupported-but-fits, batch-invariant mode)? Any hot-path cost added to the eligible path?
F. Anything in the diff that should block commit. Be specific with file/line references.

Do not re-open already-decided items: width four stays, the node table stays, exact cross-restart
stream equality is not a gate, GDN overlap and Qwen4 nondeterminism root cause are GPU follow-ups.
