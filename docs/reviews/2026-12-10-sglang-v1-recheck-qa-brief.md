# Read-only v1 recheck

Review the exact current `git diff`; do not edit files and do not use repository-review/findings tools. Reply directly in plain Markdown, at most 700 words.

Upstream v1.0.0 is at `.upgrade-tmp/sglang-v1.0.0`. Local suite: 630 tests OK, 9 skipped. Previous reviewer findings were addressed: raw GDN fold uses physical slots and only the maximum chain width for allocation/budget; unified-memory replay is rejected; KV graph accepts/forwards `swa_cache_loc` and `projected`, bypassing its graph for either; Mamba commits use forward state slots; FA3 warmup precedes the SSM cap; v1 write APIs are used; unsupported AX Draft/ragged/draft-ring/verified combinations fail explicitly.

Read only:
- `ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py`
- `ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_graph.py`
- `ax-engine-sglang/ax_engine_sglang/fc1_fused.py`
- Their current tests and the corresponding v1 source only where needed.

Check for confirmed runtime failures or corruption in these changes. Do not repeat already-fixed indentation findings, request broad new features, or treat the documented support refusals as defects. H200 end-to-end evidence is still pending; do not assume it passed.

Format:

### Verdict
APPROVE or CHANGES

### Findings
Severity, file, observable failure, smallest fix; or "None."

### Missed risks
One short paragraph separating confirmed defects from remaining test needs.
