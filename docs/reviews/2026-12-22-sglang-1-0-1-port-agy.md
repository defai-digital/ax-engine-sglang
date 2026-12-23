### 1. Support 1.0.1 only, or 1.0.0 + 1.0.1?
**Recommendation: Support SGLang 1.0.1 only.**
SGLang 1.0.1 breaks 8 static anchors (`upstream/anchors-1.0.1.txt:2-9`), changes ~34+ imported symbol bodies/signatures (`upstream/symbols.txt:1-101`), removes 15 names (`upstream/gone.txt:1-16`), and bumps torch/FlashInfer/sglang-kernel. Maintaining dual branches across `compat.py`, `worker_gen.py`, `ax_gdn_chain_replay.py`, and `qualification.py` doubles port and QA cost.
**What would change this:** Torch 2.15.0+cu134 failing on Jetson Thor's driver 595.78 (CUDA 13.2) with no forward-compat path, or an unfixable 1.0.1 regression on B200/SM120 blocking a customer.

### 2. `worker_gen.py`: exact-text patching vs subclass/hooks
**Recommendation: Keep exact-text patching with hard failure; do not subclass yet.**
`DFlashWorkerV2` in 1.0.1 adds 10 hooks (`upstream/1.0.1/sglang/srt/speculative/dflash_worker_v2.py:4288-4382`): `_split_target_hidden`, `_fill_draft_block`, `_condition_draft_embeds`, `_after_target_prefill`, `_after_target_verify`, `_note_non_decode_step`, `_observe_acceptance`, `_plan_verify`, `_run_compact_verify`, and `_observe_decode_step`. None intercept `forward_batch_generation` (`3391-4287`) before `DFlashVerifyInput` or at `ax_chain.narrow` / `ax_chain.record_accept` / `ax_chain.begin_round`. Subclassing would force copying ~900 lines of `forward_batch_generation`—strictly worse than updating the 6 anchors in `worker_gen.py:29-62` (and `stage_sampling_params` → `prepare_step` in `ax_chain.py:357`).

### 3. GDN replay: port raw fold vs adopt SGLang's
**Recommendation: Adopt SGLang 1.0.1's native GDN replay for chain rounds.**
Three of the 8 anchor errors are in `ax_gdn_chain_replay.py:162,177,183` (`upstream/anchors-1.0.1.txt:4-6`) because 1.0.1 refactored `MambaPool.__init__` (`memory_pool.py:975-1100`) and `KVCacheConfigurator` (`kv_cache_configurator.py:1761-1775,4182-4290`), and 1.0.1's `_replayssm_fold_target_verify` (`gdn_backend.py:2015-2093`) now covers GDN too. Drop the `MambaPool`/`KVCacheConfigurator` rewrites and use `--enable-linear-replayssm-spec` (keeping only `_tree_round_verify` at `ax_gdn_chain_replay.py:121-139` if tree/btree rounds remain).
**Deciding evidence:** B200 (SM100) and SM120 throughput + greedy parity comparing 1.0.1's compact ring (`_replayssm_target_verify_cuda`, `gdn_backend.py:2095-2155`) against 1.0.0 raw-fold.

### 4. Runtime changes static checks miss (silent wrong tokens)
- **GDN beta rounding:** 1.0.1 adds `_round_beta_to_input_dtype` (`upstream/1.0.1/sglang/srt/layers/attention/linear/gdn_backend.py:717-734,2088`; `gdn_triton.py:92-95,352`), absent in 1.0.0 (`gdn_triton.py:242-282`). Any AX verify wrapper (`ax_gdn_chain_replay.py:130-135`, `ax_gdn_verify_tiles.py`) not forwarding it can silently diverge between decode and verify.
- **NVFP4 parity `lm_head`:** `LogitsProcessor._compute_lm_head` changed (`1.0.1:1845-1895` vs `1.0.0:1389`, adding `sm12x_fp32_lm_head`). `ax_nvfp4_verify.py:132-145` wraps `_compute_lm_head`; when `rows > 0`, `grouped()` changes input shapes and can alter `sm12x_fp32_lm_head_applies` eligibility silently.
- **FlashInfer RNG offset:** `ax_rng.py:55` skips its fix for `flashinfer >= 0.7.3` (1.0.1 uses 0.7.7—unconfirmed in wheel sources here). If 0.7.7 or `dflash_worker_v2.py` changed sampling RNG ordering, sampled decoding shifts silently.
- **FP8 KV probe:** `fused_fp8_qkv_kv_cache` added `reserved_skip_index: int=0` (`upstream/symbols.txt:8-10`). `ax_fp8_probe.py:62` relies on the default; any scaling change in `set_kv_buffer` vs `fused_fp8_qkv_kv_cache` would only be caught if `AX_FP8_PROBE=1` is enabled.

### 5. Smallest GPU validation (in order) and Thor's role
1. **Thor (free, first):** Verify torch 2.15+cu134 on driver 595.78, run `doctor` + static anchor checks, and run BF16/GDN/tree-verify smoke tests.
2. **SM120 (RTX PRO 6000 or 5090, 1st rent):** Re-run the Qwen3.8-27B NVFP4 `qualification.py:45-48` exact-output gate (1,000× 128-tok + 120× 1,024-tok greedy vs AR on `chain`) and 20–35 GiB graph baseline (#53433).
3. **SM100 (B200, 2nd rent):** Validate 1.0.1 native GDN compact ring + `#55046` CUDA verify and `#50621` DFlash2 candidate selection parity/speed.
**Skip for initial release:** H200 (SM90) beyond a quick smoke test, and `tree` route full qualification (already `EXPERIMENTAL` at `qualification.py:51-55`).

### 6. Installation and `doctor` checks
Because `pyproject.toml:13` cannot force `download.pytorch.org/whl/cu134` via plain `pip`, provide a one-command install (`pip install ax-engine-sglang --extra-index-url https://download.pytorch.org/whl/cu134`, or a constraints/uv config in-repo) and fail fast on startup if `torch.version.cuda != "13.4"`.
Extend `doctor.py:345-425` (currently only checks `sglang` version and `capability`) to verify `torch.__version__`, `torch.version.cuda`, `flashinfer-python` version, and NVIDIA driver CUDA version, printing the exact `--extra-index-url` remediation if PyPI's `cu132` torch was installed.

### 7. First step & what you aren't asking
- **First step:** Test `torch==2.15.0+cu134` on a free Thor host (driver 595.78). Its outcome gates Q1.
- **Not asking:**
  1. `qualification.py:58-61` still keys `ROWS` on `"0.5.23"`; `AX_QUALITY_PROFILE=verified` will refuse every 1.0.1 launch until re-measured and updated.
  2. With `#50621` and `#53433` in 1.0.1, run an ablation before porting all 27 edits—some AX patches may now be neutral or slower.
