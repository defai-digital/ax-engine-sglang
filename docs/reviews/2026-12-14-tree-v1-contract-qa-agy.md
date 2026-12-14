**建議**
本次審閱未發現可直接觸發的正確性錯誤，建議維持現有防護並優先補齊「重疊排程＋批次縮編」測試。

**已證實的契約相符處**
1. **長度與例外恢復**：`overlap_utils.py:715-725` 在 `needs_cpu_seq_lens=False` 時清空 `batch.seq_lens_cpu`/`seq_lens_sum`；`fc1_branch64.py:13-83` 僅於 `TritonAttnBackend`、`FULL_MASK` 且容量足夠時使用 `dflash_info_v2.py:208` 的 `nxt_kv_lens_cpu` 規劃，不汙染 `batch.seq_lens_cpu`，並在 `finally` 與 `scheduler.py:5293-5315` 還原欄位。`ax_btree.py:165-212`、`ax_fast.py:45-60` 以裝置端 `prefix` 寫遮罩，對應 `triton_backend.py:835,1192` 的裝置端 `mask_indptr`；`fc1_branch64.py:144-165` 亦依 `min(n, w.block_size)` 對齊寫入草稿 KV，與 `test_branch_state.py` 一致。
2. **基準分組隔離**：`bench_27b_nvfp4.py:181-203,290-299` 將連續送件與固定批次分開量測；`compare_27b_runs.py:20-35,59-68` 嚴格比對 `fixed_groups`、`prompt_sha256`、`command`、`flags`、`concurrency` 與 `output_tokens`，不會混比兩種分組。

**最值得補測的情況（推測／未覆蓋）**
- **位置與條件**：`fc1_branch64.py:29-42,58`、`dflash_info_v2.py:211-218`。在 `enable_overlap=True`、Triton 無鏡像路徑下發生請求完成退出（`filter_batch` 且 `new_indices_cpu=None`），以及確認實例化 `ScheduleBatch` 是否具 `enable_overlap` 屬性（`scheduler.py:5385` 為 `Scheduler` 屬性）。
- **可觀察結果與驗證**：若 `nxt_kv_lens_cpu` 未同步縮減，將退回同步讀回或觸發長度不符；建議以 `AX_FAST=1 AX_CHECK=1` 跑含請求提早結束的變批次 `btree` 驗證，確認無 `bound_short` 或遮罩不一致。
