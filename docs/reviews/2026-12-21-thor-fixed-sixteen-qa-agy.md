**裁決：維持預設 `FC1_TREE_N=32`，僅將固定 16 節點作為顯式備選。**
`defaults.py` 與 `REPORT.md` 顯示，16 節點保留較少 token（0.88–0.95），低併發（C1–C4）易掉速且改變 greedy 輸出。`ax_btree.py` 支援 16/32 節點，但 `run_tendem_thor.sh` 的 `deterministic` 鎖定 `32`（`test_tendem.py` 驗證拒絕 `16`）。

**閘門評估與風險／改進：**
1. **長輸入與 TTFT 盲區**：128-token 測試未觸及跨 1,024-token chunk 分歧（`REPORT.md` 長輸入曾有 33/160 差異）。條件：C8 滿載與長輸入；測試：以 `bench_tendem.py`（`--prefill-boundaries`、`tok_s`）及 `check_thor_capacity.py --require-exact`（`retracted_requests=0`、`max_at_full`）補測並量測 p95 TTFT。
2. **避免誤報寬度與 AR 等價性**：`bench_thor_answers.py` 的 `speculative_num_draft_tokens` 為驗證節點數而非 `FC1_DRAFT_BLOCK=16`。條件：跨設定與 AR 比較；測試：同時標註兩者與 `paired_verifications`（`tokens_per_verify`），區分同設定重現率（C8 vs C1）與 AR 等價性（32 節點僅 12/88 題與 AR 相同）。
3. **低併發權衡與契約**：改為 16 須於 `run_tendem_thor.sh` 私人複本驗證 C1/C4 退化與 88 題 `strict`／完整回覆；若開放顯式選項，須保留 32 預設並更新 `test_tendem.py`。
