**Verdict：conditional。** 最强理由是最終 launcher 實測仍在進行，且 `run_tendem_thor.sh` 的 throughput 無法隔開先前 deterministic 寫入的樹政策，八槽會偏離已量測的 `2:32,5:16`。

### Findings

1. **`run_tendem_thor.sh` throughput 繼承 deterministic 環境**
   `check_setting` 只在 `profile == deterministic` 時檢查 `FC1_TREE_N`、`AX_BTREE_NODES_BY_BATCH`、`AX_TREE_TEMP`。throughput 只 export 六個 chain/lattice 變數。同 shell 先跑 deterministic 再跑 `serve 8 throughput` 時，子行程仍帶 `FC1_TREE_N=32`、`AX_BTREE_NODES_BY_BATCH=0`、`AX_TREE_TEMP=1.55`。`plan()` 在八槽、非 deterministic 時才寫入 `2:32,5:16`（`test_tendem.py` 乾淨環境）。
   **最小修正／回歸：** throughput 拒絕或清掉這三個鍵；測試用 `FC1_TREE_N=32 AX_BTREE_NODES_BY_BATCH=0` 啟動 `serve 8 throughput`，doctor/plan 須仍得到 `2:32,5:16` 且 `AX_TREE_TEMP` 不是 1.55。

2. **`run_qwen4_5090.sh` `thor-deterministic` 不隔離 `AX_DFLASH_MIXED_GREEDY`**
   `thor-throughput` 拒絕該旗標；deterministic 只清 HC／短 QSA，並拒絕 draft vocab。`config.validate` 在 HC=0、vocab=0 時允許 mixed greedy。繼承 `AX_DFLASH_MIXED_GREEDY=1` 會在「量測用 deterministic 捷徑」上啟用 mixed selector。
   **最小修正：** 與 vocab 一樣拒絕非 0；`test_qwen4_optuna.py` 對 dirty env 加該鍵，期望 exit 2。

3. **`bench_thor_sustained.main` 預設不能支撐 concurrent 可重複**
   `passed` 只要 12 條 C1 sentinel 前後一致；`--require-exact` 才要求各 pass 對第一輪。`test_thor_sustained.py` 明確讓 live 128-token 漂移在非 strict 下通過。未加旗標的「sustained 通過」不能當作容量下 token 穩定。
   **最小修正：** 發佈門檻強制 `--require-exact`，或預設失敗於 `changed_indices`。

4. **`ax_dflash_draft_vocab.install(qwen4=config.qwen4_stable_hc)`**
   Qwen4 的 `dense_views`／1024-row tail 綁在 HC，不是模型。僅 `AX_DFLASH_DRAFT_VOCAB=1` 走 `pack_weight`（384-row tail）。報告寫過 384-row 改變 BF16 rounding。throughput 捷徑同時設兩者，此路徑安全。
   **最小修正：** 以 Qwen4+SM110 選 views；測 vocab=1、HC=0 不得走 384-row pack。

### 觀察 vs 執行期假設

- **觀察：** `wrap_selector` 只在 `is_any_greedy and not is_all_greedy` 時再跑 `AcceptGreedy`；同質 batch 沒有額外 kernel。`installation()` 巢狀共用 `PatchSet`，失敗會 rollback。mixed greedy 鎖 `QWEN4_DAY0_SGLANG`。
- **假設：** 子集 graph 的 `capture_shape` 丟例外會中止整段 capture（`finally` 只還 `_pool`）。未在裝置上重跑。

### 現有檢查可能漏的回歸

Tendem 八槽：deterministic → throughput 同 shell（上列 1）。`check_stream_reuse`／`check_qwen4_mixed` 不讀 plugin 旗標；mixed 是否安裝仍靠 launcher log。

**通用預設超出捷徑：** `_plan_qwen4_thor` 對所有單卡 SM110 Qwen4 NVFP4 DFLASH（含 `ax`／`ax-defaults`）在 `moe_runner_backend` 為 auto 時改 CUTLASS；deterministic 再設 FlashInfer 與 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`。`_plan_thor_invariant_mm` 也套用符合條件的 Tendem deterministic 樹。SM120 寬度／prefill bucket 未改。沒有 target-only 同位主張。
