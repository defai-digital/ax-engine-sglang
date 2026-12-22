## 結論

最小且安全的修正分兩步：在 `--enable-deterministic-inference` 開啟時，把 SM110 的 Triton 選擇提早到 deterministic 步驟之前；同時在同一條件下不自動加變動節點表。launcher 實驗另外開一個入口，不依賴這個外掛修正。

## 觀察（來自程式碼與資料）

- **1024 不代表 chunking 已修好。** `split-positions.json` 裡 `group_sums_8` 最大是 777，小於 1024。所以 1024 在這組 24 題上等於沒有切 chunk。`projected_splits_512` = [6,14,20]，正好是 fixed 不一致的三題。
- **為何拿不到 Triton。** `tree_attention_candidate`（`defaults.py:689-697`）要求三個 attention 參數都是 None。`attention_hook`（`:1410`）在 deterministic 步驟之後才執行。所以 deterministic 啟動拿不到 Triton，也不會加節點表（`:1120-1123`）。
- **doctor 會誤判通過。** `doctor.py:237` 直接呼叫 `plan()`，報告的是 Triton 加 `2:32,5:16`，和伺服器實際跑的不同。
- **已有先例。** `_plan_qwen4_thor`（`defaults.py:173-176`）用同樣方式在 deterministic 時提早決定 backend。

## 外掛預設修正

1. **提早決定 backend。** 在 `graph_hook`（`:1381`）中，若 algorithm 是 `TREE_ALGORITHM`，且開了 deterministic 或 `rl_on_policy_target`，就先呼叫 `resolve_attention(..., declare=declare_resolution)`。`:1268` 的 marker 保證只執行一次。
2. **不加節點表。** 在 `plan()` 的 `:1123`，同樣條件下跳過 `_plan_btree_nodes`。使用者明確設定的 `AX_BTREE_NODES_BY_BATCH` 保留，但加一則 note 說明它會隨 batch 改變輸出。SM120 的 `:1119` 有同樣性質，這次不動。

**可能的失敗方式（假設，尚未驗證）：**
- SGLang 的 deterministic 步驟可能只寫進 `resolving_view`，原始屬性仍是 None，提早宣告就會和它衝突。
- 讀 config 失敗時 `choice=None`，會悄悄退回 FA3。FA3 搭配 tree 可能在 `config.py:488-505` 被拒。

**備案：** deterministic 模式下若沒有選到 Triton，就明確報錯，並提示加 `--attention-backend triton`。

## Launcher 實驗

建議在 `run_tendem_thor.sh:31-33` 加一個獨立的 action，固定以下設定：
- 明確傳 `--attention-backend triton`，結果不受外掛修正影響
- `AX_BTREE_NODES_BY_BATCH=0`，並拒絕繼承來的其他值
- `--chunked-prefill-size -1`

不切 chunk 時，請求不會被拆開的前提是 context 4096 不超過 `max_prefill_tokens`（16384）。但長 prefill 的記憶體峰值要另外測。

## Benchmark 審查

- **可能誤判通過 1：** 沒給 reference 時，基準是第一個計時 pass（`bench_tendem.py:205-208`）。如果用 `--sequence 8 8`，比的只是同一 batch 大小重跑，不是跨 batch。`compare_ids` 也沒記錄基準的 `c` 和 `mode`。
- **可能誤判通過 2：** 第一個 pass 和自己比，必定 24/24。
- **可能誤判通過 3：** 輸出沒記錄伺服器設定（chunk、deterministic、attention、節點表），所以 receipt 證明不了當時的啟動參數。
- **題組不一致：** warmup 固定用每類第 8–10 題（`:45-47`）。72 題若用 `--family-range 0 24` 會報錯，只能換別的範圍，題目就和 24 題的篩選不同。
- **stream 模式：** 請求到達順序不固定，C8 失敗無法重現。
- **註解不符：** `:113` 寫「不匯出 token」，但輸出檔裡有 `output_ids`。
- **對現有呼叫者：** 預設值都保留了（長度 128、`speculative=True`、序列 1,c,c,1），回歸風險低。

## 驗證

- **單元測試：** 用假 registry 照 graph → deterministic → attention 的順序執行，預期得到 Triton 且沒有節點表。另外確認明確指定的 backend 和節點表照舊生效，非 deterministic 的路徑行為不變。
- **裝置上：** cold start 的 log 只出現 Triton 和 32 節點的 rounds。題目要有超過 1024 token 的 prompt，chunk 分別設 512、1024、-1，C1、C4、C8 都跑 fixed 和 stream，並用反向順序再跑一次。
