**觀察**

- 樹狀 Triton 目前只在 `handle_attention_backend_compatibility` 宣告（`defaults.py:1377-1410`），晚於 deterministic 解析；SM110 自動路徑因此可能先選 FA3。FA3 又禁止 CUDA graph 使用變動樹寬（`config.py:488-495`）。
- 16、32 節點都在 C8 改變相同三個 fixed-group 回覆；位置 6、14、20 正好對應 512 chunk 邊界。1024 或停用 chunking 均恢復 24/24（`split-positions.json:109-271`）。這支持 chunking 相關，但尚不足以證明根因或長 prompt 的一般保證。
- 第一個 timed pass 會與自己比較，必然全等（`bench_tendem.py:205-209`），不能驗證冷啟動或跨版本重現性。且單獨使用 `--reference` 只記錄差異，必須搭配 `--require-exact` 才會失敗（`bench_tendem.py:212-213`）。
- Reference 的 prompt digest、索引、長度及 cache=0 檢查完整（`bench_tendem.py:92-109`）；但 fixed API 僅靠回傳順序及 `prompt_tokens` 對齊，等長 prompt 若被調換仍無法辨識（`bench_tree_core.py:72-79`）。現有 completion 預設流程及 `checked_row` 呼叫介面未見靜態回歸。

**最小安全修法（建議）**

1. 在 `graph_hook` 的 `previous()` 前，僅對 deterministic `FC1_DFLASH_TREE` 呼叫現有 `resolve_attention()`；其 marker 可避免後續重複宣告，晚期 `resolve()` 也會保留選擇（`defaults.py:1224-1242,1268-1293`）。一般路徑、明確 backend、parity 與 `AX_AUTO_DEFAULTS=0` 維持原狀。
2. deterministic SM110 計畫略過自動 `_plan_btree_nodes`（`defaults.py:1116-1123`）；不要覆寫使用者明確提供的 table。
3. Launcher 另加 opt-in deterministic action：明確 `--enable-deterministic-inference --attention-backend triton --chunked-prefill-size -1`，並設 `AX_BTREE_NODES_BY_BATCH=0`；目前 `serve` 的 512 實驗語義不變（`run_tendem_thor.sh:26-33`）。

**驗證與退回**

補 graph→deterministic→attention→late-resolve 順序測試、明確 overrides/table、doctor 與舊 completion 測試。跨兩次冷啟動使用獨立已知良好 receipt 加 `--require-exact`，再擴至 72 prompts、長 prefill、target-only。退回方案即上述明確 launcher；DeepGEMM override 保持獨立變因。
