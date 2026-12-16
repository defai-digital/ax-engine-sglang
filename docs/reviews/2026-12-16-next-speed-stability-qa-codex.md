**先在 B200 上完成 SGLang 1.0.0 的 AX 預填圖驗證。** 這是目前最值得優先消除的相容性風險。既有 tree32 在 C8 對 stock16 快 35.37%，對更快的 stock8 仍快 21.62%，但兩條 AX 路線都關閉了 AX 預填圖。`524e235` 已修正狀態路由，Thor 測試卻以替代函式完成最後一道 FlashInfer 運算。建議先驗證真實 SM100 核心，再決定是否恢復預設啟用。〔`results/b200_sglang_v1_speed/REPORT.md:8-14,34-43`、`docs/decisions/2026-12-14-tree-verification.md:154-159`〕

## Speed

以下按預期端到端收益與工程成本排序。工期及驗收門檻均為建議。三項共用 10 個凍結提示詞及另外 24 個數學、程式、開放式提示詞，每題 128 greedy tokens，seed 42，八組交替順序的獨立重啟配對。以 HTTP output tok/s 為主，要求提升至少 3%、配對 95% 區間下界大於零，且 p95 延遲退步不超過 2%。〔`results/sglang_v1_tree_thor_2026-12-14/REPORT.md:31-47,147-154,546-552`〕

1. **hypothesis — H200，tree32／replay8，C4/C8，約 2–3 人日。** 重新驗證既有 Humming NVFP4 GEMM。0.5.23 同路線 C8 相對 Marlin 約快 10–15%，但部分 32-row GEMM 反而較慢。修改 `defaults.py:347-420`、`ax_nvfp4_humming.py:86-106` 的選擇與覆蓋紀錄。固定八槽、admission=1，比較 `AX_NVFP4_HUMMING=0/1`，另保留 stock8。C1 必須獨立驗收，目前 replay8 落後 4.35%，尚不能歸因於 Marlin。〔`results/h200_humming/REPORT.md:14-27,34-42,67-76`、`docs/performance.md:65-80`〕

2. **hypothesis — B200，兩條 AX 路線，C1/C8，約 2–4 人日。** 在圖段之間只對活躍序列執行 FlashInfer。舊版單序列核心由 121 降至 35 µs，C8 平均請求時間改善 5.2–5.9%，比較基準是填充圖。修改 `ax_gdn_prefill_graph.py:133-148,246-269`、`defaults.py:757-778`。同 HEAD 比較 AX graph off、`break`、`graph`，保留 SGLang 原生預填圖。另接受 TTFT p50 改善 ≥5% 且吞吐量無退步的結果。〔`results/b200_gdn_prefill_break/REPORT.md:32-48,95-97`〕

3. **hypothesis — RTX PRO 6000，批次樹 C4/C8，約 2–3 人日。** 重定 32→16 節點切換點。現有 SM120 在第四筆切換，依據來自舊版。比較現行表、固定 32、第五筆切換及 `AX_BTREE=0`，記錄實際圖批次、每秒驗證數與每次接受量。修改 `defaults.py:585-588,621-658`、`policy.py:30-52`。只有勝過現行表才採用。〔`docs/performance.md:82-98`〕

## Stability

1. **hypothesis — 融合 GDN 狀態可能跨槽寫入。** 我用離線設定確認 TP2、關閉 radix cache、`AX_SSM_POSITIONS=8` 可通過 AX 檢查，仍配置 48 個頭。若上游允許進入融合路徑且每 rank 只有 24 頭，snapshot 仍按 48 頭索引。應在啟動時核對實際狀態形狀，未支援時拒絕啟動。尚未證實 GPU 可達性。〔`config.py:499-509`、`defaults.py:1002-1010`、`fc1_fused.py:110-130,287-291`〕

2. **evidence — 樹路線靜默降為鏈。** 合格 greedy 請求遇到 draft graph miss 或缺少 sampler，`choose()` 便選鏈。基準只查 `spec_verify_ct`，全程走鏈也可能通過。應分別計數預期路線、實際路線及回退原因，加入 graph miss 後恢復的測試。〔`worker_gen.py:39-49`、`ax_chain.py:833-866`、`bench_27b_nvfp4.py:172-180`〕

3. **evidence — 草稿詞表仍有快取失效邊界。** HEAD 的 CPU 重現中，首次檢查通過後原地將 `origin_input_ids[-1]` 改成 `LEADING_ROWS`，快取仍回傳 True，完整重掃為 False。正式排程器是否會如此修改尚待確認。影響限於選用的草稿詞表，目標仍完整驗證。〔`ax_dflash_draft_vocab.py:47-76`、`results/dflash_draft_vocab/REPORT.md:3-8`〕

**今日修補的測試缺口（evidence）**

- `d5106f0` 原測試多為 15 層，且兩套同樣有錯的實作互相比較。應將獨立 parent-walk oracle 納入 CI，覆蓋 31/32/33/63/64 節點深鏈、隨機樹、祖先矩陣、深度及 `cidx`，再做 CUDA graph 重播。〔`tests/test_btree.py:27-73`、`tree_ops.py:81-101`、`ax_btree.py:101-125`〕
- `f736ac2` 原測試每次修改後立即檢查，漏掉兩次檢查間截斷 20 個再等長回填。加入多操作狀態機 fuzz，每次與最近 64 tokens 完整重掃比較，並交替重播完整及縮減詞表圖。〔`tests/test_dflash_draft_vocab.py:27-58`、`docs/reviews/2026-12-16-dflash-vocab-history-qa-brief.md:11-23`〕

本次只讀驗證通過 9 項針對性 CPU 測試、144 棵獨立參考樹及 4,500 次詞表比較。未執行 GPU serving。

## Measurement gaps

1. **evidence — SM100 優先。** 執行 `tests/gpu_gdn_prefill_graph.py:103-115,149-181`，比對 eager 輸出、全部 conv／SSM 槽及回收重用。確認實際圖重播次數，安裝訊息可能早於資格判定。〔`ax_gdn_prefill_graph.py:190-205,260-269`〕
2. **evidence — H200、PRO 6000 補 C4/C8。** 現有測量只有兩槽。八槽下重跑 stock8、stock16、replay8、tree32，區分固定分組和動態補位。基準會清除繼承的 AX 旗標，須逐組明確傳入。〔`docs/performance.md:54-63`、`bench_27b_nvfp4.py:307-315`〕
3. **evidence — RTX 5090 先量容量。** 只有 stock4 啟動失敗，stock8 與 AX 尚未試。先測單槽 replay8、4,096 KV、eager prefill，逐階段記錄權重、SSM、KV 和圖峰值。舊版 replay 曾將 3.38 GiB 快照換成約 0.017 GiB 緩衝區。〔`results/rtx_5090_sglang_v1_speed/REPORT.md:17-27`、`results/rtx_5090_gdn_chain_replay/REPORT.md:10-15,42-56`〕
4. **evidence — Thor 短請求延遲。** 重測八 token 串流的固定到達時間與連續補位。4,800 筆測量中 TTFT 中位數增加 4.63%，且早、晚到達結果方向相反。〔Thor tree REPORT `281-330`〕

## Stop

1. **evidence — 停止 Rust 索引移植與手寫組合語言。** 固定分組收益僅 0.02%，28 種 spill 變體有四種改變結果，其餘均無速度優勢。〔`docs/decisions/2026-12-13-native-performance.md:54-63`〕
2. **evidence — 暫停擴大草稿詞表縮減功能。** B200 固定分組 C8 兩次分別為 −0.38%、−0.09%。保留正確性維護，等覆蓋率有明確改善方案再投入。〔`results/dflash_draft_vocab/REPORT.md:139-163`〕
