維持 `deterministic` 的固定 32 節點。私人副本可以只改 `run_tendem_thor.sh` 裡的 `FC1_TREE_N`，但現有門檻不足以改 launcher。

該分支寫死 `FC1_TREE_N=32` 與 `AX_BTREE_NODES_BY_BATCH=0`。`test_tendem.py` 拒絕繼承的 `FC1_TREE_N=16`；對 stock 腳本匯出該值會在 `check_setting` 失敗。副本須保留 page 64、chunk 1,024、17 個 prefill graph，以及八槽 36,864 個 KV（4,096+512）。`defaults.py` 的 `_plan_btree_nodes` 只在節點為 32 時安裝 `2:32,5:16`。Throughput 才在五個請求改形狀並改變 greedy。先前的固定 16 用 chunk 512、page 1 與另一組 prompt：C8 stream 為 231.10，對 32 節點的 238.28，且對自身 C1 只有 23/24 與 21/24。

門檻不足。C8 stream 至少 2% 必須是四對 ABBA 中較慢的那次，對照同一條 deterministic 32 節點命令。C1、C4 與 fixed 完整回覆須落在該 32 節點的重啟帶內。17-graph 八槽 full stream 的 p95 首 token 為 439–440 ms，以此為界。`bench_tendem.py` 的 `compare_ids` 在 C1/C4/C8、stream 與 fixed 都要對自身 C1 與重啟為 72/72。`bench_thor_answers.py` 的 strict 只計 88 題答案。`check_thor_capacity.py --require-exact` 要滿槽且零 retraction。不要為 16 節點縮小 reserve。

1. 寬度容易被說成 draft 或與 AR 等價。Draft 仍是 16 個位置（`FC1_DRAFT_BLOCK`）。`ax_btree.py` 的 `can_fuse_search` 從 15×16 lattice 選 N 個驗證節點。日誌須在 B1–B8 都顯示 16，且 `AX_BTREE_NODES_BY_BATCH=0`。對 AR 只報共同前綴與 strict 分數。REPORT 已記樹不是 target-only 的逐 token 替代。
2. 輸出一變，tok/s 不能換算成每輪驗證時間。用 `paired_verifications` 同時記 tokens/verify。舊螢幕約從 6.3 降到 5.2–5.5。
3. 只看 C8 stream 會漏掉低佔用與 fixed。切換表的 C8 stream 是 276.36 對 261.33，但對 C1 僅 48/576。低佔用未達標就維持預設，並分開報告 C1/C4 與完整回覆。
