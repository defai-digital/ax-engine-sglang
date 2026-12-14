• 我會依指定順序只讀檢查，先核對量測與 GDN 核心，再追蹤發布／KV 順序及現有測試覆蓋。

• 目前四 warp 的形狀限制與位元相等檢查相符，未見精度放寬；發布也確實在草稿 KV 寫入前。接著核對基準工具，讓建議能直接形成短時 A/B 實驗。

• **合併前須修正**

  - **組態隔離缺失**：`fc1_fused.py:42-43` 只有在 `AX_GDN_VERIFY_TILES=1` 時才啟用 finish 4-warp，但 `ax_gdn_verify_tiles.py:100-114` 同一開關也修改 ring／conv；ring 已知改變 5/24 greedy 輸出（同檔 `:16-20`）。因此目前無法在服務中只啟用已逐位驗證的 tree finish。應新增獨立 `AX_GDN_TREE_FINISH`，或將 ring／conv 改為個別 opt-in；否則端到端 A/B 會混入非位元相等改動。
  - **未發現 4-warp 本身的可達錯誤**：SM110、N16/32、B1–8、head/width、BF16 輸入及 FP32 state 均有限制（`ax_gdn_verify_tiles.py:37-46`）；只改 `num_warps`（`tree_kernels.py:208-213`、`ax_btree_kernels.py:143-146`）。量測涵蓋 graph capture、七次換輸入及三種拓樸且 `torch.equal`。長度發布先於草稿 KV append（`fc1_branch64.py:87-99,149-178`），與上游 `dflash_worker_v2.py:4507-4513,4528-4549` 一致；兩條路徑及失敗順序已有 `test_branch_state.py:104-141` 覆蓋。

  **兩個後續實驗**

  1. **半小時核心實驗：僅 N32、B4–8 採 BV128。**
     將選擇器改為回傳 `(BV, warps)`，符合上述條件時選 `(128,4)`；N16 及 N32 B1–3 保持 `(64,4)`。在 `fc1_fused.py:153-158,183-186` 傳入 BV，接到 `tree_kernels.py:193-213` 與 `ax_btree_kernels.py:123-146`，並在 `test_gdn_verify_tiles.py:27-49` 加 B3/B4 邊界。現有 `gdn-tuning.json:249-343` 顯示此範圍相對 BV64/4-warp **單核心再快 2.4–7.3%**；N16 全面較慢，不值得另測。對照 BV64/4-warp，graph 七輪、三拓樸全部輸出／K／V／gain 必須逐位相等；任一 bit 差，或 B4–8 幾何平均改善不足 2%，即停止。

  2. **兩台 Thor 的純 finish 端到端 A/B。**
     用獨立開關比較原 8-warp、4-warp，以及通過前項的適應性 BV128；ring／conv 全程關閉。固定 prompt、graph warmup，C2/4/8 交互重測吞吐，8 客戶端短請求至少補 30 輪 TTFT。4-warp 在 N32 **單核心快 16.6–25.0%**，但端到端收益仍是推測，不能套用核心比例。任一 greedy token 序列不同即停止；C2–8 中位吞吐改善不足 2%，或 TTFT median/p95 惡化超過同機 A/A 變異，則不合併。
