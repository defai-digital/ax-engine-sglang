• 我會依指定順序逐段核對實作與既有測試，只使用檔案閱讀與搜尋，最後收斂為可重現問題及單請求加速驗證方案。

• 共用搜尋的主要張量形狀與父節點重建一致；我會再追查單筆介面、編譯／圖重播及同分案例，避免只依賴目前 CPU 對照測試的覆蓋。

• 最後核心的啟用條件確實與 ring／conv tile 開關分離，且只在 SM110、指定 GDN 形狀生效。接下來核對實際 kernel 介面與基準未覆蓋的服務端狀態，判斷是否有真正阻擋問題。

• **結論：查無可重現的阻擋問題**（僅靜態審查，未執行測試）。

  - `ax_lattice.py:216-227` 與 `ax_btree.py:24-148`：在 selector 16、15 位置及 N16/32/64 下，分數正規化、`-inf` 遮罩、`W=max(N-1,16)`、`lmax`、主幹優先、深度／原排名排序與父索引重建一致。根節點最終提升為 int64；`anc` 為 fp32，其餘結構索引型別正確。compile/fullgraph 與 CUDA Graph 重播未見固定儲存或索引問題。
  - `ax_gdn_verify_tiles.py:37-47`、`fc1_fused.py:153-186`、`defaults.py:1069-1076`：`AX_GDN_TREE_FINISH` 獨立於 ring／conv tile，僅 SM110、指定 BF16/FP32 GDN 形狀啟用；N64、異形狀及其他架構均回退。N32、B4–8 才選 BV128，未見誤用條件。

  **非阻擋缺口**：`test_btree.py:44-63` 的同分對照僅跑 CPU，未比對 `nxt/sib`，也未覆蓋 compile＋graph。最小補強是在 Thor 上對舊 `beam_tree/tree_struct` bitwise 比較全部七個輸出，涵蓋 B1/B2–8、全零分數及上述 N/lmax/chain_first。反例：全零 `lat` 若 CUDA topk 同分次序不同，會選出不同 token 但分數相同，現有測試抓不到；這是覆蓋風險，非已證實錯誤。`bench_tree_finish.py` 雖逐位檢查輸出與 aux，仍是直接呼叫的微基準，不能發現服務端未命中 launch guard、commit 狀態或端對端回歸。

  **最低風險加速點**：單請求 N16/32 的 finish 改用四 warps、BV64，即現有 `AX_GDN_TREE_FINISH=1`。兩台 Thor 各做六輪 AB/BA 交叉，固定模型、24 組 prompts、單 client greedy，量完整請求 tokens/s 與 accepted tokens/round；微基準僅用於定位。兩台均正向、各自增速至少 1%，且合併配對 95% CI 不跨零才採用；六輪未達即停。精度要求 kernel 輸出/aux bitwise 相等，服務端 token IDs 與每輪 `accept_lens` 完全一致；任一差異即停止。
