## Thor 批次樹搜尋審查（只做靜態閱讀，沒有跑任何測試）

**結論：沒有找到正確性錯誤。** 我逐項對照了 `ax_btree_search.py` 與 `beam_tree_batched`／`tree_arrays`，下列各項都一致：

- **展開與索引**：第一層補位為 `-inf`，候選 0；edge 依 `parent*16+cand` 打包；兩次 top-k 仍用 PyTorch，輸入的形狀與數值相同，因此同分時的順序也相同。
- **排序鍵**：`(level+1)*N+u` 等同參考的 `argsort(ss*W+rank)`。
- **父節點與子樹**：缺少的父節點會接到錨點；first child 和 next sibling 一致。
- **祖先位元**：倍增 `STEPS` 次可涵蓋 15／31 層深度；`1<<31` 轉成 uint32 不會出錯。
- **卷積、rank 與型別**：卷積欄位、`rank=order-1`、各輸出的 int64 型別都對。

## 待處理問題（依優先順序）

**1. 測試缺口：沒有測試確認 builder 實際走 fused 路徑**
- 位置：`ax_btree.py` 的 `BatchedLatticeBuilder.__init__`（第 287 行）。
- 現況：`AX_BTREE_FUSED_BUILD` → `fused_build` → 擷取 CUDA graph 時走 fused，這條連線沒有測試。
- 反證測試：在 Thor 上 patch `get_config().btree_fused_build=True`，用 `wraps` 包住 `ax_btree_search.build_trees`，建立 `BatchedLatticeBuilder(bs=4, nodes=32)`，斷言 warmup 和擷取各呼叫一次；再 `graph=False` 斷言零次。
- 最小修正：只需補上這個測試。

**2. 條件不符時會靜默退回 PyTorch**
- 位置：`can_fuse_search`（第 133 行）。
- 現況：lattice 是 bf16、節點表給 64、或緩衝區不連續時，會直接退回 PyTorch，沒有任何記錄。四次啟動的 A/B 可能其實在比兩份相同的程式碼。
- 反證測試：設 `AX_BTREE_NODES_BY_BATCH=4:64` 並開啟 flag，確認 kernel 沒有被呼叫。
- 最小修正：建構時算出 `self.fused_active = can_fuse_search(...)`，記錄一次 log，並寫進 bench JSON。

**3. 計時範圍：伺服器 A/B 測不出這個差距**
- 位置：`bench_tendem.py` 的計畫。
- 估算：B4／32 節點每輪省約 0.29 ms。REPORT 中 C4 的 lattice 中位數是 0.704 ms，整輪 GPU span 約 124 ms，預期端到端只快約 0.2%，低於兩台伺服器之間約 1% 的差異。
- 建議：72 題 × 4 次啟動應判定為輸出一致與不退步；速度改用 nsys 的 round-phase「Lattice」欄位證明（預期約 0.70 → 0.41 ms）。

## 可選想法（不是錯誤）

- 每個 batch 仍要發出 14 次 `topk` 和 14 次 `_expand`。若改成單一 kernel，用 `tl.sort` 排序打包好的 (score, idx) 鍵，launch 數可大幅減少。但同分順序會脫離 PyTorch，必須另訂可接受的語義才能做。

## 最值得做的後續（穩定性）

在 `BatchedLatticeBuilder.__init__` 的 warmup 中，用同一組隨機 lattice 同時跑 fused 和 PyTorch 兩條路徑，逐欄位比對。不一致就退回並警告。成本只在啟動時一次，可以涵蓋 Triton 或 Torch 版本變動造成 `tl.gather`、`tl.sort` 行為改變的風險。目前的條件只檢查 SM110，沒有鎖定版本。

## 是否可自動啟用

在已量測的組合（SM110、Torch 2.14.1、Triton 3.8）上，從靜態審查看是可以的，因為輸出應逐位元相同。但我建議先完成三件事再改成自動預設：

1. 補上第 1 項的 builder 層測試。
2. 加入上面的啟動自我比對，或在條件中鎖定 Torch／Triton 版本。
3. 用 nsys 確認伺服器內 lattice 階段確實變快。

四次啟動的 A/B 只要輸出一致且沒有退步即可，不應期待它顯示速度差。
