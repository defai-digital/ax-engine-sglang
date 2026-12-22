以下為針對 Thor 批次樹搜尋（`AX_BTREE_FUSED_BUILD`）工作樹的靜態審查結果（未執行任何測試或遠端操作）：

### 一、可行動問題（依優先序，區分 Bug 與可選改進）

**1. [Bug] `N = 32` 時有號左移溢位風險**
- **位置**：[ax_btree_search.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_search.py#L54) `_tree`
- **問題**：`u = tl.arange(0, N)` 與常數 `1` 皆為有號 `tl.int32`，`bit = (1 << u).to(tl.uint32)` 在 `N = 32, u = 31` 時會先執行有號 `1 << 31` 溢位再轉型，依賴底層編譯器二補數捲繞行為。
- **重現／證偽**：呼叫 `build_trees(..., nodes=32, fused=True)` 並使第 31 號節點參與祖先位元遮罩計算（或檢查 Triton/PTX IR 是否對有號 `i32` 執行 `shl`），比對 `anc[:, 31, :]` 與 `anc[:, :, 31]` 是否與 `beam_tree_batched` 一致。
- **最小安全修正**：於移位前先轉為無號型別：
  `bit = tl.full((N,), 1, tl.uint32) << u.to(tl.uint32)`

**2. [可選改進] `_expand` 載入轉移分數缺少 `mask=valid`**
- **位置**：[ax_btree_search.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_search.py#L21) `_expand`
- **說明**：目前因 `edge` 以 `other=0` 載入且 `col % 16 < 16`，無效 lane 仍落在 `transitions[b]` 範圍內；加上 `mask=valid, other=0.0` 可避免日後調整 `W` 或 `edge` 遮罩時產生越界讀取。

**3. [可選改進] `_tree` 明確對齊 `root` 與 `cand` 型別**
- **位置**：[ax_btree_search.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_search.py#L39) `_tree`
- **說明**：當 `cand_ids` 為 `int32` 時，`tl.where(u == 0, tl.load(root + b), token)` 會先升為 `int64` 再由 `tl.store` 截斷寫回 `int32`。改為 `tl.load(root + b).to(token.dtype)` 可與 [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L163) 的 `anchors.to(picked.dtype)` 語意一致。

### 二、高價值後續建議（速度／穩定性）

- **效能與驗證**：依回報數據，B4、32 節點下融合搜尋僅節省約 `0.29 ms`（對比目標圖約 `96 ms`，占比 `< 0.3%`）。高價值後續應先完成計畫中的四組配對伺服器實測（[bench_tendem.py](../../benchmarks/sglang/bench_tendem.py)，`fixed` 與 `stream`，每輪 72 筆新 prompt），確認無端對端回退；若需再壓縮建樹開銷，可評估將前置的 [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L235-L239) `lattice_logc_batched` 一併併入融合路徑以減少零碎 PyTorch kernel。

### 三、是否適合在已量測配對上自動啟用？

- **結論**：修正第 1 項 `tl.uint32` 左移後，**在已量測配對（SM110、Torch 2.14.1、Triton 3.8，`B ∈ [2, 8]`、`N ∈ {16, 32}`、15×16 未剪枝晶格）上可安全自動啟用**。`can_fuse_search` 已嚴格限制裝置能力、形狀、stride、`lmax >= 15` 與 `not chain_first`，且其餘介面與 `BatchedLatticeBuilder`／`fc1_branch64.py` 契約一致；惟因端對端收益極小，維持預設關閉直至四組配對實測完成亦屬穩妥。
