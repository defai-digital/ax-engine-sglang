### 審查發現（依嚴重程度）

1. **高：`fc1_conv.conv` 缺乏負 slot 防護**（[fc1_conv.py](../../ax-engine-sglang/ax_engine_sglang/fc1_conv.py#L17-L32)）
   - **核心行為**：`Slot` 與 `ISlot` 未檢查 `< 0`；來源或目的 slot 為 `-1` 時會越界讀取 `CS` 或越界寫入 `IW`（記憶體毀損／非法存取）。
   - **服務現況**：單筆路徑僅在 `bs=1` 實請求執行，正常不會產生 `-1`；僅直接呼叫或單筆補齊列會觸發。
   - **最小測例**：以 `sentinel[1:]` 傳入 `Slot=[-1]` 或 `ISlot=[-1]` 呼叫 `conv`，觀察 `sentinel[0]` 被改寫或 CUDA 報錯。
   - **修正**：比照 `_conv` 加上 `slot_raw >= 0` / `dst_raw >= 0` 防護，或直接與 `_conv` 共用核心。

2. **中：卷積與 snapshot 對多張量假設連續記憶體**（[fc1_conv.py](../../ax-engine-sglang/ax_engine_sglang/fc1_conv.py#L21-L31)、[ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L24-L40)、[ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L185-L186)）
   - **核心行為**：`W`、`B`/`Bias`、`CI`、`Slot`、`ISlot` 均以固定 stride `1` 或 `4` 計算偏移；傳入非連續視圖會靜默讀寫錯位。
   - **服務現況**：權重、bias 與 `ctx.cidx` 為連續張量，SGLang 索引多為 `[:bs]` 連續切片，目前服務不易觸發，但缺少契約保護。
   - **最小測例**：將 `weight = torch.randn(4, C, device='cuda').t()` 或 `slots[::2]` 傳入 `TKB.tree_conv`，輸出與參考實作不符。
   - **修正**：於 `tree_conv` / `conv` / `snapshots` 入口對 `weight`、`bias`、`cidx`、`slots`、`inter_slots` 做 `.contiguous()` 或顯式傳入 stride。

3. **低：`_conv` 遇補齊列仍寫出 `Y` 且在 `slot_raw < 0, dst_raw >= 0` 時寫入 `IW`**（[ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L24-L41)）
   - **核心行為**：`slot_raw` 被 `clamp` 至 `0`；若 `dst_raw >= 0` 會把 `CS[0]` 寫進 `IW[dst]`，且一律寫出 `Y[pid]`。
   - **服務現況**：CUDA-graph 補齊列兩索引皆為 `-1`，且 `out` 為新配置緩衝區不會被讀取，服務無實害。
   - **最小測例**：`Slot=[-1]` 搭配 `ISlot=[1]` 呼叫 `TKB.tree_conv`，`IW[1]` 會被非零資料覆寫。
   - **修正**：在 `_conv` 開頭若 `(slot_raw < 0) & (dst_raw < 0)` 直接 `return`，`IW` store 遮罩改為 `m & (slot_raw >= 0) & (dst_raw >= 0)`。

4. **契約確認：in-place 提交安全**（[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L221-L290)、[ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L187-L205)）
   - `track_checkpoint` 先於 `slots -> slots` in-place 覆寫執行；`_snapshots` 與 `snapshots` 對 `u < 0`、`slot < 0`、`dst < 0` 均提前 `return`。只要服務保證同一批次內有效 `working` slot 互異且不與他請求的 `track` slot 重疊，即無資料競爭。

---

### 最值得測量的效能改動

將 `fc1_conv.conv` 與 `ax_btree_kernels._conv` **整併為共用核心，並將 grid 從 `(B * N, cdiv(C, 256))` 改為 `(B, cdiv(C, BC))`（每 CTA 迴圈處理同請求的 `N=16/32` 個節點）**：
- 對 `C=10240`、`B=1..8`、`N=16/32`，可將 `W`（80 KB）、`Bias`（20 KB）、`CS[slot, :, 0:3]`（60 KB）與重複祖先 `X[b]` 的全域記憶體讀取從最多 `N` 次降為 `1` 次，同時保有 `j=0..3` 完全相同的 FP32 累加順序與 BF16 輸出／視窗位元，並統一修補單筆負 slot 防護與維持跨架構相容。

**放棄條件**：在 SM110 上實測 `B=1..8`、`N=16/32`、`C=10240` 時，若因 `B=1` 並行度下降（如 `B * (10240/BC)` 無法填滿 SM）或暫存器／shared memory 壓力導致 kernel 延遲未見顯著改善（低於 5% 或反慢），或任何情境出現 BF16 輸出／視窗位元差異，即放棄此改動。
