### 最可能有效且易於驗證的改動

1. **優先驗證：重排 `snapshots` / `_snapshots` 的 grid 維度（維持 `32×32` 分塊）**
   - **程式位置**：[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L100-L124)（`snapshots` 與 L278、L296 呼叫）及 [ax_btree_kernels.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L150-L199)（`_snapshots` 與 `snapshots`）。
   - **原因**：目前兩套 kernel 皆以 `program_id(0) = lh`（`48×48 = 2304`）、`program_id(1) = ik_tile (0..3)`、`program_id(2) = q / bq`，使同一 `(l, h)` 的 16 個 `32×32` tile 相隔 2304 個 CTA 排程，無法在 L1/L2 重用 `G/A/K/V/Path`。將 `ik_tile` / `iv_tile`（或含 `which`）移至 `program_id(0)`、`lh` 移至外層，算術與 `tf32x3` 歸約完全不變，最易通過逐位相等檢查。
   - **進階分塊**：在 grid 重排後，可實測放大 tile（如 `64×64` 或 `64×32`）以減少 CTA 數與 `K/V/G/A` 重複載入，但需確認暫存器不溢位且 `tl.dot` 與原 `32×32` 逐位相等。

2. **次選（限 `accept_index.shape[1] <= 16`）：縮減路徑維度 `t` 為 16**
   - **程式位置**：`fc1_fused.snapshots` L112–120、`ax_btree_kernels._snapshots` L171–183 的 `t = tl.arange(0, 32)`；上限由 [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L144) 與 L224 的 `spec_steps = min(w.block_size - 1, n - 1)` 決定（當 `FC1_DRAFT_BLOCK <= 16` 時 `BS <= 16`）。
   - **做法**：改為 `BT: tl.constexpr = 16 if BS <= 16 else 32`（不可影響 `BS > 16` 如 24/32 的情境），可減半 `K/V/G/A` 載入與 `tl.dot` 次數，但**不減少** `S` 與 `Out` 流量。

---

### 不應修改的條件與關鍵不變量

- **數值與 `int64` 索引**：嚴格保留 `input_precision='tf32x3'`，以及 `(lh // GH).to(tl.int64)`、`Slot`/`InterSlot` 轉 `int64`（27B 48 層下 `l * OS0` 會超過 `int32` 上限）。
- **負值與 padding 防護**：
  - `_snapshots` 的 `(u < 0) | (slot_raw < 0) | (dst_raw < 0)` 提前返回與 store mask 不可移除（CUDA graph 填充列 `slot=-1` 依賴此保護）。
  - `ids = tl.where(flat >= 0, flat - b * NN, -1)` 不可對 `-1` 減去 `b * NN`；`t < BS` 遮罩為 `-1` 使 `on=False`。
  - 若未來將 `last` 與 `track` 合併為單一迴圈，不可因其中一方 `u < 0` 而略過另一方。
- **In-place 與寫入次序（`AX_SSM_POSITIONS`）**：[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L245-L282) 必須先以 `track_checkpoint` 讀取舊 `t[:, slots]` 寫入 `track_slots`，再執行 `last` 就地覆寫 `t[:, slots]`（`OS2=0`）。`S` 與 `Out` 別名時，每個 `(iv, ik)` tile 僅能讀寫自身對應元素。
- **開關邊界**：`AX_GDN_TREE_FINISH`（[ax_gdn_verify_tiles.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py#L37-L47)、[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1072-L1076)）僅控制 `tree_gdn` 的最終投影啟動參數，與寫回 kernel 無關。

---

### 應補的檢查與最小反例

- [tests/gpu_btree_kernels.py](../../ax-engine-sglang/tests/gpu_btree_kernels.py#L27) 目前僅測 `LAYERS=2`、`steps=8/16`，且 [bench_tree_finish.py](../../benchmarks/sglang/bench_tree_finish.py#L45-L59) 完全未涵蓋 `snapshots` / `_snapshots`。應補：
  1. **`LAYERS=48, GH=48` 測試**：驗證 `l * OS0` / `l * SS0` 在大步幅下無 `int32` 溢位。
  2. **`BS=16` 與 `BS=24` 邊界對照**：驗證 `BT=16` 在 SM110 `tf32x3` 與原 `BT=32`（補零）是否逐位相等，以及 `BS > 16` 正確回退 `BT=32`。
  3. **最小反例**：單批混用 `slot=-1`（padding）、`track=-1`（未跨 checkpoint）、`track == last`（checkpoint 恰好在最後接受節點），確認 `track_checkpoint` 後再就地寫回 `last` 與基準逐位一致。

---

### 可證明的事實 vs 須實測的推測（及放棄判據）

- **程式可證明**：每層每 head 狀態讀寫 `S` 與 `Out` 固定為 `128×128×4B × 2 = 128 KB`（48L×48H×8 請求 ≈ 2.4 GB），`t=16` 不會減少該主流量；純 grid 重排（維持 `32×32`）不改變任何浮點運算次序。
- **須實測的推測**：Thor 120W 上 `snapshots`/`_snapshots` 究竟受制於 DRAM 頻寬還是大量小 CTA 的排程/L2 未命中，以及 `BT=16` 或 `64×64` 在 SM110 上 `tf32x3` 是否保持逐位相等。
- **建議不做的量測條件**：先為 `snapshots`/`_snapshots` 補上 48L×48H、B=1..8 的獨立微基準；若實測顯示寫回已接近 DRAM 頻寬上限（或佔單輪 verify+commit 總時間 `< 1–2%`），且改動僅帶來 `< 5%` 寫回加速或破壞逐位相等，則不應採用。
