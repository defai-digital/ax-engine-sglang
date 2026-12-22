**建議：** 值得做，但範圍要很小，而且預設關閉。這項改動最多只省下 116 ms 週期的約 0.5%（每層約省 11–13 µs，共 48 層，約 0.5–0.6 ms），比伺服器間約 1% 的差異還小。所以只能接受逐位元相同的結果。

**最小設計**
- 不改現有的 `diagonal_inverse`、`invert16/32/64`（`fc1_block_inverse.py:11`）。另外新增 `invert16_rows` 和 `invert32_rows`，不做 64 節點版本。
- 另設旗標 `AX_GDN_TREE_INVERSE` 和選擇函式。條件照 `tree_finish_launch`：SM110、16/32 節點、batch 1–8，形狀和 dtype 也相同。`tree_gdn` 與 `tree_gdn_split` 新增一個只能用關鍵字傳入的參數，預設走舊路徑。
- 兩處呼叫保留 `num_warps=4, num_stages=1`，並用測試鎖住。測試也要確認 64 節點、`None`、(10,0)、(11,1)、(12,0) 都回傳 `{}`。

**已確認的問題（讀程式碼）**
1. **共用核心：** `diagonal_inverse` 同時被兩個呼叫端和所有裝置共用。直接修改它會影響 64 節點和其他 GPU。
2. **負零（signed zero）：** 舊寫法 `-sum(where(r==i, a, 0.0))` 會把 `-0.0` 加 `+0.0` 變成 `+0.0` 再取負號，直接載入則會保留 `-0.0`。`_prepare` 可以產生 `-0.0`：祖先位置的 `dot*D` 中，D 下溢成 0，而 dot 是負數，`where` 不會改掉它。基準用 randn 產生的增益差約 −25，幾乎不會下溢，所以篩選大概沒有覆蓋這種情況。
   - 修正：寫成 `-(tl.load(...) + 0.0)`。載入不加 mask，之後照舊執行 `where(r < i, row, 0.0)`。
3. **in-place 讀寫：** 每個 program 只讀寫自己 head 的矩陣，所以不同 program 之間沒有衝突。新增的列讀取發生在所有 store 之前（按程式順序）。

**假設（尚未驗證）**
- 同一 block 內不同 warp 之間的順序，目前只靠 reduction 和 layout 轉換隱含的 barrier 保證。我建議在 rows 版本第一個 store 前加 `tl.debug_barrier()`，或用 SASS 確認那裡已經有 `bar.sync`。
- `+0.0` 可能被編譯器折疊掉；FTZ 行為也可能和舊 reduction 不同。要用服務實際使用的 CUDA 13.0 ptxas 檢查 PTX/SASS，同時確認暫存器數和 spill 沒有變。
- 改 warp 數會改變結果，代表 reduction 的順序和 layout 有關。這一點支持「只在 4 warps 下成立」的結論。

**放行門檻**
- **裝置層：**
  - 擴充 `bench_tree_finish.py`：準備、反矩陣、finish 三步驟加上 X 本身，全部逐位元比對，涵蓋 16 種形狀（16/32 節點 × batch 1–8）× 兩台主機。
  - 輸入要包含對抗性資料：注入 `-0.0` 和 denormal、用大衰減讓 D 下溢、鏈狀、星狀和隨機樹，以及 slot 為 −1。
  - 計時用 CUDA graph 交錯量測三步驟總時間。
- **端到端：**
  - 在 C1/C4/C8 用約 200 個 prompt 比對 greedy 輸出，必須逐 token 相同，接受長度也要相同。
  - 用 nsys 確認反矩陣的總時間有下降。
  - HTTP 吞吐量只當作「沒有退步」的檢查，不能拿來宣稱有提速。

如果對抗性輸入出現任何一個位元不同，就停止這項工作。
