## 結論

沒有讀到已能證明的阻斷性錯誤，但 inverse 有一項應該在硬體驗證前補上的讀寫順序風險。兩條新路徑我都建議維持 opt-in。本次只讀程式碼，沒有執行測試。

## 發現

**1. 跨 warp 的原地讀寫風險（程式碼已確認缺少同步；是否真的發生仍屬假設）**
- `fc1_block_inverse.py:94` 每一輪都從 global memory 重新讀整列，再由 `:111-114` 原地寫回。
- 舊 kernel 在開頭就一次載入整塊。新 kernel 中，每個 warp 會讀到其他 warp 負責寫的欄位。
- 正確性只靠編譯後 reduction 或 layout 轉換附帶的 `bar.sync`。Triton 不保證 global memory 的先讀後寫順序。N=16 沒有 `tl.dot`，風險最高。
- 偶發的 race 用 bench 抓不到。設計審查建議過加 barrier，實作沒有加。
- **修正：** 在 `_invert_rows` 第一個 `store_block` 前加一行 `tl.debug_barrier()`。另一個做法是用 SASS 證明最後一個 LDG 與第一個 STG 之間有 BAR.SYNC。

**2. 管線比對會蓋掉 X 的差異（已確認）**
- `ax_btree_kernels.py:131-132` 的 `tl.dot(X, …)` 使用預設的 TF32 精度。X 低位元的差異可能在這裡被捨入掉，`values` 和 `o` 卻仍然逐位元相同。
- 目前只有 `check_inverse` 在合成矩陣上比對 X（`bench_tree_finish.py:87-122`）。
- **修正：** 在 `--compare-inverse` 模式下，用包裝函式取代 `fc1_block_inverse.invert_blocks`，在 graph 內把 `X.clone()` 加進結果，直接比對真實 `_prepare` 輸出的 X。

**3. 負零和 denormal 注入測不出問題（已確認，不是錯誤）**
- 最後一步 `inv + eye` 會在所有非對角元素加上 `+0.0`，所以 -0 一律變成 +0，非零值也不受零的正負號影響。
- `(2,0)`、`(3,1)`、`(4,2)` 這幾個注入值也會被非零的和吸收。
- 因此 `:94` 的 `+ 0.0` 多餘但無害，這幾個 trial 不能當成零號語意的證據。
- 真正的風險在 reduction 順序和 layout，這取決於 Triton 和 ptxas 的版本。逐位元相同的結論只對當時的 `compiler_info` 成立，Triton 升級後必須重跑。

**4. 啟用條件與回退：沒有問題**
- `tree_gdn_launch` 只在 SM110、16/32 節點、B1–8 和已量測的形狀下啟用；64 節點和其他裝置走舊 kernel。
- 旗標關閉時，kernel、grid、warp 數都和 `ccc5db3` 相同。

**5. 八槽位選項**
- `run_qwen4_5090.sh:109`：Thor 的 4 槽 `ax-tune` 也新增了 `--cuda-graph-backend-prefill breakable`，變動不只限於八槽。和舊的 4 槽結果比較前，請先確認這是刻意的。
- `bench` 路由設 `QWEN4_TUNE_SLOTS=8` 會跑 C8，但 `bench_qwen4_dflash2.py` 不檢查伺服器的 `max_running_requests`；若伺服器是 4 槽，請求會靜默排隊。**修正：** 開跑前讀 `/server_info` 核對。
- `ab_dflash_draft_vocab.py` 在八槽、C>1 時，full 和 subset 的比對結果會混入批次組成變動的影響。正確性門檻只用 C1。
- `thor-deterministic` 強制使用 4 槽，八槽不會進入 deterministic 模式，這是正確的。

## 剩下的裝置檢查

1. 加上 barrier 和 X 比對後，在兩台主機上重跑 `--compare-inverse`，涵蓋 16 種形狀，並記錄 `compiler_info`。
2. 檢查 SASS 的 BAR.SYNC，以及暫存器用量和 spill。
3. 在真實 48 層管線中逐位元比對中間狀態和 accepted state。
4. C1/C4 的 greedy 輸出 hash 必須完全相同。
5. 八槽：確認 0.60 下確實拿到 16384 個 KV token，並跑 C8 的 A/B/A 比較。
