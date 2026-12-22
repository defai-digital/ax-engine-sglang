**結論：** 我同意把它作為 opt-in 發佈，但端到端證據補齊前不要設為預設。kernel 層的證據在策略涵蓋的形狀內是完整的。`gpu_thor_bf16.py` 檢查了 M 從 1 到上限加 1 的每一個值、graph replay，以及每列與 M=1 stock 的比較，所以不管 tree 寬度是 8、16 還是 32，只要 m≤256，結果都是位元相同。Qwen4 和 Tendem 兩條路徑的分隔有四層：`config.validate` 互斥、`compat`/`doctor` 綁定版本、`defaults` 互斥、`_installed` 加上 `_ax_thor_tiles_installed` 鎖定。這部分沒有發現漏洞。下面三點都不會造成錯誤輸出。

**1. 事實：配對只核對 config.json，沒有核對配對記錄。**
- 位置：`defaults.py`，`_plan_thor_bf16_tiles`。
- 問題：`plan()` 有拿到 `pairing` 參數，這裡卻沒有使用。任何 producer 字串相同、5 層、hidden 5120、block 8 的 NVFP4 草稿都會通過。即使記錄寫的是 8，也會以 16 啟動。
- 測試：分別傳入 `pairing={"block_size": 8}` 和 `pairing=None`，預期都拋出 `LaunchConfigError`。
- 最小修正：旗標開啟時，要求記錄的 block 為 16，並核對 target 和 runtime。

**2. 假說：新 tile 在冷啟動時才編譯。**
- 位置：`ax_thor_bf16.py`，`_choose_config`。
- 問題：新增的四組 tile 會讓 Triton 依 M 的特化產生額外的編譯版本。eager 呼叫（draft extend、chain round、prefill 尾段）如果在暖機後才第一次遇到某個形狀，會在量測期間編譯，配對冷啟動的結果因此會偏。
- 測試：用全新的 `TRITON_CACHE_DIR` 跑到暖機（index 0–7）結束後記下 cache 項目數，量測後再比一次，應該沒有新增。
- 修正：在 `load` 包裝裡預先編譯，或擴大暖機範圍。

**3. 事實：server 無法證明實際用了哪些 tile。**
- 位置：`_choose_config`。
- 問題：每個 process 只記一次 log，內容是策略名稱。target 和 draft 共用同一個 patch，所以 server 實際用到的形狀，可能和兩次 sweep 量的 16 個形狀不一致。
- 修正：在 graph capture 結束時記錄 `(m, n, tile)` 的計數，並與 sweep 的形狀清單比對。
- 測試：用 4 和 8 個 slot 的 server log，對照 `tendem_tiles` 的輸出逐一核對。

**發佈 opt-in 需要的證據：**
- 用安裝好的 wheel，在 4 和 8 個 slot 下各做配對冷啟動，兩種順序都要跑，每組約 200 個 prompt。
- 每個 prompt 的 token ID 都要和 tiles 關閉時相同。
- 以平均請求時間判斷，不看 tok/s。
- 任何一格都不能慢於伺服器之間約 1% 的差距；增益隨負載變化的情況要逐格寫進文件。
- 單獨量的 kernel 時間不能拿來推論端到端效果。

**殘餘風險：** 位元相同只在目前的映像上驗證過。torch 和 Triton 有釘版本，但 ptxas 和驅動沒有；重新安裝映像後，要重跑 `gpu_thor_bf16.py --tendem`。
