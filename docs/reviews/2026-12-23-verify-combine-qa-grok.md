先依閱讀順序核對包裝核心、預設條件與 ring 覆寫範圍，只記錄能對上檔案與行號的問題。

接下來對照測試、SGLang 的 combine 核心，以及草稿 KV ring 在覆寫區塊之外是否還會被讀取。

1. 顯式 `AX_VERIFY_COMBINE=1` 時，`config.py:237` 只讀旗標，`validate`（258 起）不擋非 `(10,0)` 與 parity。`plugin.py:160-162` 仍安裝；`ax_verify_combine.py:48-49` 在非 `(10,0)` 直接 raise，伺服器無法啟動。parity 下會改 fp32 加總。

2. 預設 `defaults.py:872-875` 與 install 的 `(10,0)` 一致。會讓伺服器無法啟動的是顯式旗標配非 B200。

3. `plugin.py:33-34` 蓋住 `speculative_hook.py:1328` 這次解析。未見區塊外再讀該變數並啟用 ring。

4. 缺：`_install_fixes` 接線（`test_verify_combine.py:62-64` 只測旗標）；parity／非 SM100 的顯式拒絕（`test_defaults.py:672-684` 只測預設不寫入）；真實 ring 解析（`test_maintenance.py:546-553` 用假 handler）。

結論：必須先在 `validate` 拒絕非 `(10,0)` 與 parity 下的 `AX_VERIFY_COMBINE=1`，並補上上述測試。

審查結論不變：必須先在 `validate` 拒絕非 `(10,0)` 與 parity 下的 `AX_VERIFY_COMBINE=1`，並補上安裝接線、顯式拒絕與真實 ring 解析測試。工作區未改動。

背景搜尋已結束，審查結論不變：必須先在 `validate` 拒絕非 `(10,0)` 與 parity 下的 `AX_VERIFY_COMBINE=1`，並補上安裝接線、顯式拒絕與真實 ring 解析測試。
