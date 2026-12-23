1. **包裝**：`ax_verify_combine.py:50` 僅補模組屬性，預先導入會漏；`:32` 僅讀 `kwargs`（缺 `upstream/v101/` 無法核對）；`:48` 未指定裝置。
2. **預設**：`defaults.py:863-875` 正確，但配 `AX_ALLOW_UNTESTED_SGLANG=1` 跑舊版會於 `ax_verify_combine.py:46,50` 失敗；`config.py:257-292` 未擋 `verified` 並用。
3. **Ring**：`plugin.py:32-34` 僅於 `DFLASH.handle_server_args` 內 `override(False)` 即還原；缺 `upstream/v101/` 無法確認他處是否重讀。
4. **測試**：`test_verify_combine.py:47-60` 缺重複 `install()` 與無 CUDA；`test_defaults.py:643-685` 缺非 GDN 與 `verified`；`test_maintenance.py:530-558` 僅 mock。

結論：可以合併（建議補齊測試並於 SGLang 1.0.1 實機確認無他處重讀 ring 變數）。
