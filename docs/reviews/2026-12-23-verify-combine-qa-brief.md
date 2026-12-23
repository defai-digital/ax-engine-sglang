# 審查：B200 chain verify 四線程合併核心，以及自動啟用的草稿 KV ring

唯讀審查，請不要修改檔案。用繁體中文回答，400 字以內。只列出你能指出檔案與行號的問題。

## 背景

- AX Engine 1.1.0 對應 SGLang 1.0.1。B200 在八個用戶端時比前一版慢約 7%，原因是 SGLang 的 `_verify_combine_stage2`
  以 `num_warps=1` 編譯，把每個草稿 token 都展開。改用四個 warp 後，伺服器中的時間由 111 µs 降到 13.3 µs，
  速度比前一版快約 4%。這改變 fp32 的加總順序。
- SGLang 1.0.1 把 `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING` 的預設改成 True，並在草稿注意力後端為 `trtllm_mha`、`fa3`、`fa4`
  時自動啟用。tree 路線不支援它，所以原本無法啟動。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/ax_verify_combine.py`
2. `ax-engine-sglang/ax_engine_sglang/defaults.py`：`_plan_gdn_verify_sm100`
3. `ax-engine-sglang/ax_engine_sglang/plugin.py`：`TreeSpec.handle_server_args`、`_install_fixes`
4. `ax-engine-sglang/ax_engine_sglang/config.py`、`doctor.py`：`AX_VERIFY_COMBINE`
5. `ax-engine-sglang/tests/test_verify_combine.py`、`test_maintenance.py`、`test_defaults.py`
6. SGLang 原始碼：`upstream/v101/sglang/kernels/ops/attention/verify_splitkv.py`（如果目錄存在）

## 要回答的問題

1. 包裝核心的方式會不會漏掉某個呼叫路徑，或在不該套用時套用？
2. 預設條件（只有 `(10, 0)`、沒有 `AX_CHAIN_ATTN`、不在 parity 模式）是否正確？有沒有會讓伺服器無法啟動的組合？
3. `ring.override(False)` 的範圍是否足夠？SGLang 在這個區塊之外會不會再次讀取該變數並啟用 ring？
4. 測試缺少什麼？

最後一行寫結論：可以合併，或必須先修改什麼。
