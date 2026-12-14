# SGLang 1.0.0 樹狀驗證與預填的整合審查

請用繁體中文做獨立唯讀審查。只閱讀與搜尋下列檔案，勿使用 shell、執行
測試、修改檔案、連網、查閱其他評審或委派工作。不要預設外部套件的內部
實作。需要額外查證時，請明確寫出待查的介面或不變量。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/fc1_branch64.py` 的 `_tree_bound`、
   `_tree_plan`、`_run_tree_verify` 與同目錄 `worker_gen.py` 的交接。
2. 同目錄 `ax_gdn_prefill_graph.py` 的 `supported`、`_patch_backend`、
   `GDNPrefillGraphMetadata` 及 `defaults.py` 的 `_plan_gdn_prefill_sm100`。
3. `ax-engine-sglang/tests/test_branch_state.py`、
   `ax-engine-sglang/tests/test_gdn_prefill_graph.py`、
   `ax-engine-sglang/tests/gpu_gdn_prefill_graph.py`。

## 待決定的事

請找出最可能導致靜默錯誤的具體案例。特別注意排程重疊、取消和重新
分配同一請求槽位，或預填圖在同一 bucket 混合有無前綴的請求。區分
預設執行路徑與明確啟用的實驗功能。指出哪一個案例仍欠缺驗證，現有的
測試實際能排除哪些風險。若未找到問題，請直接說明。

## 回覆格式

限 800 字。依嚴重程度列出最多三個問題，附函式、必要前提、觸發步驟、
可觀測的錯誤結果及最低成本的驗證方法。最後說明是否需要調整預設設定。
