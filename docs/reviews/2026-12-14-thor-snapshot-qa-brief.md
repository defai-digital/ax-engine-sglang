# Thor 上 GDN 接受路徑的狀態寫回

請用繁體中文獨立審查。僅可閱讀、搜尋下列儲存庫檔案，不得寫檔、連網、執行
shell 或測試、檢視其他評審或委派工作。以下為設計問題，尚未決定要採用哪個改動。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/fc1_fused.py` 的 `snapshots`、
   `track_checkpoint` 及 `fused_commit`。再看同目錄的
   `ax_btree_kernels.py` 的 `_snapshots` 與 `snapshots`，以及
   `fc1_branch64.py` 的 `_run_tree_verify` 及兩處 `spec_steps`。
2. `ax-engine-sglang/tests/gpu_btree_kernels.py` 的狀態與檢查點對照。
   `benchmarks/sglang/bench_tree_finish.py` 只涵蓋 GDN 產生輸出與中間結果。
3. `ax-engine-sglang/ax_engine_sglang/defaults.py` 的 SM110 條件及
   `ax-engine-sglang/README.md` 的狀態池和啟用條件。

## 待評估改動

目標為 SGLang 1.0、Jetson AGX Thor 120W、SM110、Qwen3.8-27B NVFP4、
48 層 × 48 heads × 128 × 128 FP32 狀態，16 或 32 節點，單筆至八筆請求。
嘗試更改 Triton 寫回的 32×32 分塊或 grid 排列，讓同一 head 的相鄰區域
一起處理。也在考慮當 accept_index 的第二維最多 16 時，保留 16 個路徑位置
做乘積。嚴格保留 input_precision='tf32x3'、舊狀態、追蹤與取消語義。
所有輸出與狀態都要逐位相等。已有開關 AX_GDN_TREE_FINISH 僅調整先前最後
投影的啟動設定。請特別留意兩套 kernel 的索引公式、負值、padding、in-place、
track slots 與寫入次序。

## 回覆格式

最多 800 字。請指出最可能有效且易於驗證的改動，列出具體程式位置、
不應修改的條件、最小反例或應補的檢查。區分程式可證明的事實及須實測的推測。
若建議不做，也請提出會改變判斷的量測結果。
