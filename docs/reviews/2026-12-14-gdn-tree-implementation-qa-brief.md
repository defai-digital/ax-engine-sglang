# SGLang 1.0.0 的 AX 批次樹與 GDN 預填程式碼評審

請獨立檢查工作目錄的程式碼。只讀取下列檔案，不修改檔案、不執行命令或測試、不連線到主機，
不讀取其他人的評審，也不啟動其他代理。請使用相對於儲存庫根目錄的路徑和行號。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/` 的 `worker_gen.py`、`fc1_branch64.py`、
   `ax_fast.py`、`ax_btree.py`，再讀 `ax-engine-sglang/tests/test_branch_state.py` 與
   `test_btree.py`。檢查單筆及批次路徑的 KV 規劃、位置、長度上界、遮罩和選樹結果。
2. 同個套件的 `ax_gdn_prefill_graph.py` 和 `defaults.py` 的 `_plan_gdn_prefill_sm100`，
   以及同個測試目錄的 `test_gdn_prefill_graph.py` 和 `gpu_gdn_prefill_graph.py`。
   檢查原生後端委派、填充列和共用狀態池。
3. `benchmarks/sglang/bench_27b_nvfp4.py` 和 `ax-engine-sglang/tests/test_bench_27b_nvfp4.py`。
   檢查固定分組的比較方法。

## 上游版本與驗證範圍

- 只支援 SGLang 1.0.0。DFlash 在這輪配置 KV 時依請求順序產生 CPU 端的
  `nxt_kv_lens_cpu`。沒有 CPU 長度鏡像時，上游也把它交給 `RunnerIds.plan` 做容量規劃。
  Triton 使用裝置上的實際長度建立遮罩索引，會複製整個自訂遮罩到預先配置的緩衝區。
  `RunnerIds.plan_uniform_extend` 以固定欄數取回虛擬 KV 位置，按需轉換實體位置。
  草稿輸入的 positions 是每筆前綴加上從零開始的欄號，長度為批次乘以草稿區塊長度。
- SGLang 的 GDN 後端會在一般前向傳遞清空圖的 metadata，並透過
  `_prefill_graph_cache_indices` 和 `_fill_prefill_graph_metadata` 更新擷取和重播時使用的資料。
  本版保留 SGLang 的預填圖設定，SM100 上 AX 的 FlashInfer 圖需自行開啟。
- 實測環境為兩台 SM110 Jetson Thor，Qwen3.8-27B NVFP4 搭配 DFlash2 與 Triton。
  SM110 能執行真實的 GDN 圖控制流程和卷積，測試會替換僅適用於 SM100 的最後一次 FlashInfer 呼叫。
  不得據此推斷 B200 的數值一致性或加速比。對照組為 `194721900035`，測試期間同一原版
  在 C8 有一次重新啟動後出現一筆首個 token 不同。固定分組與連續補入請求會分開報告。

## 回覆格式

請以繁體中文作答。先給合併建議，再按嚴重程度列出最多四項可重現的錯誤或風險。
各項請寫明檔案、觸發條件、預期與實際結果、最小修正和對應測試。明確區分直接從程式
證實的問題與需另行驗證的假設。若無重大問題，請指明仍欠缺的必要證據。全篇限 900 字。
