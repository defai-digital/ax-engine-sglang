# SGLang 1.0.0 預填與批次樹效能設計評審

唯讀評審。只讀取本儲存庫指定的程式與報告。不要修改檔案、執行測試、連線到主機、
執行其他評審或讀取其他評審的答覆。請就 `194721900035` 的設計獨立判斷。

## 閱讀順序

1. `results/b200_sglang_v1_speed/REPORT.md`、`results/sglang_v1_stock_vs_ax_thor_2026-12-10/REPORT.md`、
   `results/thor_batched_trees/REPORT.md` 中的批次節點量測。
2. `ax-engine-sglang/ax_engine_sglang/` 裡的 `ax_gdn_prefill_graph.py`、
   `ax_gdn_verify_views.py`、`defaults.py`、`plugin.py`、`fc1_fused.py`。
3. 同目錄的 `worker_gen.py`、`ax_chain.py`、`fc1_branch64.py`、`ax_fast.py`、
   `ax_btree.py`，以及 `ax-engine-sglang/tests/{test_gdn_prefill_graph,test_btree,gpu_btree_kernels}.py`。

## 待評估的方案

SGLang 1.0.0 透過 backend.state_pool 和 state_layer_cache(layer.layer_id) 取得線性層狀態。
原生 GDN 已有 Triton 預填擷取與 metadata 初始化、更新及 eager 清除。考慮只在
SM100 目標模型、連續 fp32 池、無額外 checkpoint、無 MIS 的 FlashInfer 預填走 AX，
保留原生選路和時序。使用上游 slot 轉換及分層路由。檢視截短輸出、填充列與重播。

批次樹目前每輪在建樹後阻塞讀取精確前綴。考慮在草稿計算前排入小型非同步 D2H、
在 target 規劃前等待該次複製就緒，保留 FlashInfer 要求的精確偏移。
另一方案是在完全不讀 CPU 長度的 Triton 路徑使用安全上界與 GPU 實際偏移。
審查可能的資料競爭、序列重排、回退與正確性檢查。評估哪些運算更值得優先量測。

## 回覆格式

用繁體中文寫結論和最多四項依風險排序的發現，每項列程式位置、修正與驗證方式。
區分直接觀察與推測。列明可推翻建議的測試。不得將歷史結果當作新版加速幅度。
