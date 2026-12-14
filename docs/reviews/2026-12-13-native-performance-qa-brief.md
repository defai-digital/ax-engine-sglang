# Rust 與組合語言是否值得用於 AX Engine for SGLang

唯讀設計評審，基準為 `194721900035`。只讀取本儲存庫的已追蹤原始碼與
報告。禁止編輯、啟動測試或推論、連線、讀取私有資料、執行其他評審或
啟動子代理。此任務由 QA panel 發起，請勿再次呼叫 panel。

## 閱讀順序

1. `ax-engine-sglang/pyproject.toml`、`docs/decisions/2026-11-17-maintenance-boundaries.md`
   和 `ax-engine-sglang/ax_engine_sglang/plugin.py`。確認外掛、SGLang、另一個
   Rust/MLX 專案各自的責任。
2. 在 `ax-engine-sglang/ax_engine_sglang/` 中讀取 `ax_chain.py`、
   `fc1_branch64.py`、`ax_btree.py`、`ax_fast.py`、`fc1_fused.py`、
   `ax_norm_fp4.py`。區分初始化、擷取與重播，分辨真正的 CPU 計算、
   GPU 工作、同步、診斷及選用路徑。
3. 查看同目錄的 `defaults.py` 和 `ax_gdn_prefill_graph.py`，對照
   `results/b200_sglang_v1_speed/REPORT.md`、`results/b200_gdn_prefill_graph/REPORT.md`
   與 `results/b200_gdn_prefill_break/REPORT.md`。留意不同版本。
4. 查看 `results/thor_batched_trees/REPORT.md` 的單一用戶端和自適應段落、
   `results/rtx_pro_6000_plan_reuse/REPORT.md` 及
   `results/minimax_thor_speed/REPORT.md` 的 pipeline 與 GPU 分析。

## 回答格式

請用繁體中文，限 800 字左右。逐項判斷 Rust 主機端擴充、CPU 組合語言、
GPU inline PTX 或手寫 SASS 的投資價值。提出最有說服力的反例、優先處理的
一至兩個具體位置、可改變判斷的基準實驗與正確性檢查。列出檔案及行號或
報告段落，區分已量測結果和假設。請勿把 GPU 利用率、CPU 等待、加總的
kernel 時間或歷史版本的表現直接當成新版可加速的比例。
