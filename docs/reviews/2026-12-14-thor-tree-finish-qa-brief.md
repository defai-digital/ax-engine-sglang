# 在 Thor 上加速 SGLang 1.0 樹狀驗證

請獨立協助改進 ax-engine-sglang。全程唯讀，不要執行 shell、寫檔、測試、連網、
讀其他評審或啟動其他代理。可用檔案閱讀和搜尋工具。請提供可直接實作的具體建議，
由主程式開發者在兩台 Jetson AGX Thor 實測。若無法讀檔請清楚說明，切勿猜測。

## 閱讀順序

1. 讀 `docs/reports/data/2026-12-14-thor-tree-verify/gdn-tuning.json` 和 `builder.json`。
   測量使用 Qwen3.8-27B NVFP4、DFlash2、SM110、BF16 KV、FP32 GDN state、CUDA Graph。
   完整服務的第一輪實驗只含建樹和同步改動。兩台 Thor 並行 2–8 的吞吐增長約 2–3%。
   此處的 GDN 是新增的獨立核心測量。另有 8 客戶端測試，8 token 短請求首 token 的
   中位數從約 370 ms 升至 395 ms，p95 約 1090 ms，正加樣本復測。
2. 讀 `ax-engine-sglang/ax_engine_sglang/` 中的 `ax_gdn_verify_tiles.py`、
   `fc1_fused.py`、`tree_kernels.py`、`ax_btree_kernels.py` 和 `fc1_block_inverse.py`。
   檢查僅把最後一道 GDN 核心改為四個 warp 的適用條件、資料布局、圖捕捉、精度。
   判斷是否值得另測 BV=128 或其他更有效的改進。切勿接受犧牲準確度的方案。
3. 讀同目錄的 `fc1_branch64.py`、`ax_btree.py`、`ax_fast.py`。核對
   `results/sglang_v1_tree_thor_2026-12-14/raw/upstream/` 的 `dflash_worker_v2.py`
   第 4494–4552 行、`scheduler.py` 第 5385–5450 行和 `overlap_utils.py` 的 publish。
   這些上游安裝檔僅供離線評審，未納入 Git。留意長度發布與草稿 KV 寫入順序。
4. 讀 `ax-engine-sglang/tests/` 的 `test_branch_state.py`、`test_gdn_verify_tiles.py`、
   `gpu_btree_kernels.py`。用現有測試判斷缺口。必要時參考
   `benchmarks/sglang/bench_27b_nvfp4.py` 和 `benchmarks/sglang/axprof.py`。

## 回覆格式

用繁體中文，最多 900 字。先列需要在合併前修正的可達錯誤及證據，再列兩個最有價值的
後續加速實驗，附相對路徑與行號、實作要點、可證偽的對照測試與停止條件。至少一項可
直接在現有硬體以半小時實證。分清單一核心與端到端效果，標明推測，沒有錯誤時請直說。
