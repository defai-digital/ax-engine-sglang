# 直接比較 SGLang 的 Python 與 Rust 前綴快取

請用繁體中文獨立審查實驗設計。只可閱讀與搜尋列出的檔案。勿使用 shell、
執行測試、修改檔案、連網、查閱其他評審或委派工作。

## 閱讀順序

1. `benchmarks/sglang/bench_27b_nvfp4.py` 的 `launch_config` 和
   `run_fixed_pass`。檢查現有的啟動選項、驗證欄位與輸入重複方式。
2. `benchmarks/sglang/bench_qwen4_dflash2.py` 的 `stream_request`，
   以及 `benchmarks/sglang/compare_27b_runs.py`。
3. `ax-engine-sglang/README.md` 有關前綴快取、追蹤與 GDN 的章節。

## 設計與問題

本機已比對 SGLang 1.0.0 的兩台 Linux Arm64 映像。隨附的 Rust TreeCore
二進位檔和兩個載入器的雜湊均相同。預設啟動記錄顯示找不到 Cargo，退回
Python TreeCore。依該版載入器，設定 `SGLANG_RUST_BUILD_MODE=never`
會先嘗試隨附模組。`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` 可要求
`python` 或 `rust`。記錄會列出 `Tree Core: UnifiedTreeCore` 或
`Tree Core: RustUnifiedTreeCore`，須確認實際使用哪個類別。

我們想知道原本的 AX 使用者會不會受益，限定兩台 Jetson Thor、
同一個 AX 版本、27B NVFP4、8 個槽位、Triton、GDN 的 extra_buffer、
Mamba 追蹤間隔 256、啟用 radix cache，不改取樣、狀態精度與樹的節點數。
考慮 AB/BA 交錯獨立啟動，對照 8 及 128 個輸出 token、有無共用長前綴、
C1 和 C8。除了吞吐、首個 token 和完整輸出外，如何驗證真有快取命中？
哪一種結果才足夠支持更換預設？請區分 SGLang 的快取索引與 AX 的候選樹。

## 回覆格式

限 650 字，依優先順序列出三項最可能讓資料誤導的風險、各自的檢查或
控制方法，最後提出最小可重現的測試矩陣和推薦判準。
