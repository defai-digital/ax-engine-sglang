# SGLang 1.0.1 移植：第一次上 GPU 之後的修正

請獨立做唯讀評審。不修改檔案、不執行測試、不連線、不啟動伺服器或代理，也不讀 `docs/reviews/` 內的
其他評審。這個分支（未提交，看 `git diff`）把 AX 外掛從 SGLang 1.0.0 移到 1.0.1。其他部分已經評審過，
這次只看第一次在 GPU（RTX PRO 6000、Jetson Thor）上執行後才改的三處，以及對應的測試與文件。

上游離線副本在 `results/sglang_1_0_1_port/raw/upstream/`（Git 忽略）：`v100/` 是舊版，`v101/` 是新版，
`kernels_ops/` 是 `sglang/kernels/ops`。

## 閱讀順序與背景

1. `ax-engine-sglang/ax_engine_sglang/ax_gdn_qkv_prepare.py`。Triton 3.9 移除了 block pointer，所以核心改用
   一般的位址計算。`fusable()` 只放行完整的 tile。GPU 測試 `tests/gpu_gdn_prefill_graph.py` 的
   `check_prepare()` 在 1、15、16、17、511、4,096 個 token 上與 SGLang 逐位元相同。
2. `ax-engine-sglang/ax_engine_sglang/auto.py`。在 Thor 上，`--ax-auto` 沒有設定 `MAX_JOBS` 時設為 4，因為
   FlashInfer 預設每個 CPU 核心開一個編譯工作，實測單一 `cicc` 用到 3.4 GB，而 Thor 的 CPU 與 GPU 共用記憶體。
3. `ax-engine-sglang/ax_engine_sglang/config.py` 的 `nvfp4_parity_rows`，現在只接受 0、1、2、4、8。實測在
   新版環境（PyTorch 2.15.0+cu134）以 12 或 16 列呼叫 FP8 投影時會走 `torch._scaled_mm`（cuBLASLt），同一列放在
   不同位置，每約十萬個元素有一個不同；舊版環境沒有這個情況。4 與 8 列走 SGLang 自己的核心，沒有差異。
   呼叫端在 `ax_nvfp4_verify.py`，測試在 `tests/test_nvfp4_parity_rows.py` 與 `tests/gpu_nvfp4_parity_check.py`。

## 要回答的問題

1. 改寫後的核心，在 `fusable()` 放行的所有輸入上，是否一定不會讀寫超出範圍、整數溢位或順序錯誤？
2. `MAX_JOBS` 設定的時機是否早於任何 FlashInfer 編譯，且能傳到排程器子行程？是否會影響不該影響的使用者？
3. 列數 1、2、4、8 在所有 FP8 投影形狀上，是否真的都不會落到 cuBLASLt？例如
   `kda_kernels/sm120_fp8.py` 的表沒有列出的形狀、沒有 CUTLASS 標頭檔的環境，以及 lm_head。
4. 預設值 0 的路徑（固定 tile 的 Triton GEMM）是否仍完全不經過 cuBLASLt？
5. 文件對這三處的描述是否與程式相符？

## 回覆格式

用繁體中文，最多 700 字。依嚴重程度列出問題，每項要有相對路徑與行號、觸發條件、可觀察的錯誤、最小修正
和驗證方式，並標明「已在原始碼證實」或「推測」。查過而沒有問題的題號也請列出。沒有把握就說沒有把握。
