# SGLang 1.0.1 移植：取樣、量化路徑與安裝

請獨立做唯讀評審。不修改檔案、不執行測試、不連線、不啟動伺服器或代理，也不讀 `docs/reviews/` 內的
其他評審。這個分支（未提交，看 `git diff`）把 AX 外掛從 SGLang 1.0.0 移到 1.0.1，尚未在 GPU 上執行過。
請找出實際能觸發的錯誤，特別是**不會報錯、只會悄悄失效或變慢**的修補。

已定案，不必討論：只支援 SGLang 1.0.1（FlashInfer 0.7.7、PyTorch 2.15.0+cu134）；另有獨立的 Qwen4 build
（`0.5.24.dev1+gcd1dc28`），程式中的 `day0` 分支保留它原本的行為；MiniMax PP EAGLE3 在 1.0.1 上直接拒絕。

上游離線副本在 `results/sglang_1_0_1_port/raw/upstream/`（Git 忽略）：`v100/` 是舊版，`v101/` 是新版。
`sglang/srt` 的目錄直接放在下面，`kernels_ops/` 是 `sglang/kernels/ops`，`flashinfer/` 是 FlashInfer。

## 閱讀順序

外掛檔案都在 `ax-engine-sglang/ax_engine_sglang/`。

1. `ax_dflash_sampling.py`、`ax_dflash_mixed.py`、`ax_eagle_sampling.py`，對照
   `v101/speculative/dflash_utils.py`、`v101/speculative/dflash_sparse_verify.py`、
   `v101/kernels_ops/speculative/dspark/dspark_accept.py`、`v101/layers/sampler.py` 與
   `v101/layers/sampling_renorm.py`。
2. `ax_dflash_draft_vocab.py`、`ax_dflash_kv_graph.py`、`ax_dflash_kv_direct.py`、`ax_dflash_plan.py`，對照
   `v101/speculative/dflash_worker_v2.py`、`v101/speculative/dflash_fused_select.py`、`v101/models/dflash.py`。
3. `ax_nvfp4_verify.py`、`ax_nvfp4_b12x.py`、`ax_nvfp4_humming.py`、`ax_norm_fp4.py`、`ax_verify_attention.py`、
   `ax_minimax_attention_w8a16.py`，對照 `v101/layers/quantization/` 與 `v101/layers/attention/flashinfer_backend.py`。
4. `compat.py`、`config.py`、`doctor.py`、`tendem.py`、`scripts/install.sh`、`ax-engine-sglang/pyproject.toml`、
   `.github/workflows/` 與 `scripts/check_sglang_anchors.py`。
5. `README.md`、`docs/README.md`、`ax-engine-sglang/README.md` 的安裝與升級段落。

## 要回答的問題

1. 聯合 top-k/top-p 過濾在 seed、浮水印、min-p、sampling mask 與稀疏驗證各種批次下，是否和一般解碼的分布一致？
2. 混合貪婪與取樣的批次，是否每列都用正確的規則？略過稀疏驗證是否足夠？
3. 有沒有補丁改到 1.0.1 已不再呼叫的函式，或其他模組早已用名稱匯入舊函式，因而悄悄失效？
4. 量化路徑的輸出型別、bias、SM90/SM100/SM110/SM120 的分派，是否與 1.0.1 原生路徑一致？
5. 照文件在乾淨環境安裝，會不會裝到錯的 PyTorch 或 FlashInfer？doctor 的錯誤與警告分級是否合理？
6. 檢查器的允許清單會不會遮住真正消失的名稱？

## 回覆格式

用繁體中文，最多 900 字。依嚴重程度列出問題，每項要有相對路徑與行號、觸發條件、可觀察的錯誤、最小修正
和驗證方式，並標明「已在原始碼證實」或「推測」。查過而沒有問題的題號也請列出。沒有把握就說沒有把握。
