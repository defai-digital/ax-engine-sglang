# B200 支援 `AX_NVFP4_VERIFY_PARITY`：設計與風險

`AX_NVFP4_VERIFY_PARITY=1` 讓推測解碼與同一台伺服器的 AR 解碼逐位元一致。它是手動開啟的選項，目前只支援 SM12x
（RTX PRO 6000、RTX 5090），`ax_nvfp4_verify.py` 會拒絕其他 GPU。目標是讓 B200（SM100）也能用。

工作目錄是專案的副本。SGLang 1.0.1 的原始碼在 `upstream/v101/sglang`，FlashInfer 0.7.7 的 gemm 原始碼在 `upstream/fi`。

## 已在 B200 上實測（SGLang 1.0.1、PyTorch 2.15.0+cu134、Triton 3.9.0）

`ax-engine-sglang/tests/gpu_gdn_recurrent_check.py` 比較一次驗證多個候選與逐 token 解碼（32 個案例）：

| 設定 | 有差異的案例 |
|---|---|
| 原樣（SGLang 在 decode 與 verify 都選 tile 32） | 32/32，輸出每百萬約 60 到 130 個值，state 約三成只差最後一位 |
| 兩邊都固定 tile 4、8 或 16 | 5 到 18/32 |
| `TRITON_DEFAULT_FP_FUSION=0`，tile 4、8、16、32 | 0/32 |
| decode 也走 verify 的編譯結果（`cache_steps=1`），tile 4、8、16、32 | 0/32 |
| `replay` 路徑（每個候選呼叫一次 decode） | 0/28 |

SM120 與 SM110 原本就是 0/32。舊版（SGLang 1.0.0）在 B200 上也有同樣的差異。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/ax_gdn_recurrent.py`
2. `ax-engine-sglang/ax_engine_sglang/ax_nvfp4_verify.py`
3. `ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py`
4. `ax-engine-sglang/ax_engine_sglang/defaults.py`（`PARITY_ENV`、`PARITY_TREE_ENV`、`PARITY_ARGS`、`parity_requested`）
5. `upstream/v101/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py`
6. `upstream/v101/sglang/srt/layers/quantization/modelopt_quant.py` 與 `fp4_utils.py`

## 要回答的問題

1. 三種修法（關閉乘加融合、共用 verify 的編譯結果、`replay`）哪一種最適合 SM100？請比較正確性保證、速度與維護成本。
2. 若關閉乘加融合，應該怎麼只套用在 parity 模式的這個 GDN 核心，而不影響其他核心和一般啟動？
3. 除了 GDN，parity 模式還有哪些環節在 SM100 上會選到不同的核心，或讓同一列因列數、位置不同而結果不同？
   請逐項檢查 FP4 GEMM、FP8 投影、FlashInfer 注意力、GDN 卷積、輸出層與 SwiGLU 融合，指出 SM100 專屬的分支。
4. 要在 B200 上證明完整支援，最少需要哪些核心測試與端到端測試？
