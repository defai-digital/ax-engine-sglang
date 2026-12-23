### 問題（依嚴重程度）

1. **中：`AX_NVFP4_PARITY_ROWS` 為 1、2、4、8 時，非白名單形狀或缺少 CUTLASS 標頭檔仍會落到 cuBLASLt（對應第 3 題，已在原始碼證實）**
   - **位置**：[config.py:441-444](../../ax-engine-sglang/ax_engine_sglang/config.py#L441-L444)、[ax_nvfp4_verify.py:61-65](../../ax-engine-sglang/ax_engine_sglang/ax_nvfp4_verify.py#L61-L65)、上游 [sm120_fp8.py:18-51,121-136](../../results/sglang_1_0_1_port/raw/upstream/v101/kda_kernels/sm120_fp8.py#L18-L51) 與 [modelopt_quant.py:710-738](../../results/sglang_1_0_1_port/raw/upstream/v101/layers/quantization/modelopt_quant.py#L710-L738)。
   - **觸發條件**：`rows` ∈ {1, 2, 4, 8} 且遇見不在 `_KDA_PRODUCTION_SHAPES`（僅 7 組 `(k, n)`，如 TP 切分後形狀或 FP8 `lm_head`）、有 `bias`、SM 12.1，或 `get_cutlass_include_paths()` 失敗（`ax_nvfp4_verify.py` 只檢查 `cutlass.cute`）。
   - **可觀察錯誤**：`try_sm120_fp8_linear` 回傳 `None`，靜默退回 `flashinfer_bmm_fp8` 或 `torch._scaled_mm`（cuBLASLt），在 CUDA 13.4 下同一列於不同位置產生末位元差異。
   - **最小修正**：`rows > 0` 時於 `enable_invariant` 檢查 `get_cutlass_include_paths()`，並在投影或載入時拒絕未命中 `try_sm120_fp8_linear` 的 FP8 形狀。
   - **驗證方式**：在 [gpu_nvfp4_parity_check.py](../../ax-engine-sglang/tests/gpu_nvfp4_parity_check.py) 補測 TP 切分形狀、FP8 `lm_head` 與遮蔽 `get_cutlass_include_paths`。

---

### 查過無問題的題號

- **第 1 題**（[ax_gdn_qkv_prepare.py:18-69](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_qkv_prepare.py#L18-L69)，已在原始碼證實）：`fusable()` 鎖定完整 16-head tile、2 的冪次 `d <= 512` 與 `int32` 總偏移上限，在非重疊 strided view 下無越界、溢位或順序錯誤。
- **第 2 題**（[auto.py:124-129](../../ax-engine-sglang/ax_engine_sglang/auto.py#L124-L129)、[cli.py:26-36](../../ax-engine-sglang/ax_engine_sglang/cli.py#L26-L36)，已在原始碼證實）：`MAX_JOBS=4` 在匯入 `sglang` 前寫入 `os.environ` 並由子行程繼承，且僅限 `--ax-auto`、SM `(11, 0)` 與未自訂 `MAX_JOBS` 者。
- **第 4 題**（[ax_nvfp4_verify.py:97-120](../../ax-engine-sglang/ax_engine_sglang/ax_nvfp4_verify.py#L97-L120)，已在原始碼證實）：`rows == 0` 正常 per-tensor FP8 投影直接走固定 tile `triton_scaled_mm`，不經 cuBLASLt（僅空張量或非純量 scale 會退回 `apply_fp8_linear`）。
- **第 5 題**（[README.md:254-256](../../README.md#L254-L256)、[ax-engine-sglang/README.md:58,1192-1197](../../ax-engine-sglang/README.md#L58)、[docs/README.md:46](../../docs/README.md#L46)，已在原始碼證實）：文件與程式大致相符，僅 `AX_NVFP4_PARITY_ROWS` 未註明 1/2/4/8 受限於 `_KDA_PRODUCTION_SHAPES` 與 CUTLASS 標頭檔。
