以下為唯讀評審結果（繁體中文，依嚴重程度排序）：

### 1. [高] `AX_DFLASH_KV_DIRECT` 讀取已更名屬性，導致整個融合 KV 寫入悄悄失效並退回慢速路徑（已在原始碼證實）
- **位置**：[ax_dflash_kv_direct.py](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py#L80)（第 80 行）
- **觸發條件**：啟用 `AX_DFLASH_KV_DIRECT=1` 並執行 DFlash2 前綴 KV 寫入（進入 `_compatible_pool`）。
- **可觀察的錯誤**：1.0.1 上游 [fused_kv_materialize.py](../../results/sglang_1_0_1_port/raw/upstream/v101/kernels_ops/speculative/fused_kv_materialize.py#L336) 第 336 行已將 `self.flat_kv_weight_t` 改名為 `self.flat_kv_weight`。第 80 行讀取 `helper.flat_kv_weight_t.dtype` 會拋出 `AttributeError`；由於 [dflash_worker_v2.py](../../results/sglang_1_0_1_port/raw/upstream/v101/speculative/dflash_worker_v2.py#L2667-L2683) 第 2667–2683 行以 `try ... except Exception` 攔截並將 `_use_fused_kv_materialize` 設為 `False`，程式不會報錯中止，而是永久停用直寫與原生融合路徑，悄悄退回逐層迴圈。
- **最小修正**：將 `helper.flat_kv_weight_t.dtype` 改為 `helper.flat_kv_weight.dtype`（若需相容舊版可用 `getattr(helper, "flat_kv_weight", None) or helper.flat_kv_weight_t`）。
- **驗證方式**：在 GPU 上執行 `AX_DFLASH_KV_DIRECT=1` 的 DFlash2 推論，確認無 `"DFLASH fused prefix-direct KV append failed"` 警告且 `activity.paths` 含 `"kv_direct"`。

### 2. [中] `check_sglang_anchors.py` 允許清單遮蔽了真正消失的屬性名稱（已在原始碼證實）
- **位置**：[check_sglang_anchors.py](../../scripts/check_sglang_anchors.py#L67-L76)（第 67–76 行 `PLUGIN_NAMES`、第 183–209 行 `defined_names`、第 289 行）
- **觸發條件**：執行 `python scripts/check_sglang_anchors.py` 檢查 SGLang 1.0.1 wheel。
- **可觀察的錯誤**：
  1. 第 69 行 `"ax_dflash_kv_direct.py": {"flat_kv_weight_t", "write_prefix_kv"}` 直接放行了已從 1.0.1 移除的 `flat_kv_weight_t`，使靜態檢查未報錯。
  2. 第 71–73 行將 `day0` 專用名稱（如 `is_all_greedy`、`need_top_k_sampling`）在整個檔案層級放行，若 1.0.1 分支誤用這些已移除屬性將無法檢出。
  3. 第 183–209 與 289 行將上游所有模組的符號合併為單一扁平集合 `self.members`，只要名稱存在於任一不相關模組就會通過。
- **最小修正**：從 `PLUGIN_NAMES["ax_dflash_kv_direct.py"]` 移除 `flat_kv_weight_t`；僅在 `if day0:` 區塊內（或依 AST 條件）放行 day-0 名稱。
- **驗證方式**：移除 `flat_kv_weight_t` 後針對 SGLang 1.0.1 執行 `check_sglang_anchors.py`，應立即回報 `ax_dflash_kv_direct.py:80` 錯誤。

### 3. [低] 乾淨環境安裝命令未顯式指定 `flashinfer_python[cu13]==0.7.7`，且 `doctor` 僅列警告（已在原始碼證實）
- **位置**：[install.sh](../../scripts/install.sh#L42-L57)（第 42–57 行）、[docs/README.md](../../docs/README.md#L21)（第 21 行）、[ax-engine-sglang/README.md](../../ax-engine-sglang/README.md#L20-L21)（第 20–21 行）、[doctor.py](../../ax-engine-sglang/ax_engine_sglang/doctor.py#L251-L260)（第 251–260 行）
- **觸發條件**：在乾淨環境照文件執行 `pip install --extra-index-url https://download.pytorch.org/whl/cu134 ./ax-engine-sglang 'torch==2.15.0+cu134'`，或 `flashinfer-python` 缺失／版本不符時執行 `ax-engine-sglang doctor`。
- **可觀察的錯誤**：安裝命令雖固定了 `torch==2.15.0+cu134`，但未傳入 `flashinfer_python[cu13]==0.7.7`（僅修復提示與 `install.sh` 第 42 行有寫），完全依賴 `sglang==1.0.1` 的傳遞依賴。`doctor.py` 第 255–260 行在 `flashinfer` 為 `unavailable` 或 PyTorch CUDA 非 `13.4` 時僅加入 `warnings`（回傳碼仍為 0），無法阻止不完整環境啟動。
- **最小修正**：在 `install.sh` 第 46 行與文件安裝指令補上 `'flashinfer_python[cu13]==0.7.7'`；在 `doctor.py` 將 `flashinfer` 缺失（`None`）升級為 `errors`。
- **驗證方式**：在無網路快取的乾淨虛擬環境執行 `install.sh`，並於缺少 `flashinfer-python` 時執行 `doctor` 確認回傳非零結束碼。

---

### 已檢查且未發現問題的項目

- **問題 1（聯合 top-k/top-p 過濾）**：[ax_dflash_sampling.py](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_sampling.py#L25-L59) 已涵蓋 `dflash_utils`、`dspark_accept`、`spec_sampling_mask`、`uno_utils`、`dspark_verify` 五個匯入端；浮水印透過 `request_top_p_renorm` 對齊；`min_p` 與 `sampling_seeds is not None` 退回上游；[dflash_sparse_verify.py](../../results/sglang_1_0_1_port/raw/upstream/v101/speculative/dflash_sparse_verify.py#L104-L109) 已排除 `need_top_p`、`need_min_p` 與 `sampling_mask`。[ax_eagle_sampling.py](../../ax-engine-sglang/ax_engine_sglang/ax_eagle_sampling.py#L41-L55) 偵測到 1.0.1 `_tree_accept` 已有 `_apply_joint_top_k_top_p` 後會自動略過。
- **問題 2（混合貪婪與取樣批次）**：[ax_dflash_mixed.py](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py#L58-L99) 以 `top_ks <= 1` 判定貪婪列，與 1.0.1 `SamplingFacts.from_top_ks` 一致；攔截 `DFlashSparseVerify.eligible` 對 DFlash2 selector 混合批次已足夠使其走入 `_selector_sampling_accept`。
- **問題 3（除上述第 1 項外的其餘補丁）**：其餘已檢查模組的掛鉤目標在 1.0.1 皆仍被呼叫或已有正確退場檢查。
- **問題 4（量化路徑，部分無法直接核對上游）**：[ax_nvfp4_verify.py](../../ax-engine-sglang/ax_engine_sglang/ax_nvfp4_verify.py#L118-L129) 已將 FP8 預量化輸出型別改為 `layer.orig_dtype`（與 `pre_quant_output_dtype` 一致），bias 亦正常傳遞；`ax_nvfp4_b12x.py`、`ax_nvfp4_humming.py`、`ax_norm_fp4.py`、`ax_verify_attention.py`、`ax_minimax_attention_w8a16.py` 未見明顯錯誤。惟離線 `v101/` 複本缺少 `layers/quantization/` 與 `layers/attention/flashinfer_backend.py`，此部分的 1.0.1 原生分派細節**無法直接從離線原始碼證實**。
