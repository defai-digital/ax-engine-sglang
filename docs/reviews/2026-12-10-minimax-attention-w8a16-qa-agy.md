以下為針對 MiniMax M2.7 在 Thor 上啟用小列數（small-row）W8A16 注意力投影試驗的唯讀審查結果（未修改任何檔案、未執行程式碼或連線主機）。

---

### 1. 算術範圍（Arithmetic Scope）

- **量化與打包範圍**：在 [probe_minimax_attention_w8a16.py](../../benchmarks/sglang/probe_minimax_attention_w8a16.py#L18-L36) 與 [w8a16-attention.diff](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch#L14-L28) 中，僅針對 `MiniMaxM2Attention` 的 `qkv_proj` `(8192, 3072)` 與 `o_proj` `(3072, 6144)` 進行 group-64 對稱 INT8 量化：
  - `scales` 以 FP32 計算群組最大絕對值 `/ 127`（下限 `1e-12`）後先轉為 `bfloat16`，再將權重除以 `scales.float()` 四捨五入並截斷至 `[-127, 127]`、加上偏移 `128` 轉為 `uint8b128`（每 4 個打包為一個 `int32`），並透過 `gptq_marlin_repack` 與 `marlin_permute_scales` 重排。量化時已對齊推論端的 BF16 scale 精度。
- **推論算術與邊界**：
  - [w8a16-attention.diff](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch#L30-L36) 僅在 `bias is None`、`x.ndim == 2`、`0 < x.shape[0] <= 8` 且 `x.dtype == torch.bfloat16` 時呼叫 Marlin（於 probe 中為 `gptq_marlin_gemm`搭配 `use_atomic_add=False, use_fp32_reduce=True`），以 BF16 啟動值搭配 INT8 權重與 FP32 歸約。
  - **混合精度切換邊界**：當 `x.shape[0] > 8`（例如 512-token prefill chunk 或更大 batch）時會走回 `super().apply` 的 BF16 權重。這代表 **Prefill（BF16）與 Decode（W8A16，相對 L2 誤差約 0.7%）使用不同權重精度**，因此必須明確定位為「混合精度執行期選項」，而非與原版 BF16 權重等價。
  - **額外細節**：`apply` 內無條件呼叫 `x.contiguous()`，且未檢查 `x.is_cuda` 與 `x.shape[1] == k`；另原型 diff 依賴容器掛載的 `ax_probe_m27_attention_int8` 模組，正式化時應改用 SGLang 內建 Marlin 算子。

---

### 2. 執行期權重所有權（Runtime Weight Ownership）

- **雙重駐留（Dual Residency）記憶體成本**：[w8a16-attention.diff](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch#L16-L27) 先執行 `super().process_weights_after_loading(layer)` 保留完整的 BF16 `layer.weight`，再額外建立 `layer._ax_group_weights` 與 `layer._ax_workspace`。由於 `x.shape[0] > 8` 仍需回退至 BF16 權重，**無法釋放原始 `layer.weight`**。
  - 以 TP1 形狀計算，單層 `qkv_proj` + `o_proj` 的 BF16 權重約 88 MB，額外複製的 INT8 權重與 BF16 scales 每層約再增加 ~45.5 MB（PP2 每張 Thor 約 31–34 層，共增加約 1.4–1.55 GB，尚未計入每層 workspace）。
- **所有權與生命週期管理**：
  - `_ax_group_weights` 與 `_ax_workspace` 僅以一般 Python 屬性掛在 `layer` 上，未透過 `register_buffer` 註冊，PyTorch 的 `state_dict()`、`.to()`、權重重載或休眠釋放機制皆無法感知或管理這些張量。
  - `_ax_type` 與 `_ax_w8_ran` 存在 `_AxMiniMaxAttentionW8` 實例上，而權重與 workspace 存在 `layer` 上，權責分散。

---

### 3. CUDA Graph 擷取下的 Workspace 重用

- **目前原型為每層配置獨立 Workspace**：[w8a16-attention.diff](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch#L26) 在每個 `qkv_proj` 與 `o_proj` 的 `process_weights_after_loading` 各呼叫一次 `_ax_group_workspace(weight.device)`（每張卡共 62–68 份 workspace）。
- **擷取安全與重用建議**：
  - 原型在權重載入階段預先配置 workspace（早於 CUDA Graph capture），避免了 capture 期間動態配置記憶體的錯誤。
  - 相較之下，[probe_minimax_attention_w8a16.py](../../benchmarks/sglang/probe_minimax_attention_w8a16.py#L103) 在裝置上只建立**單一共用 `workspace`** 並重用於所有層與所有 graph。在 SGLang 單一 compute stream 循序執行與 CUDA Graph replay 下，所有層與各 batch-size graph 共用同一份預先配置且歸零的 workspace 是安全的，可消除數十份冗餘配置。
  - **條件限制**：Marlin 的 workspace 用於 CTA 間同步／鎖定，因此絕不可在**多個並行 CUDA stream** 上同時對同一份 workspace 呼叫 `gptq_marlin_gemm`，否則會產生資料競爭（data race）；且必須確保前次 kernel 正常完成並將鎖歸零。

---

### 4. 如何保留原生回退機制（Native Fallback）

目前 [w8a16-attention.diff](../../benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch#L7-L50) 在多處會破壞原生路徑，應修正如下：

1. **加上明確的 Opt-in 開關**：目前 `MiniMaxM2Attention.__init__` 無條件替換 `projection.quant_method`，且頂層無條件 `import ax_probe_m27_attention_int8`。應比照 `REPORT.md` 中的 `AX_MINIMAX_QKNORM` / `AX_MINIMAX_PP_EAGLE3` 模式，以環境變數／設定旗標控制（預設關閉），未開啟時完全不觸碰 `quant_method` 與外部 import。
2. **將不支援情境的 `RuntimeError` 改為安全回退（或明確驗證）**：
   - 原型在 `type(projection.quant_method) is not _BaseBF16Linear`、非 SM110 `(11, 0)`、非 BF16 或非 TP1 形狀 `(8192, 3072)` / `(3072, 6144)` 時直接 `raise RuntimeError`。若要保留原生回退，應在條件不符時記錄警告並保留原始 `_BaseBF16Linear`（或將 `layer._ax_group_weights = None`），讓 `apply()` 直接走 `super().apply(layer, x, bias)`。
3. **補齊 `apply()` 的執行期防呆條件**：在 `bias is None and x.ndim == 2 and 0 < x.shape[0] <= 8 and x.dtype == torch.bfloat16` 之外，補上 `layer._ax_group_weights is not None`、`x.is_cuda` 與輸入維度檢查，確保任何異常形狀、型別、bias 或大 batch 都能無縫退回 BF16。

---

### 5. 若服務測試較快，最能防範準確度退化的額外防護機制

在既有的「8 題 EOS 客觀題 + 6 題完整回答任務 + 單次配對 decode-logprob 檢查」之外，**最具資訊量的額外防護是「BF16 Prefill → 多步 W8A16 Decode 的長上下文／推論軌跡配對 KL 散度與截斷率檢查」**：

- **原因**：此選項的獨特風險在於**跨階段精度邊界**（Prefill 用 BF16 寫入 KV cache，Decode 用 W8A16 計算 Q/K/V/O 並逐步追加至 KV cache），單步或短提示詞的 logprob 檢查容易遺漏多層、多步累積誤差；同時 [REPORT.md](../../results/minimax_thor_speed/REPORT.md#L147-L163) 已顯示 M2.7 在 2,048-token 上限下有很高的截斷傾向（貪婪解碼 4/6 題觸及上限），微小的 logit 偏移就可能影響 `</think>` 或 EOS 的觸發時機。
- **具體做法**：在相同的 BF16 prefill KV cache 之上，對長上下文與多步生成軌跡（例如 step 1、64、256、1024+）量測 W8A16 相對 BF16 的 **KL 散度、Top-1 翻轉率（flip rate）與 `</think>`／EOS 截斷率差異**，並搭配一組較具鑑別力的確定性推理／程式子集（如數學或程式碼測試）以補足僅 8+6 題樣本過小的盲點。

---

### 6. 將此選項正式納版（Shipping）前所需的證據

1. **端到端配對 A/B 服務效能與跨開機重複性**：
   - 在凍結的雙 Thor 120W、PP2/TP1、相同 QSFP RX 設定與工作負載（C1/C2/C4）下，完成配對的吞吐量與 TTFT 量測，並由 Rank 日誌確認 CUDA Graph replay 生效與實際 Socket 傳輸路徑無誤。
   - 如 [REPORT.md](../../results/minimax_thor_speed/REPORT.md#L88-L90) 與 [跨開機變異](../../results/minimax_thor_speed/REPORT.md#L514-L516) 所示，Thor C4 吞吐存在約 6%–12% 的開機間波動，因此必須有**多次開機或交錯 A/B 測試**，證明加速幅度大於系統雜訊。
2. **記憶體與運作穩定性驗證**：
   - 實測雙重權重駐留（BF16 + INT8）加上共用 workspace 後在兩張 Thor 上的峰值顯存佔用，確認在最大 KV cache 與並發槽位下不會導致 OOM 或迫使 KV 預算縮水。
   - 驗證 `x.shape[0] > 8`（Prefill）與 `<= 8`（Decode）切換無誤，且各 capture batch size（1, 2, 4 等）皆正常重放。
3. **完整的品質與誤差證據**：
   - 8 題客觀題（C1/C4 皆 8/8 完整且正確）、6 題完整回答任務（明確記錄並比對截斷題數，不靜默剔除）、配對 decode-logprob / 多步 KL 散度檢查，以及上述額外推理／長上下文迴歸防護通過。
4. **程式碼正式化與文件標示**：
   - 移除對 `ax_probe_m27_attention_int8` 的依賴改用原生 Marlin 算子、補上預設關閉的 opt-in 開關與完整 fallback、合併為單一裝置／stream 共用 workspace，並在文件與設定中明確標示為「混合精度執行期選項」，而非 BF16 權重等價模式。
