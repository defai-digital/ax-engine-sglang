<!-- 由 Grok 的輸出草稿逐字還原：評審已完成，但 CLI 結束時逾時，腳本沒有存檔。 -->

先對這三處改動做唯讀核對：讀核心、`auto.py`、`nvfp4_parity_rows` 與對應測試／文件，並對照上游 1.0.0／1.0.1 與 kernels。不改檔、不跑測試、不讀其他評審。

接著讀三處原始碼、呼叫端與文件描述，並對照上游 FP8 分派與 FlashInfer 編譯時機。

工作區裡的註解與文件似乎已和開頭的 diff 不一致，先重讀目前的三處原始碼、測試與文件再下結論。

唯讀核對了這三處與對應測試、文件，以及上游 `v101` 的 FP8 分派。沒有改檔、沒有跑測試。`kernels_ops` 快照只有 sampling／speculative，沒有 GEMV 與 `l2norm` 原始碼。

**問題（依嚴重度）**

1. **列數 2／4／8 仍可能進 cuBLASLt。**  
   `results/sglang_1_0_1_port/raw/upstream/v101/kda_kernels/sm120_fp8.py` 18–31、127–134：表沒有 `(5120, 14336)`，M>1 時 `try_sm120_fp8_linear` 回 `None`。`modelopt_quant.py` 710–740 接著走 FlashInfer BMM 或 `apply_fp8_linear`。`fp8_utils.py` 3672–3683：per-tensor scale 且未走 channelwise CUTLASS 時呼叫 `torch._scaled_mm`。  
   觸發：`AX_NVFP4_PARITY_ROWS` 為 2、4 或 8，注意力 QKV 寬 14336，且 `use_flashinfer_bmm` 為假。  
   可觀察：該投影進 cuBLASLt；位置是否改末位，這次沒有實測。  
   最小修正：允許的列數也要避開這條 fallback，或拒絕沒有 SM120 核心的形狀。  
   驗證：對 `(5120, 14336)`、M=2／4／8 記錄實際核心。  
   **已在原始碼證實**（表與 fallback）。正式載入時 SM120 且 FlashInfer 可用會開 BMM（`modelopt_quant.py` 582、644–656），那時走 BMM 而非 cuBLASLt。**推測**：與「12／16 列會進 `_scaled_mm`」同一環境時，14336 的 2／4／8 列也會落到同一後備。M=1 是否全走 GEMV、lm_head 是否 FP8，**沒有把握**（缺 GEMV 原始碼與 checkpoint 的 `quantized_layers`）。無 CUTLASS 標頭時 `_has_kda_runtime()` 為假（同檔 42–49），表內 2／4／8 列也會離開 KDA。

2. **文件與現況不完全相符。**  
   `README.md` 63–64 仍寫只有 CPU 檢查、沒有 GPU 紀錄。`ax-engine-sglang/tests/gpu_nvfp4_parity_check.py` 148–149 已寫 14336 在超過一列時沒有 SM120 核心。  
   觸發：只讀 README。可觀察：以為這版還沒上過 GPU。最小修正：改掉那句，並寫明列群組仍可能落到後備核心。驗證：對讀 README、測試註解與 `sm120_fp8.py`。**已在原始碼證實。**

**查過且沒有當成缺陷的題**

- **題 1：** `fusable()`（`ax_gdn_qkv_prepare.py` 38–49）要求完整 tile、`T * stride < 2^31` 且 `T * max(heads) * D < 2^31`。在這些條件下，最後一個元素的索引仍小於 `2^31`，讀寫跟著張量 stride。與 SGLang 的還原順序因缺少 `l2norm` 原始碼，**沒有把握**。
- **題 2：** `cli.py` 29–33 在 `serve` 前寫入環境；`--ax-auto` 一定會加入旗標，所以 `MAX_JOBS` 會寫上。`v101/arg_groups/pipeline.py` 36 寫明 spawn 繼承環境。只在 Thor、`--ax-auto`、且未設 `MAX_JOBS` 時生效（`auto.py` 129–133）。FlashInfer 是否讀 `MAX_JOBS`，**沒有把握**。
- **題 4：** 預設 0 在 per-tensor scale 時走 `triton_scaled_mm`（`ax_nvfp4_verify.py` 106–132），這段 Python 沒有呼叫 `_scaled_mm`。`triton_scaled_mm` 內部，**沒有把握**。
- **題 5：** `MAX_JOBS=4` 與允許列數 0、1、2、4、8 的說明（`ax-engine-sglang/README.md` 58、1192–1197；`docs/README.md` 46）與程式相符。其餘見問題 2。

先前的全碟搜尋已經結束，沒有找到 GEMV 或 `l2norm` 原始碼，評審結論不變。
