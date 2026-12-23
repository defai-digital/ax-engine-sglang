高：`ax-engine-sglang/ax_engine_sglang/config.py:426-429`稱1、2、4、8對所有投影都有自有核心，但`results/sglang_1_0_1_port/raw/upstream/v101/kda_kernels/sm120_fp8.py:18-31,127-132`僅列7形狀且需(12,0)與CUTLASS標頭，否則`v101/layers/quantization/modelopt_quant.py:710-740`落到FlashInfer BMM（cuBLAS，`fp8_utils.py:625`）或`torch._scaled_mm(:3676)`。觸發：表外FP8形狀、無標頭、lm_head。錯誤：同列換位差約十萬分之一，verify≠decode。修正：安裝期檢查標頭與形狀並拒絕，或文件限縮範圍。驗證：表外形狀加跑`tests/gpu_nvfp4_parity_check.py:127`。已在原始碼證實。

中：`ax-engine-sglang/ax_engine_sglang/ax_gdn_qkv_prepare.py:47`放行d=1～512的2次冪，但`tests/gpu_gdn_prefill_graph.py:183-185`只測d=128；離線副本無l2norm源碼，`x/sqrt(var+eps)`與`tl.sum`累加序無法核對。觸發：d≠128。錯誤：與SGLang差最低位。修正：限縮為d==128或補測。驗證：GPU逐位元比對。推測。

低：`ax_engine_sglang/ax_nvfp4_verify.py:119-122`後備呼叫`apply_fp8_linear`，可走`torch._scaled_mm`（`fp8_utils.py:3286,3676`），故rows=0非完全避開cuBLASLt；主路徑`triton_scaled_mm`源碼不在副本，沒有把握。觸發：非逐張量scale。修正：文件註明後備例外。已在原始碼證實。

低：`ax-engine-sglang/ax_engine_sglang/auto.py:129`以`--sm 11.0`亦觸發MAX_JOBS=4，非Thor誤限並行。修正：只看實測capability。驗證：`tests/test_auto.py:68`。已在原始碼證實。

查過無問題：題2主路徑（`cli.py:29,33`早於`run_server:76`，子行程繼承，只動Thor且尊重既有值）；題1無越界與溢位（兩式`T*s0`、`T*H*D<2**31`聯立即 bound 住，`make_prepare:63`守T=0）。題5另：README的MAX_JOBS與parity段大致相符，唯漏寫prefill不匹配（對照`ax_nvfp4_verify.py:10`）。
