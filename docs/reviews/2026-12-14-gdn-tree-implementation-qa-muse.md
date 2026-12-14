合併建議：暫緩合併。先修第1項單筆守衛，並將GDN圖模式與B200數值結論標示為未驗證。

1. 單筆fast缺少batched的後端與容量守衛（高）
檔案：`ax-engine-sglang/ax_engine_sglang/fc1_branch64.py:177-186`、`ax-engine-sglang/ax_engine_sglang/ax_fast.py:63-76,85-89`，對照`fc1_branch64.py:13-42`。
觸發：AX_FAST=1、單筆、無序列鏡像、有`nxt_kv_lens_cpu`，且遮罩非FULL、不fits或保留值過大。
預期：如batched回退精確長度（`ax-engine-sglang/tests/test_branch_state.py:146-168`）。
實際：單筆直接以上界規劃並建超長遮罩，僅檢查2**31。
最小修正：單筆fast前加同等檢查，不符走dedupe讀回。
測試：`test_branch_state.py`加單筆qlen與小緩衝回退案。
證據：不一致由程式證實；是否溢位需SGLang Triton驗證（假設）。

2. GDN圖模式填充列無SM100數值證據（高）
檔案：`ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py:104-106,130-134`、`ax-engine-sglang/tests/gpu_gdn_prefill_graph.py:72-80`。
觸發：KERNEL=graph且序列數小於表寬，SM100。
預期：填充讀保留slot0且不改狀態，輸出等於eager。
實際：SM110以探針替代FlashInfer，僅驗管線；slot0保留只是註解。
最小修正：預設維持break；圖模式加live槽大於0斷言。
測試：B200執行`gpu_gdn_prefill_graph.py`四重播全等。
證據：替代呼叫由程式證實；slot0與數值需SM100驗證（假設）。

3. 需檢查點的批次直接丟錯（中）
檔案：`ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_graph.py:92-94,198-209`。
觸發：eligible且上游傳非空`track_rows`。
預期：回退原生桶（`ax-engine-sglang/tests/test_gdn_prefill_graph.py:238-247`）。
實際：`meta.fill`丟RuntimeError，中斷擷取。
最小修正：init偵測追蹤需求則走原生路徑。
測試：BackendHooks加追蹤批次回退案。
證據：丟錯路徑由程式證實；上游是否傳遞需讀1.0.0驗證（假設）。

4. 無ar時parity基準弱化（中）
檔案：`benchmarks/sglang/bench_27b_nvfp4.py:190-203,442-453`。
觸發：`--verify-parity`無ar；或混比固定分組與連續tok/s。
預期：基準恆為ar C1，兩種量測分開報告。
實際：退為首lane C1；兩者皆印tok/s，僅launch記fixed。
最小修正：verify要求ar或標明基準，passes寫入量測方式。
測試：擴充`ax-engine-sglang/tests/test_bench_27b_nvfp4.py`。
證據：基準退化由程式證實；C8重啟差異成因需重跑驗證（假設）。

欠缺證據：`worker_gen.py`於1.0.0建構成功、SM100圖數值、Triton緩衝容量行為。
