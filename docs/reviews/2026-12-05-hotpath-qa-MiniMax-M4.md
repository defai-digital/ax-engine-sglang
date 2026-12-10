I'll start by establishing the measured baseline and reading the required documents in order.
No bash available; I'll work with read/glob/grep and the wiki index.
Now the lessons section and the newest campaign report, plus a source inventory.
Now the plugin source. Reading the core gating/policy files and the worker hot path.
Now the plugin hot paths. Searching for per-round host sync points and the plan/KV paths.
Key structural gap emerging: the KV-graph / KV-direct / plan-reuse experiments are never defaulted. Verifying the worker hot path and measurement reports.
Now checking whether the KV-graph / plan-reuse results landed and what blocked them.
Verifying three remaining claims: MTP width control, FP8 tactic gating, and harness warmup handling.
Checking the harness's handling of first sweeps and the MTP lane width control.
## 調查狀態與範圍

唯讀分析，未修改任何檔案。來源：`docs/performance.md`、`docs/decisions/2026-11-21-dflash-hotpath.md`、`docs/results-history.md:248-265`、`results/qwen4_dflash2_followup/REPORT.md`、`results/rtx_pro_6000_hotpath_validation/REPORT.md`、`results/rtx_pro_6000_{kv_graph,plan_reuse}/REPORT.md`、`ax_engine_sglang/{defaults,policy,ax_chain,qsa_short_context}.py`、`benchmarks/sglang/{bench_27b_nvfp4,ab_fp8_verify}.py`。無 `.ax-wiki/`（工具回報不存在），故全部以現行原始碼為準。本回合無 bash，原始碼修訂與 dirty 狀態取自 session 環境快照（main / b9c5798 / dirty），我未自行驗證。所有百分比皆為既有報告的測量值，非本次重測。

## 發現（依預期端到端收益排序）

**1. FP8 verify tactic 只存在於外部 plugin，樹內無法啟用 — CONFIRMED**
`benchmarks/sglang/ab_fp8_verify.py:171-175` 以 `SGLANG_PLUGINS=ax-engine,ax-fp8-verify` 從 PYTHONPATH 載入另一個 plugin；`ax_engine_sglang/` 內 grep 不到任何 FP8 tactic 模組或旗標。收益已測：RTX PRO 6000 C8 +1.95~2.61%、RTX 5090 +2.08~2.70%（`docs/performance.md:488-489, 943-944`），而 GEMM 佔 C16 replay verify kernel time 65%（`rtx_pro_6000_hotpath_validation/REPORT.md:98-100`）。下一步：把 64-row QKVZ/QKV tactic 以 (GPU, checkpoint, row count, native tactic, 函式庫版本) 為鍵收進 plugin，verified profile 保持關閉。證明：同 pod ABBA、C8、每臂 ≥4 server，tok/s + p95 + 精確輸出，並要求 64-row 圖重播計數零 fallback（現為 87 次）。

**2. 沒有 MTP width-by-batch，Qwen4/Flash-Next 的寬度是全伺服器固定 — CONFIRMED**
`policy.py:55-65` 與 `config.py:260-270` 的 `AX_CHAIN_WIDTH_BY_BATCH` 僅作用於 chain；`defaults.py:160-214` 的 `_plan_qwen4_width` 只接受 `drafter_kind == "dflash2"`，且只選一個寬度。已測寬度效應很大：Qwen4 C8 825.3→1,001.4、acceptance 2.67→2.36（`qwen4_dflash2_followup/REPORT.md:204-224`）。同時 `:242-247` 顯示 stock SGLang 用同樣寬度與圖設定達 981.5，範圍與 AX 重疊——目前 Qwen4 的增益來自設定而非 kernel。下一步：在 MTP 路線加 live-batch 寬度表。證明：1/2/4/8 混合波次對固定寬度對照，每臂 ≥3 server。

**3. Humming 預設綁死單一版本，H200/B200 的 27B NVFP4 單客戶差距會靜默復發 — CONFIRMED**
`defaults.py:345-352` 用 `version("humming-kernels") == "0.1.20"` 精確比對；不符即回落 Marlin，無警告。有 Humming 時 H200 tree32 C1 對同 pod vLLM 為 +20.7/+12.1/+4.0%，replay8 C8 由 −2/−10/−14% 變 +6/+7/+1%（`defaults.py:360-361`、`performance.md:1040-1042`）；無 Humming 時 NVFP4 C1 落後 vLLM（`performance.md:1068`）。下一步：接受已測版本範圍，或在 `doctor`/啟動記錄明確標示回落。證明：同 pod 分別裝 0.1.20 與相鄰版本跑 tree32 C1/C8，預期非 0.1.20 臂重現落後格。

**4. 八客戶 tok/s 由 sweep 最後一個請求決定，但 harness 仍以 pooled tok/s 為主指標 — CONFIRMED**
`performance.md:159-162`：sweep 讀到約 2,700 或 3,100–3,400，而 request time 不受影響；`:613-614` 同一 route 八台 server 的 code 格為 1,184–1,446。`bench_27b_nvfp4.py:179-185` 以整趟 `output_tokens / wall_s` 計分，無尾段排除；固定群組模式只給 `--ax-draft-parity`（`:188, 294`）。這本身不增 tok/s，但決定上面每項能否被證明。下一步：C8 改以 mean request time 與完成時間直方圖為主指標。證明：同 pod 4 server 重跑，tok/s 離散 ≥15% 而 request time 離散 <3%。

**5. GDN commit 與 drafting 仍序列化 — 數字 CONFIRMED，SGLang 收益未測**
`rtx_pro_6000_hotpath_validation/REPORT.md:92` 的 recurrent+conv commit 為 C8 1.73 ms、C16 2.82–3.01 ms，且在下一個 draft 之前；plugin 內唯一第二 stream 是 `ax_dflash_kv_graph.py:43` 的擷取用途。vLLM 重量化 1.29%（decision doc `:385-387`），那是 vLLM 的數字。下一步：commit 放側 stream，下一個 verify 前 event wait，需獨立 graph pool 與 skip/teardown drain。證明：NVTX trace 顯示 commit 與 draft forward 重疊、零 fallback、單客戶 24/24 輸出不變。

**6. 首趟編譯失真只對 hot-path lanes 做了防護 — CONFIRMED**
`bench_27b_nvfp4.py:234-240` 會在 `capture_attempts` 變動時重跑，但 `:307-312` 只對 `HOTPATHS` 生效，tree32/stock8/chain8/ar 沒有。cute-dsl 首遇 shape 編譯造成 3.85 s 最差首 token（`performance.md:563-564`），eager-prefill lane 離散達 48%（`:87-88`）。下一步：同一 gate 套用到所有 lane。證明：重跑 tree32 C8，記錄被丟棄趟數並顯示保留格離散下降。

**7. Qwen4 SM120 不可重複仍無歸因，且樹內緩解未驗證 — 症狀 CONFIRMED、根因 SUSPECTED**
`qwen4_dflash2_followup/REPORT.md:35-42`：同一 launch 內 16 token 只 3–10/24 相同，首次分歧在 token 2，關掉全部圖或改 `--bf16-gemm-backend torch` 都一樣；`:59-91` 連排序分數都會在正 margin 下反轉，fresh prefill 也分歧。`AX_QSA_STABLE_TOPK` 仍是 opt-in（`defaults.py` 內無對應 `default_env`），報告自述 GPU 驗證未做（`:134-135`）；`--enable-deterministic-inference` 在 SM120 擷取階段直接失敗（`:94-105`）。下一步：帶 `AX_QSA_STABLE_TOPK=1` 重跑 24 prompt×16 token AR probe 與 clone sweep。證明：launch 內相同率由 3–10/24 升向 24/24 且 tok/s 不變；若不升，則分歧在 QSA top-k 之外，需逐層 A/B。

## 已檢查、已完成或已關閉

- Draft KV graph（frozen −3.8%、streamed +0.8%）、KV direct（+0.3%）、plan reuse（−1.45%）、FP8 draft KV（−2.33%）：`rtx_pro_6000_kv_graph/REPORT.md:3-7`、`rtx_pro_6000_plan_reuse/REPORT.md:3-5, 45-49` — 保留 opt-in，正確。
- Draft KV append 與輪內 gap 不是瓶頸：0.34–0.36 ms、gap <0.014 ms（`rtx_pro_6000_hotpath_validation/REPORT.md:93, 101-102`）。
- Batched-tree 節點數依 batch：已實作（`defaults.py:584-656`，SM110 `2:32,5:16`、SM120 `2:32,4:16`）。
- Batched trees 2..8（SM110/SM120）、GDN prefill pool/graph（SM100，host 23.2→2.8 ms）、`min_free_slots_delay=1`、cute-dsl 預設、Triton attention（SM110）、QSA ring 16：皆已在 `defaults.py` 成為預設。
- `AX_CHAIN_WIDTH_BY_BATCH` 對 chain lane 已實作，測得與最佳固定寬度相差 1% 內（`performance.md:509-514`），本身不構成收益。
- 27B NVFP4 單客戶落後 vLLM：在 2026-11-28 以 Humming + admission 重測後已轉為領先（`performance.md:92-94, 1040-1042`），但受發現 3 的版本綁定影響。
- `AX_DFLASH_DRAFT_VOCAB`：節省 <1% 的 round，無端到端收益（`performance.md:1291-1299`）。

未執行 `verify_project`：本次為唯讀分析，無檔案變更，沒有可驗證的程式修改。
