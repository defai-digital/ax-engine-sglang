I'll start by reading the key artifacts: the report, the current defaults.py, and the launcher, then trace the hook ordering.
Report read. Now let me examine the core implementation files.
Now the critical part — the rest of defaults.py with `resolve()`, `graph_hook`, and hook registration.
Now let me trace the hook ordering and the QSA paths. I'll run targeted greps while delegating two independent digs.
There's a prior panel trace for this same brief. Let me delegate three independent scopes while I read the previous round's findings myself.
Subagents can't dispatch (provider config issue — the known default-model drift). I'll do the investigation directly.
SGLang isn't vendored locally. Let me read the existing tests and the previous round's panel answers.
Important: the test at line 247-255 asserts graph_hook declares prefill buckets via `declare_resolution` — not the patching `declare`. Let me verify the QSA and GDN paths plus remaining tests.
Now let me read the QSA short-context implementation and its gating, plus the launcher test coverage.
Now let me check the `_plan_qwen4_width` behavior at the parity/replay branch and confirm the `_ax_defaults_resolved` interaction, plus verify the test suite passes.
Let me verify the test suite passes and check for non-hook `resolve()` callers.
Let me check the test helper and Qwen4 width coverage, then run the suite for evidence.
Tests are green (envelope `41f28a323efe4a15`). I have enough evidence. Let me register the findings.
Now let me record the launcher default and the coverage-gap findings.
Now the protocol finding (question C) and closing the review.
One more concrete hazard I found in `_plan_qwen4_width` that ties directly to fact 6:
審查完成（唯讀，未修改任何檔案）。結論：**request_changes**，6 項發現、4 項阻斷。已登記 finding ID 供後續引用。

## 驗證證據

`verify_project`（review workflow）通過：`tests: passed, envelope=41f28a323efe4a15`（`test_defaults.py` + `test_quality_profile.py`）。typecheck/lint 為 skipped，無證據價值。

**重要限制**：此工作區沒有安裝 SGLang（`glob **/sglang/srt/arg_groups/*.py` 無結果）。因此 SGLang pipeline 順序、`declare_resolution` 重複宣告語意、`resolving_view` 可變性**皆為 UNVERIFIED**。以下發現全部建立在 repo 原始碼、報告與綠燈測試之上，未依賴上游推測。

## 阻斷項（4 HIGH）

**1. `graph_hook` 沒有後置條件** — `defaults.py:1209-1229`
hook 是 Qwen4 width-four 與 prefill buckets 的唯一早期宣告點，但沒有任何機制驗證它真的執行過。SGLang 改名該步驟、或該階段 CUDA probe 失敗（`device_capability()` 在 `defaults.py:1031-1044` 捕捉所有例外回傳 `None`），`resolve()` 就靜默無動作，退回 `0db4f6a` 的 4,096-token capture VRAM 耗盡。現有測試（`test_quality_profile.py:250`）**手動呼叫**該 hook，所以套件保持綠燈而生產環境回歸。

**2. 雙重讀取 config.json 無分歧防護** — `defaults.py:1212`
`read_json` 吞掉所有例外回傳 `None`（`defaults.py:1025-1028`），此時 `is_qwen4(None)` 為 False，整個 Qwen4 區塊（含 `Qwen4MoeConfig` 能力檢查）被跳過；稍後 `resolve()` 重新讀取後才套用 defaults — 但那時 `cuda_graph_config` 已折疊完畢。程式碼自己針對 attention hook 記錄了完全相同的危害並做了防護（`defaults.py:1102-1107`），此處卻沒有。

**3. `AX_QSA_SHORT_CONTEXT` 仍在 `ax` route 預設開啟** — `run_qwen4_5090.sh:73`
報告顯示 PRO C4 兩次啟動都慢於 stock（523.8/554.6 vs 594.4/585.0）且 p95 TTFT 更差（135.1/114.4 vs 81.5/92.1）。報告自己的重現指令（`REPORT.md:220`）必須傳 `AX_QSA_SHORT_CONTEXT=0` 才能取得 `ax-defaults` 基線 — route 名稱已與實際 flags 不符。README:557 仍宣稱它是收益。

**4. 兩次啟動的協定無法支撐 go/no-go** — `REPORT.md:132-142`
同引擎的啟動間落差 5–13%（5090 C4 AX+short 716.4 vs 634.4；PRO AX defaults 621.8 vs 543.7），等於要判斷的效應量。PRO C8 的 width-four 主張只有一組配對，且 width-8 對照組跑的是較大 bucket set — 報告第 160-163 行自己也說「不建立 bucket 變更單獨帶來吞吐改善」。5090 node table C4 的 -2.6..-5.4% 只有 31/144 輸出相同，時間差混入了不同續寫內容。

## MEDIUM（2）

**5. parity / `AX_GDN_CHAIN_REPLAY` 分支無測試** — `defaults.py:1220-1229`。該分支提前宣告 `speculative_draft_kv_cache_dtype` 卻不設 `_ax_defaults_resolved`，稍後 `resolve()` 會再跑一次。是否重複宣告取決於上游 `declare_resolution` 是否即時寫入 record — 無法在此驗證，也無測試覆蓋。

**6. 明確 width 會在 bucket 區塊之前 return** — `defaults.py:179-181`。使用者若照 reason 字串的建議（`--speculative-dflash-block-size 8 keeps the drafter width`）在 32 GB 5090 上設定，就保留自動的 4–4,096 buckets，正是耗盡 VRAM 的那組設定。launcher 因為第 55、65 行手工傳入兩組 flags 而掩蓋了這點。

## 問題 B、C、D、E 的實質回答

**B（輸出相等性門檻）**：跨重啟 0/72 對 stock AR 也成立，所以「重啟間 greedy 完全相同」不是有效門檻 — 這是批次組成與歸約順序造成的預期 SGLang 行為。可量測的替代方案：單一固定批形（C1、固定 batch、關閉排程重疊）下的啟動內重現性，加上**接受長度分佈**與 **per-round 時間**作為回歸信號，而非 token 序列相等。

**C（最低成本的可靠協定）**：ABBA 交錯設計（A-B-B-A，四個 fresh server，27B node-table 那一段已經這樣做過），主要指標改為 per-request mean（C4/C8），輸出 tok/s 為次要，並加上每輪接受長度計數器，好把時間變化歸因於「更便宜的輪次」而非「不同內容」。

**D**：改為 opt-in（`${AX_QSA_SHORT_CONTEXT:-0}`），另開明確 route，並修正 README 兩處宣稱。

**E（剩餘熱路徑排序）**：GDN commit/drafting 重疊仍是最高期望值（`ax_gdn_chain_replay.py:71` 同步 fold，PRO C8 commit 1.73 ms）。Qwen4 SM120 AR 分歧根因次之，但目前證據顯示即使 `AX_QSA_STABLE_TOPK=1` + deterministic 設定，DFlash2 啟動內也只有 11/24 重現 — 建議先固定首個分歧前綴做逐層比較，而非繼續加探針。

**沒有驗證的部分**：問題 A 的 pipeline 順序本身。建議在有 GPU 的 pod 上，用 `git -C <sglang> grep -n "handle_cuda_graph_config"` 確認該步驟在 `handle_moe_kernel_config` 之前執行，以及 `declare_resolution` 是否會立即寫入 record。這兩點決定了發現 1、2、5 的實際嚴重度。
