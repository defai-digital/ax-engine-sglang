# SGLang 1.0.1 移植：樹狀驗證與 chain 熱路徑

請獨立做唯讀評審。不修改檔案、不執行測試、不連線、不啟動伺服器或代理，也不讀 `docs/reviews/` 內的
其他評審。這個分支把 AX 外掛從 SGLang 1.0.0 移到 1.0.1，尚未在 GPU 上執行過。請找出實際能觸發的錯誤，
特別是**不會報錯、只會悄悄失效**的修補。

已定案，不必討論：只支援 SGLang 1.0.1。另有獨立的 Qwen4 build（`0.5.24.dev1+gcd1dc28`），其路徑維持原樣。
`ax_gdn_*`、`ax_state_cap`、`ax_dflash_*`、`ax_eagle_sampling`、安裝程式與 doctor 由其他人同時修改，
這次不審。

## 閱讀順序

上游離線副本在 `results/sglang_1_0_1_port/raw/upstream/`（Git 忽略）：`v100/` 是 1.0.0，`v101/` 是 1.0.1，
內容為 `sglang/srt` 的部分目錄。`tree_worker_generated.py` 是用下列程式從 1.0.1 產生的 worker。

1. `ax-engine-sglang/ax_engine_sglang/worker_gen.py`，再看 `tree_worker_generated.py` 的
   `forward_batch_generation` 與兩個 `_ensure_*_buffers`。對照 `v101/speculative/dflash_worker_v2.py` 和
   `v101/sampling/sampling_pipeline.py`（`bind_verify`、`VerifyRows`、`adjust`、`commit`）。
2. `ax-engine-sglang/ax_engine_sglang/ax_chain.py`：`tree_round`、`install`、`narrow`、`begin_round`、
   `record_accept`、`_check_buffer_set`、`_swap_accept_buffers`，以及較窄的 draft runner 如何建立。
3. `ax-engine-sglang/ax_engine_sglang/ax_lattice.py`，對照 `v101/speculative/dflash_worker_v2.py` 的
   `_SelectorDraftSampler`（`_resolve_rows`、`__call__`、融合選取）。
4. `ax-engine-sglang/ax_engine_sglang/fc1_branch64.py`、`ax_btree.py`、`ax_fast.py`，對照
   `v101/speculative/eagle_worker_common.py` 的 `run_eagle_verify`。
5. `ax-engine-sglang/ax_engine_sglang/plugin.py` 的 `TreeSpec`，對照 `v101/speculative/spec_registry.py`
   和 `v101/managers/scheduler.py` 對演算法物件的呼叫。

## 要回答的問題

1. 窄化後的 chain 回合，`verify` 綁定的列、位置、長度和後面的 `adjust`、accept、`commit`、logprob、
   sampling mask 是否都用同一個寬度？`record_accept` 記到的長度是否正確？
2. 樹狀回合提早返回時，是否略過了 1.0.1 一般回合新增、但後續回合依賴的步驟？
3. lattice 取樣器在 graph 擷取與重播時，依請求槽位讀到的取樣參數是否正確？批次大於取樣器容量時會怎樣？
4. 每種寬度各自保存的緩衝區是否完整？有沒有 1.0.1 新增、隨寬度變動但沒有切換的狀態？
5. `TreeSpec` 把所有公開方法委派給 DFLASH，有沒有哪個方法不該委派，或哪裡會比對演算法身分而漏掉它？
6. 還有哪些 `getattr(..., 預設值)`、上游已不再呼叫的掛鉤，或名稱已變的屬性？

## 回覆格式

用繁體中文，最多 900 字。依嚴重程度列出問題，每項要有相對路徑與行號、觸發條件、可觀察的錯誤、最小修正
和驗證方式，並標明「已在原始碼證實」或「推測」。查過而沒有問題的題號也請列出。沒有把握就說沒有把握。
