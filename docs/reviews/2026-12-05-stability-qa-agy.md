以下為針對 Qwen4 啟動預設值修正後的熱路徑（hot path）與穩定性唯讀審查（未修改任何檔案）。

---

### A. `defaults.py` 中 `graph_hook` 的穩定性與正確性審查

整體而言，將解析時機前移至 `handle_cuda_graph_config` 確實解決了 `0db4f6a` 中 SGLang 過早折疊 `cuda_graph_config` 的問題，但透過比對 [`graph_hook`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1209-L1229)、[`resolve()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1073-L1119)、[`resolve_attention()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1122-L1154)、[`declare()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1179-L1193) 與其他 hooks，仍存在以下幾點隱患與耦合風險：

1. **使用者覆寫 `--speculative-dflash-block-size` 時會連帶失去 Prefill Graph Buckets 保護（高風險）**
   - 在 [`_plan_qwen4_width`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L178-L200) 中，若使用者明確傳入 `--speculative-dflash-block-size` 或 `--speculative-num-draft-tokens`（例如想測試寬度 `8` 或固定 `4`），函式會在第 181 行提前 `return`，導致後方的 `cuda_graph_backend_prefill="breakable"` 與 `cuda_graph_bs_prefill=[32, 64, 128, 256]` 完全不會被設定。
   - 同理，第 182 行要求 `max_running_requests in (4, 8)` 才設定 buckets。若在 RTX 5090 上手動指定寬度 `8` 或不同的 slot 數且未手動補齊 prefill buckets，SGLang 仍會嘗試擷取高達 4,096 tokens 的 prefill graphs 而觸發 VRAM OOM。建議將 prefill buckets 的預設邏輯與寬度覆寫解耦。

2. **`graph_hook` 呼叫 `resolve()` 時未傳入 `on_env_change=get_config.cache_clear`**
   - [`hook`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1195-L1203) 會傳入 `on_env_change=get_config.cache_clear` 並在最後再次清除快取及檢查 `unresolved_table_error(get_config())`。
   - [`graph_hook`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1223) 直接呼叫 `resolve(server_args, load=read_json, declare=declare_resolution)`，未傳 `on_env_change`。雖然目前 Qwen4 原生 DFlash2 在 [`plan()`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L787-L798) 中提早返回且未設定任何 `result.env`，而且後續的 `hook` 仍會執行 `get_config.cache_clear()`，但若未來 `plan()` 為 Qwen4 新增環境變數，這段期間讀取 `get_config()` 將拿到過期快取。

3. **`declare_resolution` vs `declare` 的差異與安全邊界**
   - `graph_hook` 傳入 `declare_resolution` 而非 `declare` 是正確的，因為 `handle_cuda_graph_config` 尚未執行，此時 `resolving_view(server_args).cuda_graph_config` 仍未建構；但若未來 Qwen4 路徑也設定 `disable_prefill_cuda_graph` 或 `cuda_graph_max_bs_decode`（`declare()` 專責補寫入已建構的 `cuda_graph_config`），兩者行為需保持一致（目前因在 `previous(server_args)` 之前執行，只要旗標存在，`handle_cuda_graph_config` 會一併處理）。

4. **雙重解析與 `parity` / `AX_GDN_CHAIN_REPLAY=1` 分支的時序**
   - 正常 Qwen4 DFlash2 路徑在 `graph_hook` 內透過 `resolve()` 設下 `_ax_defaults_resolved = True`，後續 `handle_moe_kernel_config` 與 `handle_speculative_decoding` 的 `hook` 會直接略過 `plan()`，不會發生雙重解析；`resolve_attention()` 也會因 `tree_attention_candidate()` 對 `DFLASH` 回傳 `False` 而無副作用。
   - 在 `else:` 分支（`parity_requested` 或 `AX_GDN_CHAIN_REPLAY=1`），`graph_hook` 只執行 `_plan_qwen4_dflash` 並宣告 `speculative_draft_kv_cache_dtype="bf16"`，不設 `_ax_defaults_resolved`，交由後續 `hook` 在 `plan()` 中拋出 `LaunchConfigError`（如 `parity_algorithm_error` 或要求 27B GDN target）。這不會造成錯誤放行，只是失敗點延後到 MoE/speculative step。

---

### B. 面對 Stock AR 跨重啟 `0/72` 匹配率，什麼才是有效的品質／輸出一致性門檻？

1. **跨重啟貪婪（greedy）分歧是否為預期行為？**
   - 在 [`REPORT.md`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md#L86-L95) 中，連停用外掛的 **Stock AR**（`temperature=0`、`--disable-radix-cache`、`--disable-flashinfer-autotune`、`--random-seed 42`）在 RTX 5090 與 PRO 6000 上跨重啟皆為 `0/72` 與 `0/96`（意即包含 C1 單請求在內也未重現）。這代表非決定性不僅來自多請求動態批處理，更來自 SM120 上 NVFP4 MoE／FlashInfer／QSA 等核心的浮點歸約順序（split-K / atomic 等）在長達 128 tokens 的自回歸過程中放大了近乎平手的 logit 差異。
   - 因此，**「128-token 完整輸出序列逐字完全一致」在伺服器層級（serving level）對 Qwen4 NVFP4 並不適合作為回歸測試門檻**。

2. **建議改用的實質回歸驗證指標：**
   - **接受長度分佈（Acceptance Length $\tau$）與驗證核對**：在相同 prompts 上監控每輪平均／中位數接受 token 數（例如 width 4 應穩定落在 ~2.36 左右）及拒絕率分佈；若外掛引入索引或狀態錯誤，接受率會出現結構性崩跌。
   - **Kernel 層級與單步 Logit／Top-1 容差檢查**：在凍結輸入與單步（1-step）forward 下，比對 target verify 與 reference 的 logits 最大絕對誤差（max-abs-diff）或 KL 散度，並保留 `AX_QSA_CHECK=1` 類型的結構性不變量檢查（確保 QSA ring slot 未被覆寫、GDN 狀態正確回滾）。
   - **任務準確率基準（Task-level quality gate）**：以 [`eval_quality.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/baselines/eval_quality.py) 等資料集測試（pass@1 / exact match）搭配統計信賴區間，取代逐 token 序列比對。

---

### C. ±5–10% 重啟波動下的基準測試協議評估與低成本改進

1. **現有協議是否足以支撐預設值決策？**
   - **Qwen4 寬度 `4`（高併發）**：**足夠**。PRO 6000 C8 從 width-8 的 `732.9 / 724.4` 提升至 width-4 的 `929.5 / 905.5`（修正 buckets 後 `936.8 / 847.3` tok/s），增幅遠大於 ±5–10% 雜訊。
   - **Qwen3.8-27B `AX_BTREE_NODES_BY_BATCH=2:32,4:16`（RTX 5090）**：**證據力有限但方向一致**。C2 下輸出 `144/144` 完全一致，請求時間僅差 `-0.4%..-1.0%`（屬雜訊內中性結果）；C4 請求時間縮短 `-2.6%..-5.4%`，但只有 `31/144` 輸出一致，時間差混入了不同生成內容與接受長度的影響。作為預設值可維持，但無法僅靠此 2 次啟動確認精確加速幅度。
   - **小幅差異（1–5%，如 `AX defaults` vs `Stock DFlash2`）**：**不足**。兩次啟動在 PRO C4 出現 `+4.6%` 與 `-7.1%` 的劇烈擺盪，無法區分真實效應與雜訊。

2. **最低成本的協議改進建議：**
   - **主要指標**：以 **每請求平均延遲（Mean request ms）** 或 **每驗證步耗時（ms/step）搭配平均接受長度 $\tau$** 作為主要指標，取代單純看總 `output tok/s`（因為輸出內容分歧會直接改變接受長度，進而扭曲 `tok/s`）。
   - **啟動次數與順序**：採用 **4 次交錯啟動（A-B-B-A）**，在決定性的高併發（如 C4/C8）集中資源，減少不必要的低併發重複。
   - **Warmup 調整**：目前每次僅 8 個 warmup（且啟動腳本帶有 `--skip-server-warmup`），建議在計時前先執行涵蓋目標併發度的 **16–24 個 warmup 請求**，並從已收集的 GPU 遙測確認頻率與溫度已進入穩態。

---

### D. `AX_QSA_SHORT_CONTEXT` 是否應繼續在 `ax` 啟動路線中預設開啟？

**不應預設開啟，建議改回 opt-in（預設 `0`）。**

- 在 [`run_qwen4_5090.sh`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/run_qwen4_5090.sh#L73) 中目前寫死 `AX_QSA_SHORT_CONTEXT="${AX_QSA_SHORT_CONTEXT:-1}"`。
- 根據 [`REPORT.md`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md#L62-L75) 的實測數據：
  - 在 **RTX PRO 6000 C4** 上，`AX + short QSA` 在**兩次啟動皆慢於 Stock DFlash2**（`523.8 / 554.6` vs `594.4 / 585.0` tok/s），且 p95 TTFT 明顯惡化（`135.1 / 114.4` ms vs `81.5 / 92.1` ms）。
  - 在 **RTX 5090** 上，`AX + short QSA` 跨重啟波動極大（C4 `716.4 / 634.4`），相較未開啟時的 `AX defaults`（`678.3 / 655.4`）並無穩定優勢。
- 將預設改為 `AX_QSA_SHORT_CONTEXT="${AX_QSA_SHORT_CONTEXT:-0}"` 可與 [`defaults.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py) 保持一致，避免在實驗或基準測試中預設引入負向回歸。

---

### E. 剩餘熱路徑與穩定性優化機會排序（依預期價值）

排除已結案項目（host plan reuse / KV direct、draft vocab、FP8 tactics、MTP batch-width table），建議優先順序如下：

1. **GDN commit / drafting 重疊執行（預期收益 ~6–9%，最高效能 EV）**
   - [`ax_gdn_chain_replay.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py#L71-L80) 中的 `fold(...)` 目前在 commit 路徑上同步執行，直接阻塞後續 drafting。將 GDN 狀態折疊與 drafter 計算重疊（overlap）或非同步管線化，是 Qwen3.8-27B replay/chain 路徑最明確的熱路徑收益。

2. **在 SM120 上實測 `AX_QSA_STABLE_TOPK=1` 探針（最高診斷與穩定性 EV）**
   - 目前 [`ax_qsa.py`](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_qsa.py#L279-L287) 已有 `stable_topk` 實作，但僅有 CPU 測試驗證。在 SM120 上實測開啟 `AX_QSA_STABLE_TOPK=1`，可直接驗證 `0/72` 跨重啟分歧是否源自 QSA Top-K 的非決定性，並評估是否能收斂 ±5–10% 的重啟變異（若不先壓低基準測試雜訊，後續任何 3–5% 的熱路徑優化都將難以驗證）。

3. **確立以「每請求平均時間／步均耗時 + $\tau$」為核心的基準測試規範（必要基礎設施 EV）**
   - 配合 A-B-B-A 交錯啟動，解除目前輸出分歧對延遲／吞吐量判讀的干擾。

4. **排查 PRO 6000 C4/C8 下 `AX defaults` p95 TTFT 偏高原因（中等 EV）**
   - 在相同寬度、buckets 與 `--min-free-slots-delay 1` 下，PRO 6000 C4/C8 的 `AX defaults` p95 TTFT（`86.8 / 121.9` ms 與 `112.8 / 124.5` ms）仍高於 `Stock DFlash2`（`81.5 / 92.1` ms 與 `98.5 / 95.8` ms）。檢查 `ax-engine` 在預設無 `AX_QSA_SHORT_CONTEXT` 時仍有哪個 hook 或 prefill 路徑增加了排隊／首字延遲，具有明確的修復空間。
