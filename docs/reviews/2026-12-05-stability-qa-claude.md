# 第二輪 QA 回覆：Qwen4 啟動預設修正之後的熱路徑與穩定性（2026-12-05）

這次只讀不改。依據 `results/sm120_qwen4_launch_defaults/REPORT.md`、`defaults.py`、`qsa_short_context.py`、`run_qwen4_5090.sh`、`bench_qwen4_dflash2.py`，以及 20e8c60 的 diff 與測試。本機沒有 SGLang 原始碼，所以凡是涉及 SGLang 解析管線順序的判斷，都標為「未驗證」。

## 最重要的新發現：事實 4 的 PRO 6000 數據其實是 A/A 雜訊

`qsa_short_context.py:28` 的條件是 `0 < row_width <= self.token_topk`（2,048）。README 記載 `--context-length 1792` 會產生 1,863 格的實體表。PRO 6000 的 profile 用 `--context-length 2048`，加上 lookahead 與 padding 之後，實體表必然超過 2,048 格，因此每次 forward 都會在 `qsa_short_context.py:29` 走回原生路徑。

結論：PRO 6000 上「AX + short QSA」和「AX defaults」功能上是同一份設定，只多了一段 Python guard。事實 4 測到的「short QSA 比 stock 慢」不是這條路徑的性質。這個判斷是從 README 的規則推出來的，請在 forward 第一次判斷資格時印一行 log 確認。目前 `ax_qsa.py:276` 不論是否符合資格都印「enabled」，收據無法分辨。

這組無意間做成的 A/A 對照，正好量出雜訊有多大：

| PRO 6000 | AX defaults | AX+short（未生效） | 差距 |
|---|---|---|---|
| C1 | 216.4 / 233.7 | 224.0 / 230.5 | +3.5% / −1.4% |
| C2 | 375.4 / 382.0 | 373.3 / 379.1 | −0.6% / −0.8% |
| C4 | 621.8 / 543.7 | 523.8 / 554.6 | **−15.8%** / +2.0% |
| C8 | 936.0 / 834.4 | 936.8 / 847.3 | +0.1% / +1.5% |

另外，「AX defaults」在 PRO 上大致也等同 stock-matched：8 個 slot 時兩者的 admission、寬度與 bucket 相同，Qwen4 的 plan 在 `defaults.py:798` 就提早 return。這兩組對照共同顯示，在 C4/C8，單次 launch 的雜訊約 ±5–16%。

---

## A. `graph_hook` 的穩定性與正確性

**沒有問題的部分**
- 雙重解析：`resolve()` 在 `defaults.py:1077-1079` 由 `_ax_defaults_resolved` 擋住。之後 MoE 與 speculative 兩個 `hook` 會 no-op，但仍會無條件執行 `get_config.cache_clear()` 和 `unresolved_table_error`（`:1199-1202`），所以 env 不會殘留舊值。Qwen4 的 plan 在 `:787-798` 提早 return，不寫任何 env。
- 這一步用原始的 `declare_resolution`、不用 `:1179` 的 wrapper，是正確的。wrapper 會讀 `resolving_view(...).cuda_graph_config`，而這時候它還沒建好。
- attention 步驟：`resolve_attention` 對 DFLASH 不會給出 SM110 的選擇，`resolve()` 第 1102-1109 行的 `early is None` 分支對 Qwen4 不起作用。

**風險，依嚴重度排序**

1. **【回歸風險，中，未驗證】draft KV 的宣告時機變晚了。** `_plan_qwen4_dflash` 原本在 `handle_model_specific_adjustments`，現在移到 `handle_cuda_graph_config`。README（第 60 行）和 `:156` 都寫著「在 SGLang 選定 target KV dtype 之前」宣告。若 SGLang 在這兩步之間就推導了 draft KV dtype，宣告會太晚。實測無法排除這點，因為 `run_qwen4_5090.sh` 的所有路徑都傳了 `--kv-cache-dtype bf16`。NVFP4 ModelOpt checkpoint 常帶 `kv_cache_quant_algo: FP8`，在 `auto` 下才會暴露問題。建議在 GPU 上補一次不帶 `--kv-cache-dtype` 的 ax-defaults 啟動，並從 log 確認 draft KV 是 bf16。

2. **【回歸風險，中】預設值可能再次無聲失效。** 0db4f6a 就出過這種事：log 印出 bucket，實際沒有生效。現在還有兩條同類路徑：
   - `_plan_qwen4_width` 第 188-189 行：`cuda_graph_config` 若不是 `Mapping`（字串，或 SGLang 解析後的 dataclass），整個值都被當成「明確的 prefill 設定」。只調 decode 的使用者會失去 bucket，在 5090 上會回到事實 6 的 OOM。測試只用 dict（`test_defaults.py` 的 `decode_only`），沒有涵蓋 SGLang 實際傳進來的型別。
   - `dflash_block_size()` 讀 `speculative_num_draft_tokens`。若未來版本的 SGLang 在 cuda-graph 步驟之前就用 drafter 的 8 填好這個欄位，`:179-181` 會把它當成明確設定，寬度 4 就無聲消失，C8 損失約 20–26%。而 launcher 設了 `AX_ALLOW_UNTESTED_SGLANG=1`，版本升級時不會被擋下。

   **建議：** 在較晚執行的 `hook` 裡加一道宣告後驗證。graph_hook 把它宣告的值記在 server_args 上，之後在 MoE 步驟用 `resolving_view(server_args)` 比對實際的 prefill bucket 與寬度，不符就 raise 或至少大聲 warn。

3. **【低，簡化】parity / replay 分支實際上必定失敗。** Qwen4 DFLASH 加上 parity 時，MoE 步驟會在 `:858-861`（`parity_algorithm_error("DFLASH")`）失敗。加上 `AX_GDN_CHAIN_REPLAY=1` 時，會在 `_plan_gdn_chain_replay` 的 `:295-297` 失敗（要求 27B）。所以 `:1224-1228` 只是先宣告 bf16 draft KV，再晚一步報錯。建議直接在 graph_hook 裡 raise 同樣的 `LaunchConfigError`，訊息比較早出現也比較清楚。

4. **【低，既有問題】使用者的 Qwen4 env 被無聲忽略。** Qwen4 在 `:798` 提早 return，跳過 humming、b12x 等檢查。使用者若對 Qwen4 設 `AX_NVFP4_HUMMING=1`，既不報錯也不生效。
5. **測試缺口：** `test_quality_profile.py:250` 只測 graph 這一步，沒測後續 MoE `hook` 不會重複宣告，也沒測 parity 分支。

---

## B. 有意義的輸出等價門檻

**跨重啟發散不是 SGLang 的一般預期行為。** 同一份報告裡，27B 在 5090 上跨不同的新 server，C2 有 144/144 完全相同。所以這套 harness 加上 SGLang，本身可以跨重啟重現。harness 也排除了：`MEASURED` 的索引固定、`pool.map` 保序、`compare_tokens` 按 index 配對。

Qwen4 連 stock AR 在 C1 都是 0/24，C1 不存在 batch 組成的差異，代表 **Qwen4 路徑上有一個非決定性的 kernel**。候選有三個：
- SM120 的 QSA 原生 top-k：README 第 761 行指出，決定性的 FilteredTopK 在 SM120 上共享記憶體不夠。
- NVFP4 MoE 的 finalize／routing 用了 atomic。
- breakable prefill。

5090 的「AX + short QSA」符合資格，會繞過 top-k 和 indexer，但仍是 0/72，所以 QSA top-k 不是唯一的來源。

**低成本的定位步驟**（一個 pod 小時內）：
1. 在同一個 server 內重複跑。`bench` 路徑已經是 `1 2 4 4 2 1`，產生的 `repeat` 欄位會區分兩種情況：同 server 一致但跨重啟不一致，表示是初始化時的選擇；同 server 也不一致，表示是執行期的 atomic。
2. 統計 `output_position` 的分佈。位置 0 表示問題在 prefill，靠後的位置表示是接近平手時的累積誤差。
3. 逐一切換嫌疑項：`AX_QSA_STABLE_TOPK=1`、改 MoE backend、`--enable-deterministic-inference`。

**建議的門檻，取代逐 token 完全相等：**
- **G1（主門檻，不受內容影響）：greedy 自洽檢查。** 把每個引擎自己吐出的串流，用 stock AR server 做 teacher-forced prefill，取 `return_logprob` 和 top-2。要求每個 token 都是 AR 的 top-1，或與 top-1 的差距小於 ε。ε 用 AR 對 AR 重啟時、發散點上的 logit 差距來校準。差距大於 ε 卻被接受的 token 就是真正的 verify bug。因為它以引擎自己的前綴為條件，不受非決定性影響，成本只是每條串流一次 prefill。
- **G2：** 首個發散位置的分佈。AX 對 stock 的發散不應比 stock 對 stock（A/A）更早，可用中位數比較或 KS 檢定。
- **G3：** 只在 A/A 證明可決定時保留完全相等門檻：27B 各條路線、verified profile、同 server 內的重複。
- 2/192 對 0/192 不構成任何品質證據，報告裡應明寫這一點。

---

## C. 量測協定夠不夠支撐去留決策

**目前每格兩次 launch，不足以判斷 ±5% 以內的差異。** 以 PRO 的 A/A 估算，C4/C8 單次 launch 的 SD 約 6%。若要以未配對設計偵測 5% 差異，每個設定需要約 20 次以上的 launch，成本不可行，必須先降低每次 launch 內的變異。另外還有兩個混淆因素：
- 降序重啟時 C8 是第一個計時的 pass。PRO 上三個 DFlash 組的 C8 在重啟後都比較低（−1.6%、−10.9%、−9.6%），這是順序效應，不是引擎差異。
- 24 個請求在 C8 只有 3 個 wave，wall time 被最後一個拖尾請求主導。

**成本最低、又可靠的做法：**
1. **主指標**改為依 prompt index 配對的平均請求時間。依記憶檔，tok/s 是拖尾雜訊。這些數據已經在收據裡，現有的 archive 可以重新分析，零成本。
2. **把效果拆成兩部分：** 每回合時間（kernel 速度，幾乎不受內容影響）和平均接受長度（`spec_verify_ct`／輸出 token 數）。寬度與節點表的決策，應先看這兩者是否朝預期方向移動，再用一次端到端 ABBA 確認。
3. **每次 launch：** 先完整掃一輪所有並行度作為暖機，再做升序加降序兩輪計時，每格取中位數；C8 的計時請求至少 64 個（≥8 個 wave）。用已經採樣的 GPU telemetry 剔除 SM clock 降頻的 pass。
4. **決策規則：** 每個設定 3 次 launch、交錯排列（ABBA BA），三組配對的方向一致，且合併後的差距大於 2 倍 A/A SD。A/A 對每種 GPU、每個 runtime 只需校準一次。差異內容較多的實驗（節點表）需要約 200 個 prompt（依記憶檔，10 個 prompt 的實驗曾經誤導）。
5. **效果 ≥15% 的決策兩次 launch 就夠。**

**套用到兩個預設：**
- **寬度 4：保留，證據確定。** PRO C8 從 732.9/724.4 升到 929.5/905.5 與 936.8/847.3，0db4f6a 時也量到 1,001 對 825。5090 C4 從 575/582 升到 633–716。效果遠大於 A/A 雜訊。
- **節點表 2:32,4:16：可以保留，但標為暫定。** C2 輸出 144/144 完全相同，行為不變。C4 的 6 個格子方向一致（−0.1 至 −5.4%），但幅度接近雜訊，而且有輸出內容的混淆。請用 200 個 prompt 加上「接受長度 × 回合時間」的拆解來確認。

---

## D. `AX_QSA_SHORT_CONTEXT` 在 launcher 的預設

**建議：launcher 預設改為 0（保持 opt-in），不要依 GPU 或並行度自動開啟。** 理由：
- PRO profile 上它根本不會生效（見開頭），預設開啟沒有意義，也讓收據誤導人。
- 5090 上它符合資格，但沒有證明有勝場。對照 AX defaults：C1 +4.5%/−5.4%、C2 +1.4%/−9.0%、C4 +5.6%/−3.2%，兩次平均是 C2 −3.8%、C4 +1.3%。
- **launcher bug：** `run_qwen4_5090.sh` 的 `AX_QSA_SHORT_CONTEXT="${AX_QSA_SHORT_CONTEXT:-1}"` 同時作用在 `ax` 和 `ax-defaults` 兩條路徑。直接執行 `ax-defaults` 會得到 short QSA=1，與路徑名稱和 plugin 預設都不符。報告重現時必須明確設 `=0` 才是「defaults」。
- 另外，`ax` 路徑在 4 個 slot 時多傳 `--min-free-slots-delay 1`，而 `stock-matched` 在 4 個 slot 時不傳。所以 5090 上的 `ax` 對 `stock-matched` 同時差了兩個變數，不是配對比較。
- 同時加上前面提到的「符合資格」log，並在 README 註明需要 `context-length ≤ 約 1,977` 才會生效。這個上限由 1792 → 1863 的 padding 反推，請實測確認。

---

## E. 剩餘機會，依預期價值排序

1. **量測基礎建設**（C 的第 1–3 點與 B 的 G1）。剩下的決策都在 5% 以內，雜訊卻是 ±10%；不先做這個，後面的項目都無法驗收。成本最低、價值最高，第 1 點可以直接拿現有 archive 重算。
2. **Qwen4 非決定性的根因**（B 的定位步驟）。這不是速度問題，但能恢復完全相等門檻，讓每次回歸檢查都便宜很多。`AX_QSA_STABLE_TOPK=1` 要和同 server 重複、首個發散位置一起測，單獨測無法下結論。
3. **GDN commit 與 drafting 重疊**（`ax_gdn_chain_replay.py:71` 的同步 `fold`），估計 6–9%。只影響 27B 的 replay 與 tree 路線；Qwen4 不走 replay（`:295` 會拒絕），所以 Qwen4 拿不到這份收益。
4. **Qwen4 寬度 4 之下的單回合 profile**（C8，nsys）。目前 AX 對 Qwen4 除了啟動預設，沒有可量到的熱路徑收益（AX defaults 約等於 stock-matched）。在 MoE GEMM（每回合 16–32 列）、QSA indexer、attention、host 之間要先知道時間怎麼分配，才能排序後續工作。可以順便便宜地測 C8 下寬度 3 的效果（一個 flag）：寬度 4 的接受長度 2.36，每回合更便宜可能還有餘地。這不屬於已關閉的 MTP 寬度表。
5. **擴大 short QSA 的適用範圍：預期價值低。** 5090 上沒有證明的勝場，暫不投入。

已關閉、不再提：host plan reuse 與 KV direct、draft vocab、FP8 tactic、MTP 寬度表。

---

## 新提交的回歸風險摘要

| 提交 | 風險 | 嚴重度 |
|---|---|---|
| 20e8c60 | draft KV 宣告延後到 cuda-graph 步驟；實測都傳了 `--kv-cache-dtype bf16`，問題被遮蔽 | 中（未驗證） |
| 20e8c60 | 非 Mapping 的 `cuda_graph_config`、或提早填好的 `num_draft_tokens`，會讓 bucket 或寬度 4 無聲失效；缺少宣告後驗證 | 中 |
| 20e8c60 | parity / replay 分支宣告後必然在後面報錯 | 低 |
| 1ec18f2 | `ax-defaults` 路徑繼承 short QSA=1；`ax` 路徑在 4 slot 多了 admission，不是配對比較 | 中（讓量測被誤讀） |
| 8d63a1e | 事實 4 的 PRO 結論是 A/A 雜訊，報告應更正 | 中（決策依據有誤） |
