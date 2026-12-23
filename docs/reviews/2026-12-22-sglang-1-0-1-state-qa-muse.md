結論：移植主體一致，沒找到必現的靜默錯誤。1 個中風險（Q3）、2 個低風險附帶（Q1、Q2）、1 個驗證缺口（Q5）。以下路徑皆為工作區相對路徑。

## 問題（依嚴重程度）

**1. [Q3・中] eager pool 預填的 -1 列直讀直寫 row 0，與上游語義分歧。機制已證實，觸發推測**
- 位置：[ax_gdn_prefill_pool.py](ax-engine-sglang/ax_engine_sglang/ax_gdn_prefill_pool.py)`:49-55`（`clamp(min=0)`，不傳 `output_state_indices`）。
- 上游語義（[state_pool_io.py](results/sglang_1_0_1_port/raw/upstream/v101/layers/attention/linear/kernels/state_pool_io.py)`:19-32`）：slot 0 是 padding sink，gather 對 idx≤0 讀零、scatter 對 padding 列寫零，row 0 恆零。AX 版 padded 列讀 row 0 現值並寫回算出的 final state；多列共享 row 0 形成競寫。圖路徑不受影響：padded 模式傳 `output_state_indices`（-1 讀零且跳寫，[gdn_prefill.py](results/sglang_1_0_1_port/raw/upstream/v101/flashinfer/gdn_prefill.py)`:2675-2676`）、exact 模式切掉尾巴。
- 觸發：同一個 extend 出現非空且 `cache_index=-1` 的列（是否發生未能證實）；零長列若會寫回也會污染。
- 可觀察：row 0 被污染後，後續 -1 列讀到垃圾初態，靜默錯輸出，無報錯。
- 最小修正：eager 路徑比照圖路徑 trim 尾端空 extend，或偵測到 -1 即走回原路。
- 驗證：CPU 單測構造帶空尾巴的 extend，比對 row 0 與輸出。

**2. [Q3 附帶・低]「省略 output indices 以保留 CP」只對 DSL-CP 成立。已證實**
- 兩個 Cake CP 自動帶都要求 `state_indices is None`（[gdn_prefill.py](results/sglang_1_0_1_port/raw/upstream/v101/flashinfer/gdn_prefill.py)`:1194,1321`），而本路徑傳了 `state_indices`；DSL-CP 仍可走（`:1486` 允許 indexed pools），傳了 output indices 則全部 CP 都關。stock gather 路徑兩者都不傳，CP 資格最全。註解 `:49-50` 寫得太滿，建議改寫；效能已有量測，不必改碼。驗證：打 log 確認實際進哪個 kernel。

**3. [Q2 附帶・低中] tree+replay 的 conv 視窗未納入任何預算。機制已證實，量級推測**
- replay 生效時預算跳過全部 intermediate，只收 raw 環；但池子仍按 max_spec（tree=64，[kv_cache_configurator.py](results/sglang_1_0_1_port/raw/upstream/v101/mem_cache/kv_cache_configurator.py)`:2043-2047`）配置視窗，且 tree topk=2（[plugin.py](ax-engine-sglang/ax_engine_sglang/plugin.py)`:39`）走 dense，約 DFLASH 的 19 倍欄數。
- 觸發：tree+replay（SM100/110/120 多使用者 tree 預設開）。可觀察：KV 被高估約數百 MB~GB（推測），高水位 OOM 或靜默擠壓。
- 最小修正：把 conv 視窗位元組加入 ring 預算。驗證：看啟動日誌 `intermediate_conv_window_cache` 大小。

**4. [Q1 附帶・低] commit 傳 int32 的 step 索引，上游用 int64。差異已證實，影響推測**
- 位置：[ax_gdn_chain_replay.py](ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py)`:77`；上游同分支（[spec_utils.py](results/sglang_1_0_1_port/raw/upstream/v101/speculative/spec_utils.py)`:1167-1176`）走 int64。推測無影響（值很小）。最小修正：`commit_lens.to(torch.int64)-1`。驗證：GPU 跑 chain commit 比對。

**5. [Q5 附帶・低] tree+replay 繞過上游 topk 檢查。缺口已證實，正確性推測**
- 上游 linear 步驟要求 replay 配 topk∈{None,1}（[attention_hook.py](results/sglang_1_0_1_port/raw/upstream/v101/arg_groups/attention_hook.py)`:497-505`），執行在前；tree 的 topk=2 在較後的 speculative hook 才宣告（[plugin.py](ax-engine-sglang/ax_engine_sglang/plugin.py)`:39`）。推測無礙（chain round 線性、tree round 繞過 ring）。驗證：GPU 比對開關輸出。

## 查過無問題
- **Q1 主體**：配置（slot 環）、verify 寫入（[gdn_backend.py](results/sglang_1_0_1_port/raw/upstream/v101/layers/attention/linear/gdn_backend.py)`:2015-2093` 以 `cache_indices` 寫環）、commit 讀取（`:75` working slots）同為 slot 索引；列數兩邊同源 `fold_record_len`。已證實。
- **Q2 主體**：radix 開/關/指定大小三分支走同一改寫，POS 快照加全寬 conv 與配置相符，ratio 求解式核對無誤。已證實。
- **Q4**：replay 池與 POS 池 conv 視窗同全寬；checkpoint 在覆寫前先寫，`verify_prefix` 由 tree verify 設定；直接寫入不讀 `intermediate_ssm`。已證實。
- **Q5 主體**：之後步驟只在 None/auto 時填值，使用者明確值皆有守衛；attention 延遲宣告分支會主動刪除。已證實。

限制：本會話禁 shell，未看 `git diff` 也沒執行程式；Q3 觸發率與 Q2 量級需 GPU 確認。
