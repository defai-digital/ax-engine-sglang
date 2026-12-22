## Thor NVFP4 設計審查（ccc5db3，只讀檔案，沒有在 GPU 上跑過）

### 兩個 runtime 上實際會啟用的功能

| 功能 | Qwen4 / 0.5.24.dev1（DFLASH） | Qwen3.8-27B Tendem / 1.0.0（FC1_DFLASH_TREE） |
|---|---|---|
| 版本閘門 | 必須設 `AX_ALLOW_UNTESTED_SGLANG=1`（`compat.py:101`、`run_qwen4_5090.sh:124`） | 通過 |
| TreeSpec / ax_chain / ax_btree / fc1_branch64 | **不跑**：`defaults.py:859` 會拒絕 tree | 會跑：1 個請求用 tree，2–4 個請求用 btree |
| stable HC | 只在設 `AX_QWEN4_STABLE_HC=1` 時跑 | 不適用 |
| GDN replay、SM110 的 TREE_CONV/FINISH/SNAPSHOT、VERIFY_TILES/VIEWS/CONV | 不跑（`defaults.py:871` 提早 return） | 自動啟用（`defaults.py:1072-1081`、`:480`） |
| tendem 量化補丁 | 不跑 | 只在 `AX_LATTICE=1` 時跑（`plugin.py:268`） |
| kv_direct | 預設關閉；width 4 不符合 `block_size != 8` 的條件，所以會走回原生路徑（`ax_dflash_kv_direct.py:92`） | 預設關閉；4 個 slot 加 `AX_BTREE=4` 時，greedy 流量幾乎沒有 chain round。推測只在 width 8 的 chain round 才進得去，目前沒有量測 |
| SM110 節點表 `2:32,5:16` | 不適用 | **不會自動套用**：slot 數 4 小於 5（`defaults.py:650`）。refresh bench 另外手動強制 `2:16`（`bench_thor_v1_refresh.py:111`） |

### 路線 A：Qwen4-35B-A3B + DFlash2（Thor-01）

**A1（穩定性風險，有證據，優先處理）**
- **問題**：`plan()` 在 Qwen4 分支提早 return（`defaults.py:858-871`），所以後面 `:905-910` 的 SM11x NVFP4 MoE CUTLASS 預設不會執行；而 `_plan_qwen4_width` 只處理 `(12,0)`（`:182`）。
- **後果**：在 Thor 上沒有手動加 `--moe-runner-backend flashinfer_cutlass` 時，會選到 TRT-LLM FP4，graph warmup 因缺 `g1_scale_c` 而崩潰。REPORT 第 20-23 行就記錄過這次失敗。
- **介入**：在 return 前，對 `capability[0]==11` 加上 NVFP4 MoE 的條件，套用 CUTLASS 預設。
- **guard**：限 TP1/PP1/DP1、使用者沒有明確指定 backend、非 parity。
- **最小測試**：在 `test_defaults` 用 Qwen4 NVFP4 加 `(11,0)` 呼叫 `plan()`，結果應為 CUTLASS；明確指定的 flag 要保留；`(12,0)` 的行為不變。
- **另一種解釋**：pinned build 的 `auto` 也可能之後被修好，所以要用 `/server_info` 確認實際 resolve 出來的 backend。

**A2（假說，先追蹤再動手）**
- **現象**：stable HC 讓同負載下的重複結果穩定了，但 C1 對 C4 只有 1/24 完全相同，而且有些在第一個 token 就分歧。
- **推測**：第一個 token 由 prefill 產生，所以 breakable prefill bucket 與 MoE 列數隨批次組成改變，比 DFlash2 commit 更可能是原因。
- **做法**：仿照 27B 的 schedules 研究，記錄每個 forward 的成員與模式，再決定方向。
- **熱路徑成本**：81 個 mixer 改走 compiled fallback 的單獨成本沒有量過。C1 在 Thor-02 是 −1.5%，所以 C4 的 +10.9% 不能歸因到 kernel 本身。

### 路線 B：Qwen3.8-27B NVFP4 + Tendem 混合 NVFP4 drafter（Thor-02）

**B1（熱路徑，假說，排第一）**
- **問題**：refresh bench 在 2–4 個請求時強制用 16 個節點。但 SM110 文件寫的是「16 個節點在 4 個 client 時沒有比較快」，在 2 個請求時 math/chat 還會輸（`defaults.py:566`、`:613`）。
- **介入**：用 `AX_BTREE_NODES_BY_BATCH=0`，或在 4 個 slot 時用 `2:32,4:16`，和 `2:16` 對照。只改樹的形狀，不改驗證契約。
- **另一種解釋**：混合 NVFP4 drafter 的 lattice 分佈不同，16 個節點可能剛好比較適合它。

**B2（熱路徑）**
- **問題**：同一批次裡只要有一個 sampled、logprob 或 grammar 請求，整批都會退回 width 8 的 chain round（`ax_chain.py:275`、`policy.py:24-27`），失去 btree 實測的 +17–29%。
- **做法**：先用 ccc5db3 新增的 fallback 計數，量出真實流量裡的比例，再決定要不要處理。

**B3（可靠性）**
- **問題**：`enable_tendem_quantization` 在類別的 `supports_quantization` 不剛好是 `False`，或 producer 字串不完全相同時，會靜默不做任何事（`tendem.py:54,62`）。
- **證據與缺口**：AX 的 NVFP4 drafter 在 1.0.0 可以啟動、stock 不行，但光看 `tendem.py` 證明不了 1.0.0 上是靠哪條路徑載入的。
- **介入**：啟動時記錄量化與 BF16 的 draft linear 層數，和 `hf_quant_config` 的 exclusions 比對；不一致就報錯。
- **最小測試**：模擬類別沒有該屬性的情況，斷言會發出警告。

**次要風險（假說）**：Triton 快速路徑用 reservation 當 mask 的上界（`fc1_branch64.py:13-42`），只有在 `AX_CHECK` 下才驗證 bound 不小於 prefix。目前 3,290 個 plan 都通過，但還沒在接近 context 上限並觸發 retract 的情況下測過。

### 配對服務實驗

兩台跑的是不同模型和 runtime，**只能在同一台內配對**，不能拿兩台互相比較。

- **設計**：每台至少 4 組相鄰重啟，啟動順序交替。Tendem 每種 workload 至少 72 個 prompt（code/math/chat）；先前 10 個 prompt 的 A/B 曾經誤導結論。C1/C2/C4/C4/C2/C1，greedy，128 個 token。
- **Thor-01**：不加 MoE flag 的 AX 預設，對照手動 flag。
- **Thor-02**：`2:16` 對照 `0`，以及對照 `2:32,4:16`。
- **指標**：成對幾何平均比與 bootstrap 95% CI、每次驗證產生的 token 數、每秒驗證次數、p95 TTFT、exact IDs、fallback 計數。

**拒絕條件**（任一成立就不採用）：
- 有任何啟動失敗或請求錯誤；`/server_info` 解析出的設定和預期不同。
- Thor-01 的兩條 lane 解析出的設定不同，或 C1 輸出不是 24/24 相同。
- Thor-02 的 C1 exact IDs 低於 100%（C1 永遠走 32 個節點）。
- C4 的 CI 下界低於 −1%，或 p95 TTFT 惡化超過 5%。
- 每次驗證產生的 token 數下降，但每秒驗證次數的增幅抵不過它。

### 證據與假說

- **有證據**：A1、btree 和 Triton 快速路徑的收益、HC 在同負載下的重現性。
- **假說**：A2 的成因、B1 的方向、B2 的流量比例、B3 的載入機制。
