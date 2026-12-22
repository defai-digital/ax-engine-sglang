**結論（Verdict）：暫緩釋出**（即使作為 opt-in 亦須先完成端到端冷啟動與完整回答驗證）。離線門檻檢查、source hash 鎖定與 rollback 機制已具備，但尚未取得正式旗標的實機端到端證據。

### 關鍵風險與解決方式（依嚴重度排序）

1. **【已觀察】正式旗標缺乏冷啟動、完整回答一致性與端到端效能驗證（Output parity / Performance）**
   - **位置**：[ax_thor_bf16.py](../../ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py#L22-L54)（`qwen4_tiles`、`_choose_config`）、[run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh#L53-L87)（`thor-deterministic`）。
   - **問題**：現有證據僅涵蓋原型在 640 組孤立形狀與 106,158 次呼叫的 BF16 位元比對及反序微基準測試；不可由微基準推論端到端增益。
   - **驗證方式**：在 Thor 上以 `thor-deterministic triton 4` 與 `8`（width 4、8）交替反序冷啟動 `AX_THOR_BF16_TILES=0` 與 `1`，確認無啟動錯誤、C1/C4/C8 完整 greedy token hash 一致，並實測 TTFT 與 tok/s。

2. **【已觀察】Prefill 對齊與寬度預檢在部分旗標組合下有盲點（Configuration）**
   - **位置**：[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L185-L218)（`_check_thor_prefill_alignment`、`_plan_qwen4_thor`）與 [defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L756-L779)（`_plan_thor_bf16_tiles`）。
   - **問題**：若使用者僅設定 `--decode-attention-backend triton` 而未設 `--attention-backend` 或 `--prefill-attention-backend`，`backend` 會解析為 `None` 而跳過 `_check_thor_prefill_alignment`；此外 `_plan_thor_bf16_tiles` 呼叫 `dflash_block_size(args, None)` 未傳入 `drafter`，省略明確寬度旗標時會提早失敗。
   - **修復方式**：當 `prefill_attention_backend` 未明確指定且未覆寫為非 FlashInfer 時納入對齊檢查，並在 [test_defaults.py](../../ax-engine-sglang/tests/test_defaults.py#L221-L241) 補上該測試。

3. **【假設】匯入時序與 CUDA Graph 並發競爭（Import timing / Graph）**
   - **位置**：[ax_thor_bf16.py](../../ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py#L97-L115)（`install`、`enable_tiles`）。
   - **風險**：`enable_tiles` 雖於 `ModelRunner.maybe_enable_batch_invariant_mode` 才延遲匯入 `batch_invariant_ops` 並以 `installation()` 交易式修補，但若上游或其他外掛更早匯入該模組將讀取舊環境變數；另小 tile（`16x32`、`2 warps`）可能改變 graph 捕獲時間或並發下的 L2／頻寬競爭。
   - **驗證方式**：檢查冷啟動 log 是否無 `_check_backend` 錯誤並印出選用訊息，同時量測 graph 捕獲耗時與尖峰記憶體。

### Tendem 1.0.0 共用評估
若獨立的 Tendem 1.0.0 策略經實證有效，**應共用** `_install_backend`、`_choose_config` 與 source SHA-256 鎖定機制，但須依 runtime 版本（`1.0.0` vs `QWEN4_DAY0_SGLANG`）、1.0.0 對應函式 hash 與獨立的 `tendem_tiles` 規則表參數化隔離，不可共用 Qwen4 形狀表。

### 殘餘不確定性（Residual Uncertainty）
在真實並發 decode／verify／prefill 與 MoE／Attention 交錯執行的 CUDA graph 重播下，較小 tile 增加的 CTA 數量是否會因記憶體頻寬或快取爭用而抵銷單核微基準的加速，仍需實機端到端測試才能確認。
