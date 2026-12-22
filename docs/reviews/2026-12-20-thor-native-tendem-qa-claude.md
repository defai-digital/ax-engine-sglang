我已讀完程式碼，以下是結論。本機沒有 SGLang 1.0.0 原始碼可查，也沒有執行測試。

## 1. 載入器
變更正確：只認 Tendem producer、逐實例啟用、可重複安裝，且失敗可回復。啟動問題如下：

- **寬度：**未給旗標時，pairing record 會選 16，而非 8。命令須明寫 `--speculative-num-draft-tokens 8`。
- **後端：**`plan()` 在 replay DFLASH 提早返回，不會設定 Thor 的 Triton matmul；attention 預設也只涵蓋 tree。須明設 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0` 與 `--attention-backend triton`。
- **範圍：**未開 replay 的原生 DFLASH 仍無法載入此 drafter。

## 2. 旗標
**建議沿用 `AX_DFLASH_MIXED_GREEDY`，依 replay 分支。**新旗標只會重複同一 wrapper。最簡做法是由 launcher 的 `mixed` profile 設定它。

- **`config.py`：**允許 replay，保留其他現有拒絕項；replay 分支另拒 KV graph/direct、plan reuse、`AX_DRAFT_MODEL`。
- **`compat.py`、`doctor.py`：**replay 僅限 `1.0.0`，否則維持 day-0 版本；不受 `AX_ALLOW_UNTESTED_SGLANG` 影響。
- **`defaults.py` replay 分支：**
  - 啟用 launch defaults、單張 SM110、`DFLASH`
  - `_thor_tree_pair` 與 `is_tendem_nvfp4` 皆成立
  - deterministic 開啟，無 RL target，無 block verification
  - target 與 draft 均解析為 Triton，matmul 變數為 `0`
  - `dflash_block_size(args, None) == 8`；現有檢查早於 pairing，會把 16 誤認為 8

Qwen4 分支原封不動。

## 3. Go/no-go
**Go 須全部通過：**
- **GPU selector：**移植到 1.0.0，現有測試綁定 day-0 且只測 block verification。關閉它後，sampled 列的 length、bonus、trim 與 Philox 狀態須逐位元不變，proposal buffer 須清零。涵蓋 seeded/unseeded，以及 filter、merge、slot 重用後的 greedy 旗標。
- **負對照：**未包裝的 selector 須重現平手差異。
- **服務：**4/8 slots 各兩次全新啟動；五種同伴、正反順序皆 24/24 符合自身 C1。
- **輪替：**`check_stream_reuse.py --sampled-peers --require-exact` 全過，KV 歸零，事後 C1 不變。
- **其他：**grammar/logprob 同伴、跨 chunk prompt、Qwen4 回歸。

**客戶端：**`check_qwen4_mixed.py` 目前要求 block verification、FlashInfer 和 Qwen4 prompt 雜湊。請新增 Tendem 模式，驗證版本、寬度、replay、後端，並固定 prompt 雜湊。wrapper 須留下啟用紀錄，否則無法證明已生效。

**No-go：**任一 greedy 差異、sampled 列改變，或需放寬比對。

**取捨：**greedy 失去 tree，輸出也會不同於 tree profile。各類 prompt 的 C1/C4/C8、全 greedy 與混合流量須分開量測。純 greedy 仍用現有 `deterministic`。只能宣稱「符合自身 C1」，不能宣稱等同 target-only：強制 chain 的序列測試僅 2/24 相符。
