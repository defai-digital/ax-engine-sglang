**結論：serve 路徑上的前一輪阻擋項都已在程式碼裡修好，shallow copy 沒有外洩；提交前建議再補兩個小修（doctor 一處、測試一處）。**

本次只做了程式碼閱讀：這個 session 不允許執行 Python，所以「529 pass」我沒有重跑；`.venv` 裡也沒有 SGLang，`ServerArgs` 的 copy 行為與 pipeline 步驟順序無法對照上游。

## A. 前一輪阻擋項

| 項目 | 狀態 | 依據 |
|---|---|---|
| 1. 別名優先序 | 已修 | 宣告條件（`defaults.py:847`）與 tree block 推導（`defaults.py:997`）都用 `dflash_block_size(args, None)`。別名 8 + record 16 得 `FC1_DRAFT_BLOCK=8`；別名 0 得 `FC1_DRAFT_BLOCK=0`，由 env 驗證拒絕。 |
| 2. record == flag | serve 已修，doctor 未完全 | `defaults.py:853-854` 的 copy 發生在 `_plan_tree_replay`、verify、replay 檢查、tree block、btree、SM110 attention 之前。copy 之前的四個步驟（humming、admission、兩個 GDN prefill）都不讀 block。`resolve_attention()` 已讀 `tendem.json`（`defaults.py:1202-1205`）。doctor 的缺口見 C1。 |
| 3. `AX_AUTO_DEFAULTS=0` | 已修 | 宣告與 copy 都在 `!= "0"` 區塊內。加 `AX_GDN_CHAIN_REPLAY=1` 時 replay 檢查看到原始 `None` 而拒絕，tree 路徑在 `defaults.py:874` 返回，不設 `FC1_DRAFT_BLOCK`。 |
| 4. 畸形紀錄 | 已修 | 非 Mapping 的紀錄在 `defaults.py:808` 被忽略並出 note。`target` 非 Mapping、`requires` 非 list、bool、非整數 float、inf/nan 都不會拋例外。 |
| 5. 未指定 revision | 已修 | `tendem.py` 的 `elif not revision` 分支。 |
| 6. config 不符的 note | 已修 | note 移到宣告處；tree 路徑因 `block_reason` 不以 `--` 開頭，不會重複出 note。 |
| 7. README | 與實作一致 | 表格與 pairing 段落都對得上。 |

## B. shallow copy 的新不一致

沒有發現外洩：

- **`resolve()`**：`plan()` 只重綁區域變數 `args`，`launched` 與 `server_args` 都不被改動。`attention_backend=None` 在第二層 copy 保留，`declare()` 仍寫原物件。
- **Qwen4**：提早返回在 copy 之前，record 不影響寬度。
- **verified / parity**：不進入 copy，`defaults.py:937` 仍讀原始旗標。
- **doctor 的 `resolved_args`**：合併 `settings.args` 後得到 16，`FC1_TREE64=0` 時 `server_args_error` 看到的與 SGLang 宣告後一致。

唯一的新不一致在 doctor 的 replay 資格，見 C1。

## C. 提交前建議修

1. **doctor 的 replay 資格仍讀原始 args（`doctor.py:234`）。**
   - 情境：SM100/110/120、8 slots、只有 record、沒帶旗標。
   - 結果：`derived.env` 有 `AX_GDN_CHAIN_REPLAY=1`，但 `gdn_chain_replay` 回報 `eligible: False`，理由是「requires --speculative-num-draft-tokens 8」。帶旗標 16 的同一啟動回報 `True`。
   - 這是第一輪 claude 點名的 `doctor.py:233`，這輪沒修。它只影響診斷輸出，但直接違反 README 的「exactly as if the flag had been given」。
   - 修法：把 `settings.args` 合併進 args 再做這個檢查，並在 `test_doctor_reads_the_record` 加一個多 slot 的 `eligible` 斷言。

2. **SM110 早晚 hook 測試沒有鎖住修正。**
   - `test_sm110_early_and_late_hooks_agree_on_the_record_launch` 用單 slot、空環境。
   - 這個情境下，即使 `resolve_attention()` 不讀 `tendem.json`，也會走 config 的 8 並選 Triton，所以修正前的程式碼同樣通過。
   - 修法：在環境加 `FC1_DRAFT_BLOCK=16`（第一輪 codex 的重現），或改成 8 slots 加 `AX_SSM_POSITIONS`、`AX_CHAIN_WIDTH=8`。

不阻擋：

- 別名提供 block 時，`block_reason` 與錯誤訊息仍寫 `--speculative-num-draft-tokens`。
- replay 資格檢查（`defaults.py:294`）仍不認別名；這是既有行為，不是本次回歸。
- 路徑一致性測試只比較兩邊相等，沒有斷言 `AX_GDN_CHAIN_REPLAY` 確實出現。
- `AX_AUTO_DEFAULTS=0` 時 doctor 仍印 pairing notes 並回報 `drafter.pairing`，serve 則完全不讀。
- `docs/reviews/` 下未追蹤的 `.err` 與 `.tmp.*` 不要一起 `git add`；先前的 commit 只收 `.md`。
- 提交後建議在 GPU 上跑一次只靠 record 的啟動。record 的 16 在 MoE 步驟才宣告，旗標則從一開始就在；我無法在本機確認更早的 SGLang 步驟是否讀這個欄位。
