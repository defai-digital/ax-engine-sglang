我先對照上一輪 pairing QA 的 blocker，再只讀 `git diff HEAD` 與相關程式，核對修正是否真的落在程式裡。

Diff 的縮排還看不出 pairing 宣告落在哪個分支。我接著讀 `plan()`、`resolve()` 與 block 解析的實際程式。

可以提交。上一輪的啟動 blocker 都已落在程式裡，淺拷貝沒有把 `attention_backend`、Qwen4、verified/parity 或 doctor 的 `resolved_args` 帶偏。Doctor 的 replay 資格探針仍讀原始參數，只影響那一行診斷，不會改啟動。

## A. 上一輪 blocker

都在啟動路徑上對過，不是只存在測試裡。

- **Alias。** 宣告條件與樹狀區塊都走 `dflash_block_size(args, None)`，會先看 `--speculative-num-draft-tokens`，再看 `--speculative-dflash-block-size`。Alias 8、record 16 時不宣告、不拷貝，`FC1_DRAFT_BLOCK` 是 8。Alias 0 被當成明示寬度，寫入 `FC1_DRAFT_BLOCK=0`，接著由既有的 `PluginConfig` 檢查拒絕（「must be at least 2」）。
- **Record 與主旗標同一條路。** 有 record、沒有任一寬度旗標、又不是 verified/parity 時，`plan()` 宣告 `speculative_num_draft_tokens`，再 `copy.copy` 後寫進這份複本。Replay 資格、`FC1_DRAFT_BLOCK`、SM110 attention 都讀這份複本。`resolve_attention()` 也會載入 `tendem.json`，所以早期 hook 不會再把 record 16 對 config 8 判成衝突而拿掉 Triton。
- **`AX_AUTO_DEFAULTS=0`。** 拷貝放在自動預設區塊內。Replay 仍開時，`_plan_gdn_chain_replay` 看到的是原始寬度，沒有旗標就維持「requires --speculative-num-draft-tokens」。
- **畸形 record。** 非 `Mapping` 只留 unknown-schema note。`pairing_block_size` / `pairing_notes` 都先檢查型別；bool 與非整數 float 捨棄；`requires` 不是 list/tuple 就略過。Doctor 的 `drafter.pairing` 只在 schema 正好是 `tendem-pairing-v1` 時才有值。
- **未指名 revision。** 同一 repo 且 record 有 pin、啟動沒有 `--revision` 時，note 是「names no revision (not checked)」。
- **Config 不一致的 note** 移到宣告處，native `DFLASH` 也會看到；樹路徑的 reason 不再以 `--` 開頭，不會印第二次。
- **README** 的 launch-defaults 表已寫入 alias 與 record；pairing 段寫了旗標等價、讀不到就安靜退回、以及 `AX_AUTO_DEFAULTS=0`。

## B. 淺拷貝

拷貝只重新綁定 `plan()` 的參數，接著只寫 `speculative_num_draft_tokens`。`resolve()` 裡把 `attention_backend` 清成 `None` 的是另一份複本，這次寫入碰不到它；原物件要等 `declare_resolution` 才收到宣告值。

- **Qwen4** 在拷貝之前就 return，寬度仍走原來的 4/8。Replay 讓它跌出 early return 時，record 16 只會把錯誤從「缺寬度旗標」改成「不是 Qwen3.8-27B」；這條啟動本來就不成立。
- **Verified / parity** 被 `not verified` 與 `not parity_requested` 排除。Verified 仍用原始 `speculative_num_draft_tokens`，沒有旗標就是 `got None`。
- **Doctor 的 `resolved_args`** 是 `vars(args)` 再疊上 `settings.args`。Record 的 16 來自宣告，不是那份被丟掉的複本；`speculative_num_draft_tokens is None` 時才用 `dflash_block_size` 補 alias。

## C. 還剩什麼

沒有會改啟動結果的項目。唯一殘差在 `doctor.diagnose`：`plan()` 之後另呼叫的 `_plan_gdn_chain_replay(Plan(), args, …)` 仍用原始 args。Record-only 的 16 在 serve 裡已能過 replay（也會自動打開），doctor 的 `gdn_chain_replay.eligible` 仍是 false，文字報告就不會印「GDN chain replay: eligible」。它不進 `errors`，也不會把狀態打成 unsupported；derived args/env 與旗標啟動一致。

另外兩處不影響數值：寬度若只來自 alias，`FC1_DRAFT_BLOCK` 的 reason 仍寫 `--speculative-num-draft-tokens`；預設值表下面那段舊說明仍寫「請自行帶 16」。表和 pairing 段本身是對的。
