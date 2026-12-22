我建議**保留現行的四個必要變數**，另外加一個 opt-in 的 Thor Tendem 啟動腳本，不要讓 `AX_QUALITY_PROFILE=fast` 去改啟動設定。以下只根據閱讀程式碼，沒有執行任何測試。

## 為什麼不用 `fast`

- `fast` 目前只是「不保證輸出完全一致」的品質標籤（`defaults.py:843`、`config.py:252-262`）。如果讓它同時設定 SSM 位置數和 chain 寬度，SM110 上既有的 `fast` 啟動語意會改變。
- 正確結果取決於 GPU、配對紀錄和 slot 數，但外掛載入時還不知道這些資訊。

啟動腳本在 import 前就明確設好四個變數，跟現在量測的啟動完全相同。另外，在 SM110 + 配對紀錄 + 2 個以上 slot、但四個變數都沒設時，`plan()` 或 doctor 可以印一行提示。

## 兩個最嚴重的失效模式

1. **早期與晚期解析結果不一致。** `_plan_tree_replay`（`defaults.py:524-537`）直接讀原始 `environ`，不經過 `_resolved()`。如果 `fast` 只把四個變數寫成 `default_env` 而不是 environ overlay：
   - replay 會是 False，所以不會有 `AX_BTREE`；
   - `tree_rounds_as_measured` 因此不成立，也就不會用 Triton；
   - 結果變成 snapshot chain rounds 加 FlashInfer，卻不會報錯。

   如果 overlay 只放在 `resolve()`，`resolve_attention()` 會先決定 None，`resolve()` 第 1214 行就會刪掉 Triton 和節點表。另外 `resolve()` 第 1185 行遇到 `AX_AUTO_DEFAULTS=0` 會直接返回，`fast` 等於被靜默忽略。

2. **SSM 狀態配置在 import 時就固定了。** `ax_state_cap.POS`（`ax_state_cap.py:25`）在 import 時讀取 `AX_SSM_POSITIONS`，值為 0 時 `install()`（第 89-90 行）會直接跳過且不留標記。`plugin.register()`（`plugin.py:64-78`）在 config 不是 provisional 時會先安裝 tree，而 `_install_tree` 每個 process 只跑一次。如果這個值很晚才解析出來，正確性就要靠每個 scheduler 用 spawn 重新 import。此外，`PluginConfig.validate`（`config.py:427-437`）要求 draft 寬度 8 小於 `FC1_DRAFT_BLOCK`；沒有配對紀錄的 16 時，drafter 的 block 是 8，要到晚期才會失敗。

## 會被靜默放寬的限制

- `AX_SSM_POSITIONS` 原本代表使用者明確同意縮小 SSM 快取，會變成隱含行為。
- 量測時用了 `--disable-radix-cache`，但 `server_args_error` 允許 fused TP1 開著 radix cache，`fast` 會接受這個沒量測過的組合。
- 使用者明確設 `AX_GDN_CHAIN_REPLAY=0`、`AX_BTREE=0`、`AX_TREE=0`、`--attention-backend`，或只設其中一個寬度時，`fast` 補上其餘變數會組出沒量測過或會報錯的設定。所以必須是全有或全無。
- 會套用到沒有配對紀錄、只有 1 個 slot，或 SM120/SM100 的啟動。

## 最少 CPU 檢查

- SM110 + 27B NVFP4 + DFlash2 + 配對紀錄，4 和 8 slot：`fast` 和明確設定四個變數得到的 `plan()` env/args 完全相同。
- 反例下 `fast` 都不做任何事或拒絕啟動，明確設定不變：1 slot、沒有配對紀錄、其他 SM、開 radix cache、只設了部分變數、`AX_AUTO_DEFAULTS=0`、parity 或 verified。
- 仿照 `test_sm110_early_and_late_hooks_agree_on_the_record_launch`：只設 `fast` 時，第一個和最後一個事件都是 Triton，8 slot 有節點表。
- `doctor.diagnose` 的結果和明確設定相同。
- 在子 process 用解析後的 env import，確認 `POS == 8`。

## 最少裝置檢查（Thor-02）

- 4 和 8 slot 各啟動一次，比較 `fast` 和明確設定：stderr 的啟動設定區塊、ReplaySSM 和 SSM 上限紀錄、Triton、B2–4/B2–8 fused、記憶體用量。
- C1/C4/C8 各跑 24 個 prompt，回覆應完全一致，吞吐量差距應在約 1% 的伺服器間差異內。
