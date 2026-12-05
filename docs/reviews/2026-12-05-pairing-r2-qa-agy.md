以下為針對 `git diff HEAD` 的第二輪（read-only）覆核結果。

### A. 確認先前阻塞項目是否已在程式碼中修正

1. **Alias 優先序**：已修正。[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L847) 與 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L997) 皆改用 `dflash_block_size(args, None)`，同時涵蓋 `--speculative-num-draft-tokens` 與 `--speculative-dflash-block-size`。alias 為 `0` 時會傳回 `0` 並交由環境驗證拒絕（`FC1_DRAFT_BLOCK must be at least 2`）。
2. **Record 與 Flag 完全等價**：已修正。[plan()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L845-L854) 在採用 pairing record 時會寫入 `result.args["speculative_num_draft_tokens"]` 並 shallow-copy `args` 設上該值，使後續的 `_plan_tree_replay()`、`FC1_DRAFT_BLOCK` 與 `tree_attention_sm110()` 看到與 CLI flag 一致的設定；[resolve_attention()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1202-L1205) 亦已讀取 `tendem.json` 並傳入 `plan(..., pairing=pairing)`。
3. **`AX_AUTO_DEFAULTS=0`**：已修正。pairing block 套用邏輯位於 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L841-L863) 的 `if environ.get("AX_AUTO_DEFAULTS", "1") != "0":` 區塊內，因此不會複製 `args` 或寫入 `result.args`。
4. **Malformed records 防護**：已修正。
   - 非 `Mapping` 或未知 `schema` 會在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L808-L812) 記下 note 後忽略。
   - [pairing_block_size()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py#L12-L23) 檢查 `Mapping`、排除 `bool` 與非整數 `float`，並捕捉欄位型別／轉換例外。
   - [pairing_notes()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py#L26-L49) 檢查 `Mapping`，且 `requires` 僅接受 `(list, tuple)`，不會對字串逐字元輸出 note。
   - [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L275-L277) 僅在 `schema == PAIRING_SCHEMA` 時回報 `drafter.pairing`。
5. **未指定 `--revision`**：已修正。[pairing_notes()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py#L40-L45) 在 `model_path == repo` 且無 `revision` 時會產生 `"names no revision (not checked)"` note。
6. **Config 不一致提示位置**：已修正。[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L855-L863) 將 `dflash_config.block_size` 與 record 的差異提示移至宣告點，使原生 `DFLASH` 路徑也能收到，且樹狀路徑（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1003)）因 `block_reason` 為 `PAIRING_REASON`（不以 `"--"` 開頭）不會重複輸出。
7. **README**：[README.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md#L302) 與 [README.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md#L461-L472) 已補充 alias、flag 等價性、讀取失敗靜默 fallback、`AX_AUTO_DEFAULTS=0` 與 `doctor` 的說明。

---

### B. Shallow Copy 是否引入新的不一致

- **`resolve()` 的 `launched.attention_backend`**：無問題。[plan()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L853) 內的 `args = copy.copy(args)` 僅綁定區域變數，不會回寫 `launched` 或 `server_args`。
- **Qwen4 early return**：無問題。[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L817-L830) 在 copy 之前即返回。
- **Verified / Parity 路徑**：無問題。[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L846) 明確排除 `verified` 與 `parity_requested(environ)`，保留實測 block。
- **`doctor.py` 的 `resolved_args` 與 replay 檢查（發現一處不一致）**：
  - [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L224-L230) 在 `algorithm == "FC1_DFLASH_TREE"` 時有合併 `settings.args` 建立 `resolved_args` 來做 `server_args_error`。
  - **但是**緊接在後的 [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L232-L236) 仍以未合併的原始 `args` 呼叫 `_plan_gdn_chain_replay(Plan(), args, environ, target, drafter, capability)`。
  - 實測以 `DFLASH` + `AX_GDN_CHAIN_REPLAY=1` + `tendem.json`（`speculative_num_draft_tokens: 16`、無 CLI flag）呼叫 `doctor.diagnose()` 時，`plan()` 成功套用 `speculative_num_draft_tokens: 16` 並啟用 replay（`status: "experimental"`, `errors: []`），但 `report["gdn_chain_replay"]` 卻自相矛盾地回報 `{'requested': True, 'eligible': False, 'reason': 'AX_GDN_CHAIN_REPLAY=1 requires a DFlash2 drafter with --speculative-num-draft-tokens 8 (or 16, experimental)'}`。

---

### C. 是否仍有應阻塞 Commit 的問題

**有一處建議在 commit 前修正的小缺陷**：
- [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L234) 的 `_plan_gdn_chain_replay` 檢查應改用合併 `settings.args` 後的 `args`（例如將 `resolved_args` 的建立移到 `if config and algorithm == "FC1_DFLASH_TREE"` 之外，或在該處合併 `settings.args`），避免 `doctor` 在 `tendem.json` 提供 `speculative_num_draft_tokens` 時同時回報 `derived.args` 啟用 replay 與 `gdn_chain_replay.eligible == False`。

---

### 測試驗證紀錄（本輪實際執行）

- `python3 -m unittest ax-engine-sglang/tests/test_tendem.py ax-engine-sglang/tests/test_quality_profile.py`：**67 tests 全部通過**（0.040s）。
- `python3 -m unittest discover -s ax-engine-sglang/tests`：共執行 526 tests（65 skipped；另有 3 failures + 1 error 皆因當前 sandbox 禁止 localhost socket 連線導致 `PermissionError: [Errno 1] Operation not permitted`）。
