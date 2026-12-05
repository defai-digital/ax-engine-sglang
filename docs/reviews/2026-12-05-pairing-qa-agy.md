以下為針對 GitHub issue #4（`tendem.json` pairing-record 支援）目前未提交變更（`git diff HEAD`）的唯讀審查結果。

> [!NOTE]
> 本機執行 `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests` 共 519 項測試：509 通過、8 略過、2 項失敗（皆為 [test_runtime_tools.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_runtime_tools.py) 在沙盒內因 `PermissionError: [Errno 1] Operation not permitted` 無法連線本機 socket）；[test_tendem.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_tendem.py) 10 項全數通過。

---

### A. 驗收條件與旗標優先權

整體符合 4 項驗收條件，但有以下 **2 項缺口** 與 **1 項健壯性問題**：

1. **旗標別名 `--speculative-dflash-block-size` 優先權不一致（缺口）**
   - 在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L843-L849)，宣告 `speculative_num_draft_tokens` 時有同時檢查 `speculative_num_draft_tokens is None` 與 `speculative_dflash_block_size is None`。
   - 但同一函式後段的樹狀區塊推導（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L983-L988)）只檢查 `speculative_num_draft_tokens`，未檢查 `speculative_dflash_block_size`。若使用者僅傳 `--speculative-dflash-block-size 8`，`result.args` 不會覆寫它（SGLang 原生 `DFLASH.handle_server_args` 會將 `speculative_num_draft_tokens` 解析為 `8`），但 `FC1_DRAFT_BLOCK` 仍會被 `pairing` 設為 `"16"`。
2. **Native `DFLASH` 路徑缺少 `result.notes` 提示**
   - `algorithm != TREE_ALGORITHM` 時會在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L958-L959) 提前返回，因此 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L997-L1004) 比較 `dflash_config.block_size` 與 pairing record 的 `note` 只會出現在 `FC1_DFLASH_TREE` 路徑；native `DFLASH` 僅在 `result.args` 的 reason 字串標明來自 `tendem.json`。
3. **非 JSON 物件輸入會導致 `AttributeError`**
   - [doctor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L275) 有檢查 `isinstance(pairing, dict)`，但 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L808) 直接呼叫 `pairing.get("schema")`（[tendem.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py#L14) 亦同）。若 `tendem.json` 為合法但非 dict 的 JSON（如 `[]` 或 `"..."`），啟動會直接拋出 `AttributeError`。
4. **其餘驗收項目皆已滿足**：`target.repo` / `target.revision` 不符僅產生 note（[tendem.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py#L27-L31)）；`requires` 會在 `resolve()` 的 resolution hooks 階段於權重載入前印至 `stderr`；無 record 時行為不變；未知 schema 會忽略並加 note。

---

### B. 一致性風險（`speculative_num_draft_tokens` 與 `FC1_DRAFT_BLOCK`）

在標準 `tree64`（`FC1_TREE64=1`）、`chain`（`FC1_TREE64=0`）、`replay`（`AX_GDN_CHAIN_REPLAY=1`）、native `DFLASH`、`verified` 與 `parity` 路徑下，`hook` 先執行 `resolve()`（宣告參數並寫入環境變數與清除 `get_config` 快取），再執行 [TreeSpec.handle_server_args](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/plugin.py#L17-L30) 與 [server_args_error](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py#L527-L552)，兩者數值一致，且 `verified` / `parity` 皆正確保留實測 block（`8`）。

但以下 **2 個路徑會造成兩者不一致**：

1. **`AX_AUTO_DEFAULTS=0` 搭配 `AX_GDN_CHAIN_REPLAY=1` 或 `AX_NVFP4_HUMMING=1`**
   - [resolve()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1128-L1132) 在這兩個旗標啟用時不會提前返回，仍會進入 `plan()`。
   - 在 `plan()` 中，[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L839-L849) 以 `AX_AUTO_DEFAULTS != "0"` 保護了 `result.args["speculative_num_draft_tokens"]`，但 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L985-L988) 的 `pairing_block_size(pairing)` **不在該條件內**。
   - 結果：`FC1_DRAFT_BLOCK` 會被 `pairing` 設為 `"16"`，而 `speculative_num_draft_tokens` 卻由 SGLang 從 `dflash_config.block_size` 解析為 `8`，兩者衝突。
2. **於 `FC1_DFLASH_TREE` 僅傳 `--speculative-dflash-block-size 8`**
   - 如 A 點所述，`speculative_num_draft_tokens` 會成為 `8`，但 `FC1_DRAFT_BLOCK` 會是 `"16"`（在 `tree64` 下會讓 `speculative_num_steps` 變成 `15`，在 `chain` 下會與 worker/allocator 預期不符）。

**Qwen4 路徑說明**：`is_qwen4` + `DFLASH`（非 parity/replay）會在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L815-L828) 提前返回，因此不會套用 `pairing` 的 `speculative_num_draft_tokens`（保留 Qwen4 SM120 實測的 4/8 寬度邏輯），但第 812–814 行的 `pairing_notes` 仍會先執行並輸出 target / requires notes。

---

### C. `read_json` 讀取 `tendem.json` 的行為與影響

- **本地目錄**（`Path(path).is_dir()`）：僅檢查 `local.is_file()`，無額外延遲。
- **HF repo 且無 `tendem.json`**（如公開 DFlash2 drafter）：[resolve()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1140-L1141) 與 [diagnose()](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py#L176) 每次都會對 drafter repo 呼叫 `hf_hub_download(path, "tendem.json", revision=revision)`。
  - **在線環境**：會多一次 Hub HTTP 查詢（404 `EntryNotFoundError` 不會被 `huggingface_hub` 快取，但會被 [read_json](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1076-L1077) 的 `except Exception: return None` 接住，與目前 target 讀取 `hf_quant_config.json` 相同）。
  - **離線環境**：若設有 `HF_HUB_OFFLINE=1` 會立即失敗並回傳 `None`；若無網路但未設 `HF_HUB_OFFLINE=1`，每次啟動與 `doctor` 可能會多等一次連線/DNS 逾時後才回傳 `None`。不會中斷啟動，但會增加延遲。

---

### D. 測試缺口與建議阻斷項（Blockers）

**建議在 commit 前修正的阻斷項：**
1. 在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L983-L988) 讓樹狀區塊推導同時尊重 `speculative_dflash_block_size`，並將 `pairing_block_size(pairing)` 納入 `environ.get("AX_AUTO_DEFAULTS", "1") != "0"` 條件，確保與第 839–849 行的宣告條件完全一致。
2. 在 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L808)（及 `tendem.py` 入口）補上 `isinstance(pairing, Mapping)` 檢查，避免非 dict JSON 造成未預期例外。

**建議補齊的測試缺口（[test_tendem.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_tendem.py)）：**
1. `--speculative-dflash-block-size` 旗標優先權測試（目前僅測 `--speculative-num-draft-tokens`）。
2. `AX_AUTO_DEFAULTS=0`（單獨使用，以及搭配 `AX_GDN_CHAIN_REPLAY=1`）不應由 `pairing` 改寫 `FC1_DRAFT_BLOCK` 或 `speculative_num_draft_tokens`。
3. Native `--speculative-algorithm DFLASH` 路徑下 `pairing` 設定 `speculative_num_draft_tokens` 的測試。
4. `resolve()` 端到端整合測試（驗證 `load(..., "tendem.json", ...)`、`declare` 與 `environ` 更新），以及非 dict JSON（如 `[]`）的容錯測試。
