**建議先不要提交。** #4 的主路徑在 CPU 上有正確規劃出 16-token draft block，但我重現了兩個應先修的問題：顯式寬度別名可以和 `FC1_DRAFT_BLOCK` 分歧，選用的 `tendem.json` 也可能讓原本有效的啟動直接崩潰。這次重跑的 103 個 CPU 測試全過，未重跑完整 519 個測試，也未實際啟動 GPU 服務。[GitHub issue #4](https://github.com/defai-digital/ax-engine-sglang/issues/4)

### 阻擋提交

1. **寬度優先序有兩套。** 只傳 `--speculative-dflash-block-size 8` 時，`plan()` 不宣告 `speculative_num_draft_tokens`，但 tree 分支仍從 pairing 選出 `FC1_DRAFT_BLOCK=16`。若使用者也設了 `FC1_DRAFT_BLOCK=8`，原本有效的啟動會被拒絕。沒設時，tree64 worker 會依環境值 draft 16，`FC1_TREE64=0` 則依 SGLang 解析出的別名 draft 8，儘管啟動訊息說是 16。`doctor` 在這個案例不報錯。應先用同一套優先序選出有效區塊，再讓參數、環境值和訊息都引用同一結果。SGLang 本身只在兩個寬度旗標互相矛盾時拒絕。[defaults.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py) · [SGLang 的寬度別名解析](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/speculative_hook.py#L337-L391)
2. **格式可讀不代表內容有效。** 我重現了頂層為陣列、`target` 為字串，以及 `requires` 為整數時，`serve`／`doctor` 會拋出 `AttributeError` 或 `TypeError`。這甚至會影響已傳顯式寬度的啟動。應驗證頂層和用到的欄位型別，讓無效的選用資料回退，而不是讓啟動崩潰。寬度也不宜用 `int()` 默默接受 `true` 或截斷小數。[tendem.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/tendem.py)

### 驗收與路徑一致性

- **區塊與優先序。** 標準 tree 路徑會宣告 16、設定 `FC1_DRAFT_BLOCK=16`，並說明為何不用 config 的 8。主旗標 `--speculative-num-draft-tokens` 確實優先。tree64 最後把同名 SGLang 欄位改成 `FC1_TREE_N` 是刻意分工，該欄位此時代表驗證節點數，worker 的 draft block 仍由環境值決定。非 tree64 及一般原生 DFLASH 則用解析出的參數。parity 和 verified 不採用 pairing 寬度，Qwen4 的提早返回也保留既有寬度策略。[plugin.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/plugin.py) · [config.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/config.py)
- **目標與前置需求只部分達標。** 一般成功路徑會在讀權重前印出每個 `requires`，repo 或顯式 revision 不同也只出 note。但同名 repo 若未傳 `--revision`，即使用的是未驗證的預設版本，也完全沒有提示。應比對能取得的實際 revision，無法判定時就說未核對，別把它報成不符。另確認 `AX_AUTO_DEFAULTS=0` 時兩邊都不套用寬度，但一般 `serve` 完全跳過 pairing，`doctor` 仍印 advisories。0.5.22 的 `doctor` 則只回報 schema，不印 advisories。診斷不必跟著自動預設一起關閉。[doctor.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/doctor.py) · [SGLang 的 target revision 預設](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/arg_groups/fields/model.py#L118-L121)
- **Replay 和 SM110 有兩個不同的落差。** Replay 檢查看的是原始參數，沒看到 pairing 宣告的 16，所以顯式開 replay 仍要求傳寬度，自動 replay 也不會因 pairing 變得合格。若這是為了保留實驗路徑的顯式選擇，應寫清楚並測住。另一個是已重現的 `doctor`／`serve` 分歧：SM110 單 slot 加 `FC1_DRAFT_BLOCK=16`，早期 attention hook 沒讀 pairing，把 16 與 config 的 8 判成衝突，於是 `serve` 不宣告 Triton。`doctor` 和顯式傳寬度 16 的 `serve` 都會選 Triton。[defaults.py](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py)

### 無紀錄與提交前驗證

本機目錄少檔只多一次檔案檢查。我也用 `HF_HUB_OFFLINE=1` 驗證了未快取的 HF 紀錄會回退到 `None`。未知 schema 的 JSON 物件在正常解析路徑會被忽略並出 note。線上 HF repo 即使沒有紀錄，每次解析仍多一次同步的 `hf_hub_download` 呼叫，通常會有一次 metadata 請求，網路不通但未開離線模式時可能等到逾時。這是啟動延遲的差異，不是無紀錄時的寬度回歸。[Hugging Face 離線模式與 metadata 逾時](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)

提交前最值得補的是一個經過 **SGLang 0.5.23 實際解析 hook** 的回歸測試，而不只檢查 `Plan`。至少覆蓋 pairing-only 與別名 8，分別驗證 tree64 最終的驗證節點數與實際 draft block、非 tree64 的實際寬度，以及 `doctor` 是否同意。再補畸形紀錄、同 repo 未指定 revision，以及 SM110 早晚 hook 一致性的測試。文件也應同步更新仍寫著「旗標後直接回退 config」的預設值表格。[README.md](sandbox:/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md)
