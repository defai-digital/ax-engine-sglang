這是唯讀架構複核：我會先讀技能說明與既有 QA 材料，再對照目前工作樹差異核對 Grok 指出的崩潰是否已完全修補。

先前 Grok 判定非法架構成員仍會讓報告組裝崩潰。接下來我會對照工作樹差異與呼叫點，並實際跑目標／drafter 的非法成員與合法設定。

差異已對上。接下來會讀 doctor 組報告路徑、其餘 `architectures` 呼叫點，以及回歸測試與其他修正的接受／拒絕行為。

程式路徑已對上。接著會直接重現目標／drafter 的非法架構成員與合法設定，並重跑先前的驗證指令。

PASS

Grok 先前指出的崩潰已排除：目標或 drafter 的 `architectures` 含非字串成員時，doctor 會回傳 `unsupported` 報告，錯誤含 `invalid architectures`，行程不再例外，也不會誤給 qualification。合法字串 list 維持原本的 supported / qualified 行為。同一份 diff 裡其餘修正的接受與拒絕路徑也核對通過，沒有新的具體正確性回歸。

## 架構 follow-up

`architecture_names()` 只在成員全是字串時回傳原 list/tuple，否則回傳 `()`。`is_qwen4_exp`、`is_qwen4`、`drafter_kind`、Qwen 規劃、`auto.py`、`qualification.py` 都改走這條路徑。doctor 在規劃前同時檢查目標與 drafter 欄位。

實測 Grok 的重現與擴充案例：

| 輸入 | 結果 |
|---|---|
| 目標 `"Qwen3_5ForConditionalGeneration"`、`[1]`、`[None]`、`["Qwen3_5ForConditionalGeneration", 1]` | `status=unsupported`，`qualified_as=None`，錯誤為 `invalid architectures: expected a list of strings`，無例外 |
| 目標 `[1]` 的 tree / DFLASH 啟動 | 同樣拒絕，報告可組成 |
| drafter `[1]`、`[None]`、字串、`["DFlash2DraftModel", 1]` | `status=unsupported`，`drafter.kind=None`，錯誤含 `invalid architectures` |
| 合法目標 list + 合法 `DFlash2DraftModel` | AR / tree / DFLASH 在 SGLang 1.0.1 為 `supported`，`qualified_as=qwen3.8-27b-nvfp4`，drafter kind 為 `dflash2` |
| 合法 Qwen4-Exp / Qwen4 MoE list | AR 仍 `supported`；`[1]` 則拒絕且不崩潰 |

`plan()` 與 `--ax-auto` 對非法成員也不再因 `in` / `startswith` 崩潰；`--ax-auto` 會拒絕非 27B 架構。

## 其餘修正

- `paired_speed.py`：部分重疊、空選取、過濾後單邊缺鍵會拒絕；相同覆蓋，以及 `--sets code`、`--conc 1`、兩者同時指定，仍可比較。
- `branch_pages`：`size=1,width=8` 得到 `indptr=[0,0,0,0,0,0,0,0,1]`、`pages=[10]`。`size` 0..11、`width` 1..9 共 108 組長度等於可見 page 數；等寬、長前綴與 live mask 輸出不變。
- 明確 `AX_NVFP4_HUMMING=1` 且套件不可匯入時，doctor 回報與安裝端相同的 `humming-kernels==0.1.20` 錯誤；套件可找到時為 experimental、無此錯誤。
- `AX_ALLOW_UNTESTED_SGLANG=1` 且版本不是 1.0.1 時，四個 release-pinned 功能都會被拒絕；同一功能在 1.0.1 仍可接受。未開這些功能的未測試版本，允許後只警告。
- `read_json` 與 doctor 的 load 邊界只接受 JSON object。目標的 `[]`、`"nope"`、`["Qwen"]`、`3` 走無法讀取路徑；合法 object config 仍可讀。

## 本次驗證

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`：961 tests，OK，16 skips
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_auto.py`：73 tests，OK
- `test_verify_attention.py` 與 `test_benchmark_tools.py`：45 tests，OK
- `benchmarks/sglang/test_paired_ci.py`、engine contract schema、`compileall`、`git diff --check`：通過

此環境沒有 NVIDIA runtime；上述檢查都在 CPU 與既有 mock 邊界上完成。
