先確認目前 HEAD、讀取除錯技能與指派範圍，並對齊上一輪已修過的項目，避免重複報告。

範圍已對上 HEAD `3e5cbaf`。接著盤點指派模組、對應測試與上一輪審查結論，避免重複舊發現。

繼續對指派模組做 CPU 可重現的正確性檢查。先把尚未驗證的邊界與測試對上。

我會從指派模組與剩餘邊界案例接著核對，並用 CPU 重現確認是否真的有正確性問題。

我先把先前未跑完的安裝拒絕路徑與 doctor 對照補完，再決定哪些觀察能成立。

## 1. 中：doctor 在缺少 humming 套件時仍接受明確的 `AX_NVFP4_HUMMING=1`

`doctor` 把這次啟動標成 experimental 並以 0 結束，但 plugin 載入時 `ax_nvfp4_humming.install` 會因無法 import `humming` 而拒絕。

- `ax-engine-sglang/ax_engine_sglang/defaults.py:415-422`、`459-470`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:308-315`、`380`、`398-403`、`483`
- `ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py:136-139`
- `ax-engine-sglang/ax_engine_sglang/plugin.py:142-144`

輸入與狀態：本機 `humming_available()` 為 False，`find_spec("humming")` 為 None。對 dense NVFP4 目標、DFlash、`--speculative-num-draft-tokens 8`、capability `(9, 0)`、SGLang `1.0.1`、環境 `AX_NVFP4_HUMMING=1` 與 `AX_AUTO_DEFAULTS=0` 呼叫 `diagnose`。觀察結果是 `status=experimental`、`errors=[]`，並列出 `AX_NVFP4_HUMMING=1`，因此 `main` 會回傳 0。同一條件下，把 SGLang 版本與 SM90 做成可通過前置檢查後呼叫 `install()`，得到 `RuntimeError: AX_NVFP4_HUMMING requires humming-kernels`。必要行為是 doctor 把這次啟動標成 unsupported 並以 1 結束。自動 H200 預設有檢查 `humming_available()`，明確設成 `1` 時沒有做同等檢查。安裝端只要求能 import `humming`，沒有要求套件版本必須是 `0.1.20`。

最小回歸測試：沿用 `DoctorTests.report`，在 `humming` 無法 import 時對上述 SM90 DFlash 啟動斷言 `status == "unsupported"` 且錯誤含 `humming-kernels`。

最小修正方向：明確啟用 Humming 且目前環境找不到可 import 的 `humming` 時，doctor 記入與安裝端相同的錯誤。

## 2. 中：允許未測試 SGLang 時，doctor 仍接受安裝端固定要求 1.0.1 的功能

`AX_ALLOW_UNTESTED_SGLANG=1` 只讓 plugin 通過通用版本檢查；Humming、b12x、MiniMax W8A16 與 GDN chain replay 的安裝函式仍要求 SGLang `1.0.1`。doctor 對 Thor、mixed selector、draft vocab、MTP3 會在同一情況下直接拒絕，對這四項則沒有。

- `ax-engine-sglang/ax_engine_sglang/doctor.py:276-299`、`372`、`379-382`
- `ax-engine-sglang/ax_engine_sglang/compat.py:116-120`
- `ax-engine-sglang/ax_engine_sglang/ax_nvfp4_humming.py:130-131`
- `ax-engine-sglang/ax_engine_sglang/ax_nvfp4_b12x.py:33-34`
- `ax-engine-sglang/ax_engine_sglang/ax_minimax_attention_w8a16.py:93-94`
- `ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py:130-131`
- `ax-engine-sglang/ax_engine_sglang/plugin.py:76-77`、`112-114`、`139-150`

輸入與狀態：SGLang 版本 `0.5.23`，環境含 `AX_ALLOW_UNTESTED_SGLANG=1`。分別診斷 `AX_NVFP4_HUMMING=1`（SM90、dense NVFP4 DFlash）、`AX_NVFP4_B12X_DOWN128=1` 加上 `AX_GDN_CHAIN_REPLAY=1`（SM120）、單獨的 `AX_GDN_CHAIN_REPLAY=1`，以及 `AX_MINIMAX_ATTN_W8A16=1`。四次觀察結果都是 `status=experimental`、`errors=[]`，只有未測試警告。對照組 `AX_THOR_BF16_TILES=1` 在同樣版本下是 unsupported。把 `sglang.__version__` 設成 `0.5.23` 並允許未測試後呼叫這四個 `install()`，分別得到 `requires SGLang 1.0.1`。必要行為是 doctor 同樣拒絕這些啟動。

最小回歸測試：在 production 的 `TESTED_SGLANG == ("1.0.1",)` 下，對 `sglang="0.5.23"` 與 `AX_ALLOW_UNTESTED_SGLANG=1` 分別打開上述四個旗標，斷言 doctor 報告 unsupported，錯誤含 `requires SGLang 1.0.1`。

最小修正方向：在 doctor 既有的版本專用拒絕旁邊，對這四個旗標要求 `sglang` 的發行版本等於 `1.0.1`，即使已設定 `AX_ALLOW_UNTESTED_SGLANG=1`。

## 3. 中：doctor 把非物件的 `config.json` 當成可讀設定

`read_json` 回傳任意 JSON 值。doctor 後續對目標、drafter 與量化設定呼叫 `.get`，或把空 list 當成空設定，因此會崩潰，或把無法啟動的設定報成 supported。

- `ax-engine-sglang/ax_engine_sglang/defaults.py:1300-1311`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:245-248`、`264-265`、`273`、`414-416`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:119-120`、`325-331`
- `ax-engine-sglang/tests/test_quality_profile.py:845-848`

輸入與狀態：AR 啟動 `doctor` 目標 `target`，SGLang `1.0.1`，capability `(12, 0)`。`config.json` 讀不到時，報告是 experimental，並警告 `could not read config.json`。同一啟動若讀到 `[]`，觀察結果是 `status=supported`、`readable=True`、沒有警告。若讀到 `"nope"`、`["Qwen"]` 或 `3`，`diagnose` 以 `AttributeError: ... has no attribute 'get'` 結束。DFlash 啟動且 drafter 的 `config.json` 為 `"bad"` 時同樣崩潰。目標沒有內嵌 `quantization_config`、而 `hf_quant_config.json` 為 `["NVFP4"]` 時，明確 Humming 啟動也會崩潰。必要行為是這些檔案都視為無法讀取的設定：寫入警告，並避免對非 mapping 呼叫 `.get`。

最小回歸測試：對 `load` 分別回傳 `[]`、`"nope"`、`["Qwen"]`，斷言 `diagnose` 回傳報告而不是例外，且 `target.readable` 為 False，並帶有無法讀取 `config.json` 的警告。另加一筆 drafter `config.json` 為字串的案例。

最小修正方向：`read_json` 或 `diagnose` 只接受 JSON object；其他值走現有的讀取失敗路徑。

## 4. 低：`architectures` 若是字串，qualification 會把它當成 27B NVFP4

`target_key` 用 `in` 檢查 architecture 名稱。`architectures` 若是單一字串，子字串比對會成立，doctor 因而把該目標標成已量測的 `qwen3.8-27b-nvfp4`，並把 AR 啟動報成 supported。SGLang 載入模型時使用 `architectures[0]`，字串會變成第一個字元，啟動無法依這個設定完成。

- `ax-engine-sglang/ax_engine_sglang/qualification.py:70-78`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:413-416`
- `results/sglang_1_0_1_port/raw/upstream/v101/model_executor/model_runner_components/startup_weight_load.py:421`

輸入與狀態：把 `QWEN38_27B_NVFP4` 的 `architectures` 從 `["Qwen3_5ForConditionalGeneration"]` 改成字串 `"Qwen3_5ForConditionalGeneration"`，其餘 GDN 形狀與 NVFP4 欄位不變。`target_key` 回傳 `qwen3.8-27b-nvfp4`，與 list 形式相同。doctor 對該目標的 AR 啟動回傳 `status=supported`、`qualified_as=qwen3.8-27b-nvfp4`。必要行為是 `architectures` 不是字串序列時不要給出 qualification 名稱，也不要把這次啟動報成 supported。

最小回歸測試：`target_key({**QWEN38_27B_NVFP4, "architectures": "Qwen3_5ForConditionalGeneration"})` 應為 `None`；同一設定的 doctor AR 報告不應是 supported。

最小修正方向：只在 `architectures` 為非字串序列時做名稱比對，否則視為無法辨識的目標設定。
