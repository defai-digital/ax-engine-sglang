先依序讀取指定檔案與三個最新 commit，再對照程式與文件找問題。

接著讀取後續檔案與三個 commit 的變更範圍。

用本機 Python 核對 `--ax-auto` 的解析與環境變數行為，不啟動伺服器、不連外。

**結論：先修正，再發行。**

**高**
- `ax-engine-sglang/ax_engine_sglang/auto.py:109`：輸入 `serve MODEL --ax-auto -- --host 127.0.0.1`。`--ax-auto` 被拿掉後，補上的 speculative 旗標接在 `--` 後面，argv 變成 `MODEL -- --host … --speculative-algorithm …`。若 SGLang 依 argparse 在 `--` 停止解析選項，伺服器會在沒有 drafter 的情況下被接受啟動（此點依 argparse 慣例推論，倉庫內沒有 SGLang 原始碼）。
- `auto.py:81` 呼叫 `doctor.parse`：輸入 `serve MODEL --ax-auto --help`。doctor 的 argparse 印出 doctor 說明並以 0 結束，serve 不會啟動，也不會顯示 SGLang 說明。`-h` 同樣如此。

**中**
- `auto.py:108`：輸入 `AX_POLICY_MODE=static serve MODEL --ax-auto`。`CUSTOM_ENV` 把任何非空的 `AX_POLICY_MODE` 或 `AX_DRAFT_MODEL` 當成自訂鏈設定，`CHAIN_ENV` 整組不寫入。八槽啟動缺少 `AX_CHAIN_WIDTH=8` 等變數；`defaults.py` 註解寫明這些變數無法由 launch defaults 補上。`ax-engine-sglang/README.md:53` 只寫「鏈或 tree 變數已設定時略過」，與程式不符。
- `auto.py:102-107`：輸入 `serve MODEL --ax-auto --max-running-requests 0`（`-1` 亦同）。啟動被接受，並加上 `--cuda-graph-max-bs-decode 0`。
- `auto.py:87-88`：輸入 `serve MODEL --ax-auto --speculative-algorithm FC1_DFLASH_TREE` 會被拒絕；說明寫的是可自行加旗標。

**低**
- `benchmarks/sglang/gpu_wheel_smoke.py:47-50,119-120`：`--ax-auto` 煙霧只核對 algorithm、model_path 與 `spec_verify_ct`。即使沒設八槽或 chain 環境，只要投機解碼有跑，檢查仍可能通過（八請求在 `max_running_requests=1` 時是否仍能完成，此點未在 SGLang 上證實）。
- `scripts/install.sh:38`：`pip install` 未升級 pip；舊 venv 可能裝失敗（未實跑）。

未檢查：SGLang 1.0.0 wheel 內 `_build_resolved_backend` 簽名與 `eagle_sample` 原始碼、GPU 煙霧、`install.sh` 實裝、CPU 測試套件。
