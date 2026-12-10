### Verdict

APPROVE

### Findings

None.

### Missed risks

已確認的問題是 `ninja` 已安裝，但不在啟動程序的 `PATH`。目前的 diff 已修正直接執行 `bench_27b_nvfp4.py` 與 `ax-engine-sglang serve` 的情況。兩者都把目前 Python 的 `bin` 放在原有 `PATH` 前面。不要對 `sys.executable` 呼叫 `resolve()`，否則可能跟隨符號連結而跳出虛擬環境。直接執行 `python -m sglang.launch_server` 仍需先啟用 venv 或手動設定 `PATH`，現有 README 已說明。若要提早報錯，最小做法是在已知需要 JIT 的路徑用 `shutil.which("ninja", path=effective_path)` 檢查可執行檔。編譯器與 CUDA 連結器相容性尚未驗證，不宜設成通用安裝門檻。現有兩個假 `ninja` 測試足以覆蓋這次回歸，我也用唯讀 CPU 檢查確認兩個入口都能處理未設定的 `PATH` 並保留既有路徑。
