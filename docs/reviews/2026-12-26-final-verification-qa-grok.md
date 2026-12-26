先讀技能說明與指定審核材料，再依閱讀順序核對目前工作樹 diff。

接著核對 HEAD、diff 與四個修復相關檔案，確認 follow-up 是否真的堵住先前發現。

審查期間 `doctor.py` 與測試檔的 diff 行數變了，先重新讀目前工作樹再核對結論。

PASS

目前相對 `d266f7b` 的修正成立，沒有確認到新的具體正確性缺陷。審查期間工作樹曾更新 `doctor.py` 的 `int()` 失敗處理；下列結論以最後讀到的 diff 為準。

## Follow-up

`gdn_shape` 在 `layer_types` 不是 list/tuple 時回傳 `None`（`defaults.py:161-163`）。對 `5`、`True`、字串、整數列表、混合非字串成員、dict，巢狀與頂層兩種寫法，doctor 都回傳 `unsupported`，沒有未捕捉例外。`plan`/`resolve` 丟出 `LaunchConfigError`，`--ax-auto` 丟出 `AutoLaunchError`。合法 list 與 tuple 的 shape 仍是 `(48, 48)`。混合成員列表不會讓 `gdn_shape` 崩潰，但 `target_config_error` 仍會拒絕。

`doctor.parse` 對空、零、負值的 `--cuda-graph-bs-decode` / `--cuda-graph-bs-prefill`，在 `=…` 與空白分隔形式都以 argparse 狀態 2 結束（`doctor.py:197-198`）。`1 8` 與 `=8` 仍可解析，且 `model_path` 維持 `target`，實際值為 `[1, 8]` 與 `[8]`。超過整數字串上限的十進位 token 也以狀態 2 結束，沒有 `ValueError`。

## 原先四組修正

- `paired_ci.load_lane` 拒絕 `0`、`-1`、`nan`、`inf`、`True`、`"1"`；正整數與正浮點仍可載入。`--resamples 0`/`-1` 在開檔前就是 argparse 錯誤。
- `match_responses` 先做精確比對。`[10, 20]` 與 `[10, 20, 30]` 在兩種 dump 順序都配到各自輸出；合法截斷、重複缺 bonus、分歧 dump 行為不變。
- 非物件 `text_config`、非整數頭數、非物件量化設定：doctor 為 `unsupported`，`plan`/`resolve`/`--ax-auto` 走公開錯誤型別。合法 Qwen3.8-27B NVFP4 為 `supported`，`qualified_as=qwen3.8-27b-nvfp4`，`gdn_shape=[48, 48]`。合法 Qwen4 MTP3 `plan` 成功。`"48"` 與 `48.0` 仍被當成可用頭數。

## 實際執行

直譯器：`.venv/bin/python`。HEAD：`d266f7b61bafbd95f0c700602f708ff25954afdd`。審查過程沒有改上述 10 個已修改檔案。

1. 上述 doctor / `plan` / `resolve` / `expand` / `gdn_shape` 重現腳本。
2. `doctor.parse` 對兩個 graph flag 的空、`0`、`-1`、`=0`、`=-1`、`1 0`、長數字字串，以及合法 `1 8`、`=8`。
3. Oracle 精確配對、截斷、重複缺 bonus、分歧 dump。
4. `paired_ci.load_lane` 的合法/非法 `wall_s`，以及缺檔時 `--resamples 0/-1`。
5. `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests -p 'test_defaults.py'`：`Ran 73 tests`，`OK`。
6. 同樣方式跑 `test_auto.py`：`Ran 13 tests`，`OK`。
7. 同樣方式跑 `test_quality_profile.py`：`Ran 64 tests`，`OK`。
8. 同樣方式跑 `test_benchmark_tools.py`：`Ran 42 tests`，`OK`。合計 192。
9. `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：`paired_ci tests passed`。
10. `git diff --check d266f7b`：無輸出。
