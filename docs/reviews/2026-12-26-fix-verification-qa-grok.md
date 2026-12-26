我會先讀技能說明與目前 diff，再依閱讀清單核對修復與測試。

開始讀 diff 與相關程式，確認修復是否真的堵住先前的缺陷。

FAIL

`paired_ci` 與 Oracle 的修復成立。巢狀設定驗證擋下了先前的字串與非整數頭數，但 `layer_types` 若不是可迭代物件，doctor 仍會以未處理的 `TypeError` 結束。

## 1. doctor 在已判定 `layer_types` 非法後仍呼叫 `gdn_shape`

- `ax-engine-sglang/ax_engine_sglang/defaults.py:161`
- `ax-engine-sglang/ax_engine_sglang/qualification.py:76`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:440`

`target_config_error` 會把非 list／tuple 的 `layer_types` 記成 `text_config.layer_types must be a list of strings`。`plan`、`resolve` 與 `--ax-auto` 在這之後就停止。doctor 把錯誤寫進 `errors` 後，仍在組報告時呼叫 `target_key` → `gdn_shape`。`gdn_shape` 直接對 `layer_types` 做迭代，整數與布林會拋出 `TypeError`。

最小重現：

```python
target = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "text_config": {
        "model_type": "qwen3_5_text",
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "layer_types": 5,
    },
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
}
doctor.diagnose(doctor.parse(["target"]), {},
                load=lambda path, name, revision=None: target if name == "config.json" else None,
                capability=(12, 0), sglang="1.0.1")
```

觀察結果：`TypeError: 'int' object is not iterable`，堆疊為 `doctor.py:440` → `qualification.py:76` → `defaults.py:161`。`layer_types: true` 同樣在 doctor 崩潰。沒有 nested `text_config`、頂層 `layer_types` 為 `5` 時，結果相同。同一份設定下，`plan` 拋出 `LaunchConfigError`，`resolve` 拋出 `LaunchConfigError`，`expand(["model", "--ax-auto"], ...)` 拋出 `AutoLaunchError`。

應有行為：doctor 回傳 `unsupported` 報告，錯誤文字包含上述 `layer_types` 訊息，行程不以未處理例外結束。

修正方向：`gdn_shape` 在 `layer_types` 不是可迭代的字串序列時回傳 `None`，不要迭代它。doctor 與 `qualification.target_key` 都依賴這個函式。回歸測試應讓 `doctor.diagnose` 吃到 `layer_types: 5` 與 `layer_types: true`，並斷言得到 `unsupported` 報告。

## 已核對且成立的修復

1. `paired_ci.load_lane` 拒絕 `0`、`-1`、`nan`、`inf`、`True`、`"1"`。正整數 `1` 與正浮點時長仍可載入。`--resamples 0` 與 `-1` 在讀檔前就是 argparse 錯誤；缺檔的 `--resamples 0` 也是這個錯誤，不是開檔失敗。合法兩條 lane、`--resamples 5`、整數 `wall_s` 的 JSON 輸出不含 `NaN`／`Infinity`。
2. `match_responses` 對 `[10, 20]` 與 `[10, 20, 30]` 在兩種 dump 順序都配成精確輸出。重複相同輸出、合法截斷、分歧 dump、缺最後一個 bonus 的結果與既有測試一致。
3. `text_config: "x"`、`linear_num_value_heads` 為 `"nope"` 或 `[]`、`layer_types` 為字串、非物件 `quantization_config`、以及 `hf_quant_config.json` 的 `quantization` 為 `"x"` 或 `[]`：doctor 回傳 `unsupported`，沒有崩潰。合法 Qwen3.8-27B NVFP4 的 doctor 狀態為 `supported`，`qualified_as` 為 `qwen3.8-27b-nvfp4`，`gdn_shape` 為 `[48, 48]`。合法 Qwen4-35B 的 `target_config_error` 為 `None`，MTP3 `plan` 成功。字串 `"48"` 與 `48.0` 仍被當成可用頭數，與先前 `int()` 行為相同。

## 實際執行的重現與測試

直譯器為 `.venv/bin/python`。HEAD 為 `d266f7b61bafbd95f0c700602f708ff25954afdd`。審查過程沒有改動上述 10 個已修改檔案。

1. 上列 Python 重現腳本：doctor 對 `layer_types: 5` 與 `true` 崩潰；字串 `layer_types`、非物件 `text_config`、非法頭數與量化設定則回傳報告。
2. `gdn_shape`、`target_key`、`doctor.diagnose` 的 traceback，停在 `defaults.py:161`。
3. `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests -k test_oracle`：`Ran 7 tests`，`OK`。
4. `.venv/bin/python benchmarks/sglang/test_paired_ci.py`：`paired_ci tests passed`。
5. `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests -p 'test_defaults.py'`：`Ran 73 tests`，`OK`。
6. 同樣方式跑 `test_auto.py`：`Ran 13 tests`，`OK`。
7. 同樣方式跑 `test_quality_profile.py`：`Ran 63 tests`，`OK`。
8. 同樣方式跑 `test_benchmark_tools.py`：`Ran 42 tests`，`OK`。
9. `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`：`Ran 966 tests in 15.450s`，`OK (skipped=16)`。
10. `git diff --check HEAD`：無輸出。
