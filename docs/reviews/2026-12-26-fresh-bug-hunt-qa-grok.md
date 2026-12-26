這是一次唯讀的正確性審查。我先讀取除錯技能與指定閱讀清單，再對照 2026-12-25 已解決的發現，避免重複。

先對照 12-25 已修問題與今日 QA brief，再逐檔看熱路徑與測試。

上一輪已修項目已對上。接下來讀純 Python 狀態模組與對應測試，找新的邊界錯誤。

先核對 HEAD 與先前已關閉的 finding，再對可疑的結果比對路徑做唯讀重現。

BUG

## 1. Oracle 以寬鬆前綴比對，會拒絕本來可以唯一配對的合法 dump

- `benchmarks/sglang/accept_oracle.py:71`
- `benchmarks/sglang/accept_oracle.py:73`
- `benchmarks/sglang/accept_oracle.py:74`
- `benchmarks/sglang/accept_oracle.py:75`
- `benchmarks/sglang/accept_oracle.py:76`

`match_responses` 只靠 token 序列配對。EOS／token budget 截斷規則是 `prefix[:len(saved)] == saved`，缺最後一個 bonus 的規則是 `saved[:-1] == prefix`。兩筆已存回覆的輸出不同、但其中一筆是另一筆的前綴時，一個 dump 會同時命中兩筆，函式直接失敗。

最小重現：

```python
short = {"kind": "chain", "tokens": [10, 20], "accept": 1}
long = {"kind": "chain", "tokens": [10, 20, 30], "accept": 2}
saved = [
    (("code", 0), [10, 20], "sha-a"),
    (("math", 0), [10, 20, 30], "sha-b"),
]
match_responses({"short": [short], "long": [long]}, saved)
```

觀察結果：`ValueError: short: round dump matches more than one saved response`。短 dump `(10, 20)` 精確等於 `code[0]`，同時因缺 bonus 規則等於 `math[0]` 去掉最後一個 token。長 dump `(10, 20, 30)` 精確等於 `math[0]`，同時因截斷規則以 `code[0]` 為前綴。兩種處理順序都會失敗。

應有行為：這兩筆 dump 各自精確等於一筆已存輸出，應配成 `short -> ("code", 0)`、`long -> ("math", 0)`。截斷與缺 bonus 規則只應用在沒有精確命中的 dump 上。

修正方向：先做 `prefix == saved` 的精確配對並扣掉已配對的回覆；剩下的 dump 才套用截斷與缺 bonus 規則。只有放寬後仍有多筆剩餘命中時才報「matches more than one saved response」。

回歸測試：上述兩筆不同長度輸出必須配對成功。既有的重複回覆、合法截斷、分歧 dump 案例維持原結果。

## 2. 巢狀設定型別錯誤會讓 doctor、resolve 與 `--ax-auto` 直接崩潰

- `ax-engine-sglang/ax_engine_sglang/defaults.py:120`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:126`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:128`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:154`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:328`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:437`
- `ax-engine-sglang/ax_engine_sglang/qualification.py:76`
- `ax-engine-sglang/ax_engine_sglang/auto.py:92`

`read_json` 只確認 `config.json` 是物件。`text_config()` 把非物件的 `text_config` 原樣交出去，後續 `.get` 與 `int()` 沒有型別檢查。頂層非物件設定與非法 `architectures` 已被收成診斷結果；巢狀欄位仍會讓檢查行程拋出例外。

最小重現：對 `doctor.diagnose` 載入

```python
{"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": "x"}
```

觀察結果：預設環境下在 `doctor.py:328` 進入 `plan()`，於 `defaults.py:154` 的 `is_qwen4` 拋出 `AttributeError: 'str' object has no attribute 'get'`。`AX_AUTO_DEFAULTS=0` 時，同一設定改在 `doctor.py:437` 的 `target_key` → `gdn_shape` 崩潰。`resolve()` 同樣拋出這個 `AttributeError`。`--ax-auto` 在 `auto.py:92` 的 `gdn_shape` 崩潰，沒有轉成 `AutoLaunchError`。

另一組輸入：

```python
{"architectures": ["Qwen3_5ForConditionalGeneration"],
 "text_config": {"layer_types": ["linear_attention"], "linear_num_value_heads": "nope"}}
```

`doctor.diagnose` 在 `defaults.py:128` 拋出 `ValueError: invalid literal for int() with base 10: 'nope'`。

應有行為：回傳診斷報告或啟動錯誤，標明設定無法使用。行程不應以未處理例外結束。合法的巢狀物件設定應繼續走原本的規劃與資格判斷。

修正方向：`text_config()` 只接受 mapping；`gdn_shape` 與 `gdn_head_dims` 只接受整數頭數與維度。doctor、`plan()`、`resolve()` 與 `--ax-auto` 把這類設定收成不可讀或啟動錯誤。

回歸測試：上述兩組輸入呼叫 `doctor.diagnose`、`resolve` 與 `auto.expand`，斷言得到錯誤報告或 `LaunchConfigError`／`AutoLaunchError`，且不出現 `AttributeError`、`ValueError`、`TypeError`。合法 Qwen3.8 設定的 doctor 結果保持不變。

## 已執行的重現

HEAD 為 `d266f7b61bafbd95f0c700602f708ff25954afdd`。直譯器是 `.venv/bin/python`（Python 3.12.13）。

1. Oracle 配對腳本，輸出：

```text
prefix_pair: RAISED ValueError: a: round dump matches more than one saved response
clip_equals_other: RAISED ValueError: a: round dump matches more than one saved response
missing_bonus_equals_other: RAISED ValueError: a: round dump matches more than one saved response
identical_outputs: RAISED ValueError: a: round dump matches more than one saved response
unique: OK ['a', 'b'] -> [('code', 0), ('math', 0)]
long_first: RAISED ValueError: b: round dump matches more than one saved response
short_first: RAISED ValueError: a: round dump matches more than one saved response
```

2. 規則拆解，輸出：

```text
oracle ValueError short: round dump matches more than one saved response
short dump vs ('code', 0) exact True clip True missing_bonus False
short dump vs ('math', 0) exact False clip False missing_bonus True
long dump vs ('code', 0) exact False clip True missing_bonus False
long dump vs ('math', 0) exact True clip True missing_bonus False
```

3. 既有 fixture `results/pod_workspace/results/track_l_s0o/fi16`：144 筆已存回覆、87 種輸出、跨提示的相同輸出 0 組、嚴格前綴對 0 組；`match_responses` 結果為 `144 / 144`。這批輸出最短 84 個 token，沒有踩到第 1 點的前綴碰撞。

4. doctor／plan／resolve／auto，輸出摘要：

```text
text_config_str is_qwen4: RAISED AttributeError: 'str' object has no attribute 'get'
text_config_str gdn_shape: RAISED AttributeError: 'str' object has no attribute 'get'
heads_str gdn_shape: RAISED ValueError: invalid literal for int() with base 10: 'nope'
heads_list gdn_shape: RAISED TypeError: int() argument must be a string, a bytes-like object or a real number, not 'list'
doctor text_config_str: RAISED AttributeError: 'str' object has no attribute 'get'
doctor heads_str: RAISED ValueError: invalid literal for int() with base 10: 'nope'
plan text_config_str: RAISED AttributeError: 'str' object has no attribute 'get'
resolve defaults-on AttributeError 'str' object has no attribute 'get'
auto AttributeError 'str' object has no attribute 'get'
```

預設 doctor 對 `text_config: "x"` 的 traceback 停在 `doctor.py:328` → `defaults.py:1035` → `defaults.py:154`。`heads_str` 的 traceback 停在 `doctor.py:437` → `qualification.py:76` → `defaults.py:128`。
