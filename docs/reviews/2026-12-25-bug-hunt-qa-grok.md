這是一次唯讀審查。我先讀技能與指定模組，確認範圍後再對測試與呼叫點做對照。

接著讀指定的設定與啟動模組，對照測試覆蓋範圍。

先核對已重現的解析與 launch 路徑，並補讀相關測試，確認哪些才算可報告的正確性問題。

接著核對 launch 入口與旗標語意，並用 CPU 重跑先前的候選案例。

## 1. Medium：`AX_AUTO_DEFAULTS=0` 時 `resolve()` 跳過 stable HC 的啟動檢查

`plan()` 與 `doctor` 會拒絕超出範圍的 `AX_QWEN4_STABLE_HC=1`，但 serve 走的 `resolve()` 在關閉自動預設時直接返回，同一組設定被接受。

**位置**
- `ax-engine-sglang/ax_engine_sglang/defaults.py:984-988`：`plan()` 呼叫 `launch_error`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:1359-1367`：`resolve()` 在 `AX_AUTO_DEFAULTS=0` 時提早返回，例外清單沒有 `AX_QWEN4_STABLE_HC`
- `ax-engine-sglang/ax_engine_sglang/doctor.py:311`：doctor 直接呼叫 `plan()`
- `ax-engine-sglang/ax_engine_sglang/config.py:216`：設定解析接受此旗標
- `ax-engine-sglang/ax_engine_sglang/plugin.py:118-120`：外掛依旗標安裝修補
- `ax-engine-sglang/ax_engine_sglang/ax_qwen4_stable_hc.py:15-22`、`83-86`：範圍定義，以及模型載入時的再次檢查

**重現**
環境為 `AX_QWEN4_STABLE_HC=1 AX_AUTO_DEFAULTS=0`，目標是 Qwen4 MoE，capability `(10, 0)`：

- `plan(...)` 拋出 `LaunchConfigError: AX_QWEN4_STABLE_HC=1 requires CUDA SM110 or SM120`
- `doctor.diagnose(...)` 狀態為 `unsupported`，錯誤相同
- `resolve(...)` 回傳 `Plan(env={}, args={}, notes=[])`

同樣地，稠密目標得到 `requires a Qwen4 MoE target`，`tp_size=2` 得到 `currently requires TP1, PP1 and DP1`；這兩種輸入的 `resolve()` 也都接受。預設開啟時，`resolve()` 會拒絕 SM100。模型載入掛鉤仍會呼叫 `launch_error`，因此不支援的啟動會拖到載入權重才失敗；啟動解析與 doctor 在這一步已經不一致。`tests/test_defaults.py:285-298` 只覆蓋同時設定 `AX_DFLASH_DRAFT_VOCAB=1` 的路徑，那時 `resolve()` 仍會進入 `plan()`。

**最小回歸測試**
```python
def test_stable_hc_is_validated_when_defaults_are_disabled(self):
    env = {"AX_QWEN4_STABLE_HC": "1", "AX_AUTO_DEFAULTS": "0"}
    launch = args("DFLASH", model_path="target", speculative_draft_model_path="draft")
    with self.assertRaisesRegex(LaunchConfigError, "SM110 or SM120"):
        resolve(launch, environ=env, capability=(10, 0),
                load=lambda path, name, revision=None: QWEN4_35B if path == "target" else DFLASH2)
```

**修正方向**
把 `environ.get("AX_QWEN4_STABLE_HC") != "1"` 加進 `resolve()` 的提早返回條件，讓關閉預設時仍執行 `plan()` 的 `launch_error`。

## 2. Medium：`--ax-auto` 前面已有參數時，後面的模型名被當成 drafter 家族

`take_option` 在 `rest` 非空且下一個 token 不是旗標時，會把該 token 當成家族名。註解寫明 `--ax-auto MODEL` 應保留模型名。

**位置**
- `ax-engine-sglang/ax_engine_sglang/auto.py:59-66`
- `ax-engine-sglang/ax_engine_sglang/cli.py:29-30`
- `ax-engine-sglang/tests/test_auto.py:80-82` 只覆蓋 `--ax-auto` 位於 argv 開頭

**重現**
- `take_option(["--ax-auto", "model"])` 得到 `("dflash2", ["model"])`
- `take_option(["--model-path", "model", "--ax-auto", "model"])` 拋出 `AutoLaunchError: --ax-auto takes dflash2 or tendem, not 'model'`
- `expand(["--model-path", "model", "--ax-auto"], ...)` 成功
- `expand(["--model-path", "model", "--ax-auto", "model"], ...)` 以上述錯誤失敗
- `doctor --sm 12.0 --model-path model --ax-auto model` 與 `serve --model-path model --ax-auto model` 經 `cli.main` 進入同一個 `expand()`，啟動在補全前結束

應保留 `model`，家族維持 `dflash2`，並完成與 `--model-path model --ax-auto` 相同的啟動。

**最小回歸測試**
```python
def test_model_after_ax_auto_is_kept_when_model_path_is_already_set(self):
    launch = expand(["--model-path", "model", "--ax-auto", "model"], {},
                    load=loader(NVFP4), capability=lambda options: None)
    self.assertEqual(launch.argv[0:2], ["--model-path", "model"])
    self.assertIn("--speculative-draft-model-path", launch.added)
```

**修正方向**
只有在下一個裸詞是已知家族、或後面連續兩個裸詞時才把它收成家族。模型名是否已由 `--model-path` 或開頭位置參數提供，交給後面的 `parse()` 判斷；不要因為 `rest` 裡已有旗標就把模型名吃掉。

## 3. Medium：`AX_QWEN4_MTP3=1` 會讓已開啟的 stable HC 通過檢查且不會安裝

MTP3 分支在 stable HC 檢查之前返回，外掛註冊也在安裝修補之前返回。設定仍被接受，doctor 把 `AX_QWEN4_STABLE_HC=1` 列為已啟用的實驗功能。

**位置**
- `ax-engine-sglang/ax_engine_sglang/defaults.py:959-972`：MTP3 檢查後直接 `return result`
- `ax-engine-sglang/ax_engine_sglang/defaults.py:984-988`：stable HC 檢查位於該返回之後
- `ax-engine-sglang/ax_engine_sglang/plugin.py:84-88`：MTP3 註冊後直接返回
- `ax-engine-sglang/ax_engine_sglang/plugin.py:118-120`：stable HC 安裝在 `_install_fixes` 內
- `ax-engine-sglang/ax_engine_sglang/config.py:275-276`：只拒絕 verified 組合
- `ax-engine-sglang/ax_engine_sglang/doctor.py:393`：依設定旗標列出 stable HC
- `ax-engine-sglang/tests/test_maintenance.py:356-369`：只驗證單獨 MTP3 不呼叫 `_install_fixes`

**重現**
Qwen4、`NEXTN`、steps 3、top-k 1、draft tokens 4，環境為 `AX_QWEN4_MTP3=1 AX_QWEN4_STABLE_HC=1`：

- `PluginConfig.from_env` 接受兩個旗標
- capability `(10, 0)` 或 `tp_size=2` 時，`plan()` 接受，notes 只有 MTP3
- `doctor.diagnose(..., capability=(10, 0), sglang="0.5.24.dev1+gcd1dc28")` 狀態為 `experimental`，`experimental_features` 含 `AX_QWEN4_STABLE_HC=1`，沒有錯誤
- 以相同環境呼叫 `plugin.register()` 後 `_registered` 為真，`_install_fixes` 呼叫次數為 0

單獨設定 `AX_QWEN4_STABLE_HC=1` 時，`plan()` 會因 SM100 或 TP2 拒絕。合開 MTP3 後，啟動被接受，stable HC 修補沒有安裝，服務走原生 HC。

**最小回歸測試**
```python
def test_mtp3_refuses_stable_hc(self):
    launch = SimpleNamespace(speculative_algorithm="NEXTN", speculative_num_steps=3,
                             speculative_eagle_topk=1, speculative_num_draft_tokens=4,
                             model_path="target", tp_size=1, pp_size=1, dp_size=1)
    with self.assertRaisesRegex(LaunchConfigError, "AX_QWEN4_STABLE_HC"):
        plan(launch, {"AX_QWEN4_MTP3": "1", "AX_QWEN4_STABLE_HC": "1"},
             QWEN4_35B, None, capability=(12, 0))
```

**修正方向**
在 MTP3 分支返回前，若 `AX_QWEN4_STABLE_HC=1` 就拒絕啟動；`PluginConfig.validate` 同步拒絕這個組合，避免 doctor 把未安裝的旗標報成已啟用。
