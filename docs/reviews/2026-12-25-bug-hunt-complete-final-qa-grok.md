這次是只讀的最終核對：我會先讀工作區規則與技能說明，再對照 diff、測試與呼叫點。

工作區變更集中在八個檔案。接著讀完整 diff 與呼叫點，逐項核對這六個修正。

接著讀各修正的呼叫點、installer 與既有測試，確認接受與拒絕路徑。

FAIL

修正 6 未完成：`doctor` 已把非字串成員的 `architectures` 記成錯誤，但組報告時仍把它交給會假設成員是字串的呼叫，行程直接崩潰，沒有回傳拒絕報告。其餘五項修正的接受與拒絕路徑核對通過。

## 失敗：非字串 `architectures` 成員會讓 doctor 崩潰

- `ax-engine-sglang/ax_engine_sglang/doctor.py:270-274` 會檢查目標 `architectures` 是否為字串 list，並寫入錯誤。
- 同一函式隨後仍執行 `ax-engine-sglang/ax_engine_sglang/doctor.py:438` 的 `is_qwen4_exp(target or {})`。
- `ax-engine-sglang/ax_engine_sglang/defaults.py:140` 對每個成員做 `"Qwen4Exp" in name`。成員是 `int` 或 `None` 時，`in` 要求可迭代物件。

最小重現：

```python
from ax_engine_sglang import doctor
target = {
    "architectures": [1],
    "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 48,
                    "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16},
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
}
doctor.diagnose(
    doctor.parse(["target"]), {},
    load=lambda path, name, revision=None: target if name == "config.json" else None,
    capability=(12, 0), sglang="1.0.1")
```

觀察結果：`TypeError: argument of type 'int' is not iterable`。`architectures: [None]` 與 `["Qwen3_5ForConditionalGeneration", 1]` 同樣崩潰。

必要行為：回傳報告，`status` 為 `unsupported`，錯誤含 `invalid architectures: expected a list of strings`。字串 `architectures` 目前會正確拒絕；合法 list 仍為 `supported` 且 `qualified_as=qwen3.8-27b-nvfp4`。

同一缺口也出現在 drafter。`doctor.py:440` 呼叫 `drafter_kind`，`defaults.py:285` 對成員做 `name.startswith(...)`。drafter `config.json` 的 `architectures` 為 `[1]` 時，觀察結果是 `AttributeError: 'int' object has no attribute 'startswith'`。這次變更只檢查目標欄位。

最小修正方向：欄位已判定非法後，不要再把它當成字串序列使用。組 `target.qwen4_exp` 與 `drafter.kind` 前先確認 `architectures` 是字串 list；drafter 也套用相同檢查。`is_qwen4_exp` 與 `drafter_kind` 對非字串成員應直接視為不符合，避免其他呼叫點再崩潰。

## 已核對且成立的項目

1. `paired_speed.py` 先套用 `--sets` / `--conc`，空選取、部分重疊、不相交、`--conc` 只落在單邊，都會拒絕。共同覆蓋，以及 `--sets code`、`--conc 1`、兩者同時指定的子集，仍可比較。
2. `branch_pages` 在 `size=1,width=8` 且無 live mask 時得到 `indptr=[0,0,0,0,0,0,0,0,1]`、`pages=[10]`。`size` 0..11、`width` 1..9 的長度都等於可見 page 數；`size>=width` 與修正前公式相同。既有等寬、長前綴與 live mask 輸出不變。
3. 明確 `AX_NVFP4_HUMMING=1` 且 `find_spec("humming")` 為空時，doctor 回報與安裝端相同的 `humming-kernels==0.1.20` 錯誤。套件可找到時，同一 SM90 DFlash 啟動為 experimental、無此錯誤。
4. `AX_ALLOW_UNTESTED_SGLANG=1` 且版本不是 1.0.1 時，明確或衍生啟用的 `AX_NVFP4_HUMMING`、`AX_NVFP4_B12X_DOWN128`、`AX_MINIMAX_ATTN_W8A16`、`AX_GDN_CHAIN_REPLAY` 都會被拒絕。同一功能在 SGLang 1.0.1 仍可接受。未開這些功能的未測試版本，允許後仍只警告。
5. `read_json` 與 doctor 的 `load` 只接受 dict。目標的 `[]`、`"nope"`、`["Qwen"]`、`3` 走無法讀取路徑；非物件的 quantization 與 pairing 記錄也不再崩潰。合法 object config 與 object `hf_quant_config.json` 仍可讀。

本次重跑：插件 CPU 套件 961 tests OK，16 skips；聚焦套件 126 tests OK，4 skips；`test_paired_ci.py`、engine contract schema、`compileall`、`git diff --check` 通過。此環境沒有 NVIDIA runtime。
