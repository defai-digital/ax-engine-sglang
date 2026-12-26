先讀取驗證技能與相關變更，再逐項核對六項已確認問題的實作與回歸測試。

這次是唯讀終審，先對照 git diff、生產程式與指定回歸測試。

接著讀六項變更的生產程式、呼叫點與既有相容測試。

工作區在審查期間有變動，先重新對照目前 diff 與六項實作。

FAIL

1. `benchmarks/sglang/accept_oracle.py:73-74` 把 dump 可比對條件收成「完全相等」或「只少最後一個 bonus」。真實 round dump 常比已存輸出更長：EOS 或 token budget 會截斷 `output_ids`，但 `committed_text` 仍保留該輪多出來的已提交 token。`audit_round` 本來就會裁到已存長度；現在比對階段直接拒掉這些 dump。

重現：對 `results/pod_workspace/results/track_l_s0o/fi16` 的 `rounds.jsonl` 與 `ids/**/ids*.jsonl` 呼叫 `match_responses`。舊條件可對上 144 筆已存回覆；目前丟出 `ValueError: 130 saved responses have no matching round dump`。其中 `code[0]` 以 `stop` 結束，已存 173 個 token、結尾 `[..., 71093, 248046]`，dump 提交 174 個且多出 `198`。`math[5]` 以 `length` 結束，已存 512 個 token，dump 提交 516 個。

最小合成輸入：
```python
match_responses(
    {"r": [{"kind": "chain", "tokens": [10, 248046, 198], "accept": 2}]},
    [(("code", 0), [10, 248046], "sha")],
)
```
同樣失敗。`test_oracle_rejects_committed_tokens_beyond_the_saved_output` 把這個合法截斷寫成應拒絕。

修正方向：繼續接受「dump 以完整已存輸出為前綴」的 EOS／budget 截斷，以及只缺最後 bonus 的情況；只拒絕無法對上已存輸出的 dump。

2. `ax-engine-sglang/ax_engine_sglang/auto.py:72-75` 只在 `--ax-auto` 後面沒有家族名時，才把後接模型移到 argv 前端。文件寫法 `--ax-auto tendem` 仍會把模型留在旗標後面，`doctor.parse` 讀不到。

重現：
```python
expand(["--port", "1", "--ax-auto", "tendem", "model"], {}, load=loader, capability=lambda options: None)
```
結果是 `AutoLaunchError: --ax-auto needs a model`。同一組參數改成 `--ax-auto=tendem` 則會成功，且 `model` 被移到最前。`model --ax-auto eagle` 與 `--model-path model --ax-auto eagle` 仍會拒絕。

修正方向：吃掉家族名之後，若下一個裸詞是模型且先前還沒有目標，把它移到前端；若與已給的相同模型重複，刪掉這份複本。

其餘四項核對通過：
- `paired_ci.py:167-168` 在交集為空時以 `lanes have no prompts in common` 結束；`test_paired_ci.py` 通過。
- `defaults.py:1368` 讓 `AX_AUTO_DEFAULTS=0` 且 `AX_QWEN4_STABLE_HC=1` 仍進入 `plan()`；SM100、非 Qwen4、TP2 都會被拒絕，SM120 合法啟動仍只做檢查、不套用自動預設。
- `config.py:277-279` 與 `defaults.py:960-962` 都拒絕 `AX_QWEN4_MTP3=1` 加上 `AX_QWEN4_STABLE_HC=1`；`resolve()` 在關閉預設時也會拒絕。
- `ax_chain.py:423`、`444-446`、`534`：需要 tree graph 且過濾後沒有 batch 1 時，丟出明確的 batch size 1 錯誤；tree 關閉的未使用 main graph 會呼叫原本 capture，並在 `capture_bs` 為空時跳過 `max`。`_install_main_only` 與 `_install_graphs` 都有這層保護。
