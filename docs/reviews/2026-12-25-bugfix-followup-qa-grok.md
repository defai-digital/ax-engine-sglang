先讀取 QA 技能與本次閱讀清單，再以唯讀方式核對 first-round 修正與現行程式。

技能要求先快照工作樹狀態，接著依閱讀清單核對生產程式與回歸測試。

PASS

第一輪指出的 oracle 截斷與 `--ax-auto` 後置模型都已對上現行行為；其餘指定修正也未留下可重現的正確性錯誤。

**Oracle.** `benchmarks/sglang/accept_oracle.py:73-74` 仍接受 dump 以完整已存輸出為前綴，以及只缺最後 bonus 的情況。`results/pod_workspace/results/track_l_s0o/fi16` 對上 144/144；`code[0]` 已存 173 token、dump 提交 174 且結尾為 `198`。合成截斷可匹配，分歧 dump 會拒絕。

**`--ax-auto`。** `--port 1 --ax-auto tendem model` 與 `--port 1 --ax-auto=tendem model` 都會把 `model` 放到 argv 前端；`--model-path model --ax-auto=tendem model` 會去掉重複目標。`model --ax-auto eagle` 仍拒絕。

**其餘修正。** 無交集 lane 以 `lanes have no prompts in common` 結束。`AX_AUTO_DEFAULTS=0` 且 `AX_QWEN4_STABLE_HC=1` 時，SM100、非 Qwen4、TP2 仍會被拒，合法 SM120 只保留檢查註記。`AX_QWEN4_MTP3=1` 加上 stable HC 在 `config.py`、`plan()`/`resolve()` 與 doctor 都會拒絕。需要 tree graph 且沒有 batch 1 時，`_install_main_only` 與 `_install_graphs` 都給出 batch size 1 錯誤；trees 關閉的未使用 main capture 會呼叫原本 capture，並在 `capture_bs` 為空時跳過 `max`。

本次核對：完整 CPU suite 955 tests，OK，16 skips；`benchmarks/sglang/test_paired_ci.py`、schema、compileall、`git diff --check` 通過。
