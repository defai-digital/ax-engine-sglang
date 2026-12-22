**判決：** 結果是混合且初步的：四槽 C2 提升 11.3%，但 C4 下降 3.6%；八槽 C4 提升 5.9%，C8 下降 2.2%。四槽 C2 的文本全不同，而控制組連序列重複檢查也不一致，因此目前不能把差異歸因於 AX，也不足以修改啟動器或程式。

**區分原因：** 固定輸入 IDs、請求順序、輸出長度與並發，用 `/generate` 分別測固定群組和獨立 refill，並以 ABBA 順序冷啟動。逐請求記錄完整輸出 IDs、`spec_verify_ct`、完成 token 數、wall time 與 TTFT；對相同文本的配對結果比較：

- tokens/verification 下降、verify 次數增加：額外驗證輪。
- verify 次數相同但 seconds/verification 增加：每步變慢，再以 target-graph 間隔或 profiler 確認。
- 文本不同：先視為批次組成或數值路徑差異，不直接比較其逐請求輪數。

在相同基座上逐項切換 stable HC、short QSA、draft subset，避免把三項效果合併歸因。

**負對照：** 無 plugin 對無 plugin 的 A/A 重跑必須重現固定群組的 IDs 與驗證計數；另比較「AX 載入但三項功能關閉」與無 plugin。A/A 若仍漂移，就停止版本間歸因。

**半負載改善：** 四槽 C2 直接使用現有 `thor-throughput 4 --width 4`；報告中 width 4 的 C2 約 111 tok/s，且有較好的同配置重複紀錄，無需改程式。

只有增益跨多次冷啟動、screen/holdout 都超過 A/A 變異，且滿載、答案品質及 stress 檢查無回退，才調整預設值或程式。
