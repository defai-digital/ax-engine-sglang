**具體阻斷項**

- 兩臂必須明確是 `thor-throughput 8` 與 `QWEN4_TUNE_WIDTH=4 AX_THOR_BF16_TILES=1 thor-deterministic triton 8`；deterministic 未設寬度會沿用 8，整個比較失效。任何不完整串流、環境或提示不一致，該 pair 作廢。
- `stream_pass` 固定 128 tokens 且 `ignore_eos=True`。多語集若也如此，結論只適用固定長度流量，不能外推正常 EOS；正常上線建議還需原 cap 下的 EOS/length/cap、questions/min 與 tok/s。
- 未預先定義輸出接受標準及 TTFT/請求延遲 SLO，就只能報告速度，不能給 go/no-go。

**必要控制與判定**

- 固定 released wheel、模型／草稿／tokenizer／client 版本，保存完整 resolved 環境；使用相同 chat-template IDs、seed、warmup、到達與 refill 時序。跨 pair 平衡負載順序，記錄 admission/prefill 分組、溫度、時脈及記憶體。
- 報告每對各負載的吞吐、wall/request latency、TTFT，以及逐提示 ID hash 和 verification count；後者是每請求次數總和，不是 GPU batch 數。24 請求的 p95 僅宜粗看。
- 預設主指標與最小實務差異；要求 4/4 paired wins 且 paired CI 排除零，並無 SLO 或 C1/C4 明顯回退，否則判定平手／證據不足。
- Hash 只衡量一致性。跨組差異不能當作品質分數；沒有 answer key 時，需代表性人工審查才能支撐品質相關上線建議。
