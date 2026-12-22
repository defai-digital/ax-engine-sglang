1. **影響範圍**：這是合法物件前綴在 64 token 上限截斷；336/336 一致及正常聊天請求可解析，未支持修改 grammar 或 mixed。compact 開關會作用整個 server 的 constrained JSON，包含 C1、非 mixed 與一般格式化輸出；語義可相同，但文本、token 數及 ID 會改變。不宜改預設、提高上限、更換 grammar 或調整 mixed/sampling，以免擴大行為與品質變因。

2. **最小對照**：維持 Thor deterministic、八槽、寬八、mixed，僅用一般 AX CLI 加 `--constrained-json-disable-any-whitespace`；default／compact 各自新啟動，AB、BA 各兩輪。固定 24 個同 schema 請求，含原重現及清楚聊天指令，上限 64。每輪先取各臂 C1 參照，再跑 C8「6 greedy JSON＋2 sampled companions」，正逆序共 48 個 JSON。完整合規須自然停止、JSON parse 與 schema 驗證全過；門檻為 compact 48/48 且原例修復，兩臂 mixed 對各自 C1 均 48/48。記錄 C1/C8 總 tok/s、E2E p50/p95 與輸出 token 數；採樣同伴只維持負載，不要求跨臂同文。吞吐降幅逾 2% 或 p95 增幅逾 5%，且兩輪同向，即否决。

3. **建議**：只補一般 CLI 的診斷說明，不增專用啟動選項。理由是目前僅有單一病理提示，而此開關屬全域格式策略，證據不足以擴充介面。放棄條件是 compact 未修復原例，或任一正確性門檻失敗、確認效能回退；屆時連診斷建議也撤回。
