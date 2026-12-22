**結論：**最可能的主因是路由切換，selector 平手是次要嫌疑。我沒有 SGLang 1.0.0 原始碼，也沒有跑硬體，以下是程式碼推論。

## 機制與對照
- `policy.py` 的 `use_btree` 要求整批 greedy。一個 sampled 同伴就會讓 `ax_chain.choose` 把全批改走寬度 8 的 chain；同伴離開後又回到 tree。
- 兩條路由的 GDN 驗證與狀態提交不同，差異會留在後續狀態中。這符合四 token 同伴仍只有 6/48，以及全 greedy 的 48/48。
- `ax_dflash_mixed.py` 只修 selector 平手，且限定 day-0 版本、拒絕 tree 設定。它修補 `DFlashWorkerV2`，但 tree worker 是生成的副本，所以不會生效。

**免重啟對照（同一伺服器）：**
1. 同伴維持 greedy，但加 `return_logprob`，強制走全 greedy chain。若仍大量不符，路由切換即可單獨造成問題。
2. 所有請求（含新的 C1 參考）都加 `return_logprob`，再比較 greedy 與 sampled 同伴。若只有 sampled 組不符，問題在混合 selector。

同時記錄 `tree`、`btree`、`chain`、`tree_fallback` 計數。

## 建議
1. **現在：**列為明確限制，「repeatable」只適用於全 greedy 且無 grammar/logprob 的流量。需要兩者時，分開部署伺服器。
2. **接著：**新增選用的 chain 設定檔：`AX_TREE=0`、`AX_BTREE=0`、寬度 8、保留 replay，其餘旗標不變。現有啟動腳本會拒絕這組值，需獨立分支。sampled 批次本來就走 chain，因此接受規則不變；但排程與亂數順序可能改變個別文字。
3. **僅當對照 2 失敗：**才為 1.0.0 移植 selector 修正。須證明 sampled 列的長度、bonus、trim、RNG 狀態及 proposal 清理逐位元不變。

代價是 greedy 失去 tree，且輸出會異於現有 tree 設定檔。不建議在排程器內分路由佇列，這會改動熱路徑，並帶來飢餓與延遲風險。

## 紅線
- 不改 `use_btree` 預設，不啟用 `AX_TREE_SAMPLING`。
- 不以 `AX_ALLOW_UNTESTED_SGLANG` 繞過版本檢查。
- 不把「符合自身 C1」說成符合 target-only。
- 不放寬比對，也不沿用 tree 的 C1 當 chain 參考。

## 最小測試矩陣
chain 設定檔，4 與 8 slots，各兩次全新啟動：

| 測試 | 通過條件 |
|---|---|
| 全 greedy C1/C4/C8 | 全部符合自身 C1 |
| 五種同伴 × 正反順序 | 每格 48/48 |
| grammar、logprob 同伴 | 全部相符 |
| `check_stream_reuse.py --sampled-peers --require-exact` | 全部 wave 相符，KV 歸零 |
| 測後 C1 重播 | 全部相符 |
| 路由計數 | `tree`、`btree` 皆為 0 |

另在現有 tree 設定檔跑一次全 greedy 回歸。若移植 selector，再加 GPU 配對測試，並納入刻意平手的負對照。
