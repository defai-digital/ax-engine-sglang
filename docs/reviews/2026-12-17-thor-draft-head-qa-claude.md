## 建議

可以做成 SM110 專用的窄範圍 opt-in，但目前程式不能直接上線。ccc5db3 的 hook 在新簽名下會在啟動時崩潰，也還沒有和 GDN replay 解耦。67.8 對 65.8 tok/s（+3%）是單次結果，落在 REPORT 記錄的跨 launch 變異（最高 2.6%）附近，還不足以證明加速。

## 從原始碼確認的陷阱

1. **仍綁定 GDN replay**：`config.py:361` 強制要求 `AX_GDN_CHAIN_REPLAY=1`。設了 replay，`defaults.py` 的 Qwen4 DFlash 規劃會被跳過。activity 計數器也只在 replay 開啟時安裝（`plugin.py:145`），所以 `ab_dflash_draft_vocab.py:159` 會報錯：找不到 subset 計數。
2. **簽名錯位**：`ax_dflash_draft_vocab.py:199/218/229` 用位置參數轉發 `stream_idx`。新版沒有這個參數，`variant_label` 會錯位，或直接 `TypeError`。如果呼叫端用位置傳入 `variant_label`，它會被當成 `stream_idx`，`:208` 的守衛就失效。
3. **建構與擷取期 AttributeError**：`:151` 讀 `args.enable_pdmux`，在 sampler 建構時就會出錯。`:185` 讀 `dflash._radix_topk`，在擷取期出錯。
4. **replay 選錯圖**：`:228` 在 replay 時無條件覆寫 `variant_label`，連呼叫端已帶的非 None 標籤也蓋掉，可能選錯圖或 KeyError。
5. **Tendem 不受影響卻被計數**：`ax_lattice.py:86` 直接呼叫 `candidate_topk(with_partition=True)`，繞過 `:179` 的 hook。結果 subset 圖實際仍是全詞表，卻計入 draft_vocab，還多佔一組圖記憶體。如果改成真的走 subset，tail 的 lse 會改變 lattice 分數。
6. **權重更新後過期**：打包副本只在 sampler 建構時產生，沒有 `update_model_fields` hook（`ax_qwen4_stable_hc.py:98` 有）。權重更新後 subset 頭會用舊權重。`ax_chain.py:733` 每個寬度都會重新打包一次。
7. **新版屬性**：`:253` 的 `runner._replay_graph_key` 在新版可能不存在。

## 推測（未驗證）

- Qwen4 tokenizer 的 ID 區段（`LEADING_ROWS`/`TAIL_START`）和 Qwen3.8 相同。
- 新版 FlashInfer 的 draft 擷取仍會走 `_create_prefill_wrappers`。若沒有，兩個圖會各自持有 plan buffer，可能重現 CUDA 700。
- 共用的 BF16 頭在 KV 配置之後才複製，約 148,736×hidden×2 bytes，會壓縮 Thor 的 graph 保留空間。
- 在 overlap 排程下，`output_ids` 可能落後一輪，只會降低接受率。

## 最小相容設計

- install 時對兩個函式取 `inspect.signature`，要求含 `variant_label`。wrapper 改用 `*args, **kwargs` 加 `bind`，轉發時只用關鍵字改 `variant_label`。
- `key` 只在標籤為 None、而且該尺寸已擷取 subset 圖時才覆寫。
- topk 函式依序找 `radix_topk`、`_radix_topk`；pdmux 改用 `getattr(args, "enable_pdmux", False)`。
- 新增一條獨立路徑：要求 SM110、`AX_QWEN4_STABLE_HC=1`、TP/PP/DP=1。拒絕和 LATTICE、tree、`AX_DRAFT_MODEL`、LoRA 同開。原本的 replay 路徑保持不變。
- 擷取時若 plan wrapper 沒命中就 raise。
- 權重更新後重新打包；activity 計數器改為獨立安裝。

## 測試

**CPU**
- 兩種簽名 × 位置/關鍵字呼叫，斷言轉發出去的參數正確。
- 非 None 標籤不被覆寫；未擷取的尺寸會回退。
- 兩種 topk 名稱；server args 缺 `enable_pdmux` 時不出錯。
- config 組合矩陣。
- greedy 加 sampled 的混合批次、含排除 token 的請求都會回到全詞表頭。
- 權重更新後重新打包。

**Thor**
- 同一請求內 full → subset → full 交替，涵蓋 bs 1–4（含 3 補到 4）。
- 混合批次的 subset 計數必須為 0。
- 多語回退檢查；權重更新後的輸出要和重新啟動後一致。
- 記錄啟動前後的可用記憶體。
- 兩台 Thor，啟動順序平衡，每次 24 prompts 以上，加上 graph timing；記錄 tokens/verify 和 subset 輪數。
