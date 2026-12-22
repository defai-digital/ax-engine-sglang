**建議：保留預設排除，只為一個狹窄的明確例外做測試**

**已觀察到的結果**
- 子集對比 full head：C1 +3.1%、C4 +1.9–2.1%、C8 +0.8–1.1%。兩次重啟之間的差距不超過 0.4%，所以增益超出噪音，但 C8 只是勉強超出。
- 288 筆輸出都和四 slot 確定性參考相符。
- 在確定性模式下，stable HC 等同於沒有作用（`ax_qwen4_stable_hc.py` 只是跳過 atomic mix）。現在需要它，只因為 `config.py:364` 規定 draft vocabulary 必須搭配 stable HC 或 replay。
- 現有 Triton width 8 的 C1 已達 62.85 tok/s，高於 width 4 子集的 57.99。調寬度給使用者的好處比子集更大。

**最小設計**
1. `thor-deterministic triton 8 subset` 改由啟動器自己設定 `AX_DFLASH_DRAFT_VOCAB=1 AX_QWEN4_STABLE_HC=1`。從 shell 繼承的非 0 值照樣拒絕，維持 `run_qwen4_5090.sh:22` 的語意。
2. `defaults.py:840` 只放行同時符合以下條件的組合：
   - 有 `--enable-deterministic-inference`，而且 `rl_on_policy_target is None`
   - target 用 FlashInfer，draft 明確指定 Triton
   - 有界 prefill、8 slots，寬度在已量測的集合內
   - 有啟動器專用的旗標

   其他組合（FlashInfer draft、4 slots、on-policy、未量測的寬度）一律拒絕。
3. 計畫說明寫：「此設定內的可重現性；不保證與 AR 一致；也不保證與 full-head 路由輸出相同。」`ax-tune` 和現有的確定性捷徑都不改。

**門檻**
- 約 200 個提示，ABBA 順序重啟。
- 子集在 C1 和 C4 的增益至少 2%，並且大於重啟差距。
- 依提示比對，輸出 100% 等於 full-head 確定性參考，混合 batch 也要。
- width 8 的結果出來後要重新評估。增益低於門檻就維持排除。

**風險最高的正確性機制（推測）**
子集或 full graph 是以整個 batch 為單位決定的，會受同 batch 其他請求影響：sampling、grammar、最近 64 個 token 內出現被排除的 ID，都會讓整批改用 full head。結果是單一請求的 draft 提案會隨同批請求改變，這正是確定性模式要消除的批次依賴。

目前推論輸出應該仍然一致，依據是：target 用 batch-invariant 運算做 greedy 驗證，而且 width 4、6、8 的結果 144/144 相符。但混合 batch 在確定性模式下還沒測過。

**回滾條件**
- 任何依提示比對的輸出不符。
- 在 capture 之後才 fallback 或重新配置。
- 計畫放行了未量測的後端組合。
- 增益落在噪音範圍內。

**可以推翻這個建議的測試**
在 C8 讓 24 個 greedy holdout 請求和三類請求同批執行：sampled 請求、含被排除 ID 的請求（強制切到 full head）、grammar 請求。兩種到達順序各跑一次。只要有任何一個 greedy 回覆和 full-head 確定性參考不同，就應該維持排除。
