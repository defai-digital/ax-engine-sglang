**判定：保留 32 節點預設；固定 16 節點僅進入私人 A/B。** 現有 17 個 prefill graphs、1,024-token chunk 的完整等價證據屬於固定 32；先前固定 16 的頁面、chunk 與題集不同，不能外推。擬議門檻**尚不足**，需補下列三點。

1. **完整回覆等價：** `bench_thor_answers.py` 的 strict count 可能掩蓋不同文字或答案互換。四對啟動中，72 題及 88 題兩種提交模式都應逐題比較完整 token IDs、長度與 EOS，對象是各自同協定 C1 及同設定重啟；正確數與 strict 數另報。使用 `bench_tendem.py --require-exact`，數值題另取序列參照。跨 16/32 與 AR 的差異如實列出；報告已顯示 tree 並非 AR 的 exact replacement，不得把可重複或同分稱為 parity。

2. **效能門檻需逐對成立：** C8 streaming `tok_s` 必須在四對各自提升至少 2%，不可只看成對差異池化後的平均；C8 p95 TTFT 的「不變」應先訂出基於同設定重啟噪聲的界限。同步揭露 C1/C4、C8 fixed、`tokens_per_verify`，以及 88 題自然 EOS 完整回覆的 requests/min、tok/s 與 TTFT 取捨。

3. **寬度與周轉驗證：** `ax_btree.py` 的 N 包含 anchor；16/32 是**每請求驗證節點數**，16-position draft block 並未改變。每次啟動確認 resolved nodes、無 B5 切換及 36,864 KV positions。`check_thor_capacity.py --require-exact` 須達 4/4 full bursts、零 retraction、serial isolation、recovery 與離開時零占用。
