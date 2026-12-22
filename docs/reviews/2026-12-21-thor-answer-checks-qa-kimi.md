**決策：通過。** 僅靜態審閱，未發現具體正確性缺陷、誤導文件或重要缺測。

舊 scored 收據的限制已明確呈現：`benchmarks/sglang/compare_thor_answers.py:114-116` 在缺少答案鍵摘要時回報 `answer_key_verified: false`；`benchmarks/sglang/README.md:435-441` 說明此時僅比較已記錄分數，解讀前必須核對原始輸入。兩份新收據的答案鍵不同則會拒絕比較。

指定風險均有對應防護與測試：逐題得失分不會被總分抵銷、verification 次數逐題比較、normal／omitted stop 分開檢查、`--reverse` 依模式配對、AR control 禁用次數要求，以及題目順序或內容錯位時以狀態 2 失敗。
