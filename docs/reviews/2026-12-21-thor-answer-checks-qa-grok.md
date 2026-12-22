**決定：通過。** 跨 run 的 exact／count／失分閘門、reverse 後仍依 mode 配對、AR 與舊收據的限制都接得上。

**重要缺測**

1. `test_thor_answers.py`（`test_unscored_and_legacy_comparisons`）
   觸發：兩份 `scored` 收據缺 `answer_key_sha256`（16/32 節點那對 84/88），再加 `--no-score-loss`。
   現況只斷言 `answer_key_verified is false`，沒打該旗標。有 recorded `lost` 應印報告且 status 1；無失分應 status 0。否則舊資料的失分閘門沒有回歸覆蓋。

2. `test_thor_answers.py`（`test_reversed_protocol_detects_lost_credit_at_unchanged_score`）
   觸發：總分不變、只 `gained`、沒有 `lost`（含只失 `strict` 或只失 `correct`）。
   現測同時有 lost 與 gained，無法證明 `--no-score-loss` 在純增益時為 0、在單邊格式失分時為 1。

README 已寫明舊收據只信場上的 `correct`/`strict`；status 0 不代表答案鍵已核對。請用原始 `items` 對過再讀那些分數。
