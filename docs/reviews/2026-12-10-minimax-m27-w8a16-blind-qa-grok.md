| Case | A material issues | B material issues | Verdict | Evidence |
|---|---|---|---|---|
| explanation | 無 | 無 | Tie | 兩者都說明索引用排序結構加速查詢、插入時要額外維護索引，並以 `users.email` 舉例，程度適合初學者。 |
| trace | 無 | 無 | Tie | 失敗各 2 秒、失敗後分別等 3 與 6 秒、第三次 1 秒：三次皆為 [0, 2]、[5, 7]、[13, 14]。 |
| grounding | 把備註的 “finished” 寫成 “completed successfully”，並把 “will test” 寫成 “is scheduled” | 無 | B | 兩者都是三句，且都未斷定未測試的 attachments 狀態。A 多加了備註沒有的成功與已排程。B 的 “recovered” 與 “will” 仍貼著原句。 |
| instructions | 無 | 無 | Tie | 兩者都把週三 14:00 改到週四 10:30、保留同一會議連結、要求回報衝突，且都沒有編造改期原因。 |
| tradeoff | 無 | 答案空白且未正常結束 | A | 題目要求比較固定到期與寫入時失效，並各給一個失敗模式。A 分別說明 TTL 期間的舊 email，以及失效未涵蓋所有快取層。B 沒有作答。 |
| traditional-chinese | 無 | 主體是簡體中文，不符合「請用繁體中文」 | A | 兩者都用數字說明 lost update，並解釋樂觀鎖。A 全程繁體。B 大量使用「读取、写回、业务、并发、乐观锁」等簡體。 |

重大事實問題：grounding 的 A 把僅寫 “finished at 03:42” 的週日備份說成成功完成。trace 的時間經核對無誤。其餘技術說明沒有重大事實錯誤。

票數：A 2、B 1、Tie 3、Both fail 0。
