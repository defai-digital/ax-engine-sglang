我先只讀你列出的三份基準程式與 README 裡的前綴快取、追蹤與 GDN 段落，再依現有啟動與驗證方式審查這個 Python／Rust 對照設計。

1. 靜默退回 Python。無 Cargo 時預設是 Python TreeCore；`SGLANG_RUST_BUILD_MODE=never` 仍先載隨附模組。每次就緒後，日誌須為指定的 `UnifiedTreeCore` 或 `RustUnifiedTreeCore`，否則該次作廢。

2. 吞吐混有三種機制。`spec_verify_ct` 只記 AX 候選樹的接受長度；radix 另記逐請求 cached tokens；GDN 狀態只在間隔 256 的檢查點可復用，邊界外仍可能重算，`extra_buffer` 只改佈局。快取開啟後輸出不可重現，全等或接受變長都會把速度解錯，8 槽也可能被裁小。現有腳本關閉 radix，並用受測 prompt 暖機、整表重送。共用前綴須對齊 256 的倍數，槽位非 8 即廢。

3. 順序與計時。樹路徑留有首次 graph capture；批次耗時寫入每一列；首塊超過 1 token 時，串流 TTFT 是首塊時間。單向比較混入編譯與機器差。每台皆以新行程跑 AB 與 BA。吞吐看牆鐘，延遲看串流並報首塊長度。Triton、float32、溫度 0、chunk 與樹節點數鎖死。要求 flags 全同的比較程式此處不適用。

矩陣：兩台 Thor × AB／BA × 無共用或對齊長前綴 × 輸出 8 與 128 × C1 與 C8，共 32 次獨立啟動。命中組先不計時寫入共用前綴，再送唯一後綴。對照組等長且不重疊，只跑一輪。

判準：類別正確、槽位仍為 8、對照 cached tokens 近 0、命中組接近共用長度且檢查點命中。接受長度蓋不住 tok/s，跨後端差距大於同後端兩順序的落差，兩台同向，才改 Rust 預設。全等可放棄；大量分歧則留 Python。
