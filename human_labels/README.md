# human_labels：人工成果（程式無法重建）

| 檔案 | 內容 | notebook 中的位置 | Drive 上的檔名 |
|---|---|---|---|
| `corrected_labels.zip` | Part 2 的 4 類人工修正（398 張，2026-11） | 第 8 節匯入 | `wildlife_yolov7/corrected_labels.zip` |
| `ext_test_answers.zip` | test 的新三類答案（2026-12-12 AI 初審、12-13 人工複核） | 13-4 匯入 | `wildlife_yolov7/ext_test_answers.zip` |
| `v10_train_corrections.zip` | v10 的 train／val 新三類人工修正（2026-12-16，Roboflow 匯出 r1216） | 14-3 匯入 | `wildlife_yolov7/v10_train_corrections.zip` |

Drive 清空後要整份重跑：把這三個檔放回 Drive 的 `wildlife_yolov7/`，或執行到該格時上傳。**這裡的檔案不要覆蓋**；有新版本時另存新檔名，再改 notebook 指向它。
