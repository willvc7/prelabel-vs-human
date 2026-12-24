# COCO 擴增資料中的鴕鳥框

COCO 2017 沒有鴕鳥類別，會把鴕鳥標成 `bird`。本專案的規則是「鴕鳥不算鳥」（原資料集唯一的鴕鳥 `4 (5).jpg` 的 bird 框也刪除），所以 E2（資料夾名稱 `E2v3`）在加入 COCO 擴增資料時刪除這些框。

- `coco_ostrich_boxes.csv`：逐框判斷結果。`line` 是標註檔（`data/ext_coco/labels/`）的行號，從 0 起算；`label_line` 是該行原文；`delete = yes` 的框會被刪除。
  - `ostrich`：43 個，確定是鴕鳥。
  - `ostrich_likely`：2 個，太小看不清，但同一張照片裡有鴕鳥、外型相近，也刪除。
  - `not_ostrich`：2 個，看起來像但不是（冠鶴、禿鷲），保留。
- `coco_ostrich_boxes.jpg`：上面每個框的放大圖，供人工複核。
- 檢查範圍：ext_coco 去除重複後的 338 個 bird 框全部放大目視（Claude 初審，2026-12-17）。
- notebook 的 `COCO_OSTRICH`（14-0）就是這份清單的 `delete = yes`；`notebooks/notebook_src/mock_v10.py` 會檢查兩者一致。
- 刪完沒有任何框的 17 張（只有長頸鹿和鴕鳥）不加入訓練，COCO 擴增從 281 張變成 264 張。
