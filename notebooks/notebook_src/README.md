# notebook_src：產生 wildlife_yolov7_colab_v10.ipynb 的原始檔

不要直接手改 `wildlife_yolov7_colab_v10.ipynb`：改這裡的檔案，再重新產生。

| 檔案 | 用途 |
|---|---|
| `v10_cells.py` | 第 14 節（v10）所有格的內容 |
| `build_v10.py` | 以 `wildlife_yolov7_colab_updated1_ext_output2.ipynb`（第 0～13 節）為底，清掉輸出、改第 7 節與 13-3 的匯出格、接上第 14 節；每次產生都會在 `notebook_versions/` 另存一份帶時間的副本，並寫進 `CHANGELOG.md` |
| `mock_v10.py` | 不需要 GPU 的模擬測試：用本機的 `ext_raw.json`、`ext_coco` 等真實資料，跑第 14 節的匯入、資料集建立、去重複、資料檢查、接續訓練分支、匯出開關 |

產生與測試（在 `notebooks/` 資料夾執行）：

```
python notebook_src/build_v10.py wildlife_yolov7_colab_updated1_ext_output2.ipynb notebook_src/v10_cells.py wildlife_yolov7_colab_v10.ipynb "這一版改了什麼"
python notebook_src/mock_v10.py
```

`mock_v10.py` 會讀專案裡的 `data/ext_raw.json`、`data/ext_coco/`、`review/review_package_ext/review_list.csv`。
