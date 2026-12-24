# analysis：測試集評估與信賴區間

讀取 Colab 產生的預測檔，在本機重算 mAP 並估計 95% 信賴區間。比對規則與 AP 計算直接呼叫 YOLOv7 官方 `utils/metrics.py`，點估計與 notebook 的 `test.py` 數字一致。

| 腳本 | 做什麼 | 輸出 |
|---|---|---|
| `build_test_gt.py` | 合併原始四類標註與人工複核的新三類答案，產生測試集答案 | `test_gt/gt.json` |
| `eval_bootstrap.py` | 每組實驗的 mAP 與各類別 AP；同一 seed 內 E1−E0、E2v3−E1、E2v3−E0 的配對差值。以影像為單位重抽 1000 次；另算跨 seed 平均的差值，分「只重抽影像」與「同時重抽 seed」兩種區間。可設 `BOOTSTRAP_WORKERS` 平行計算 | `results/bootstrap_ci.json` |
| `prepare_coco_vehicle.py` | 從 COCO val2017 挑出含車的影像作為車的補充測試集，並以 dHash 排除與原資料集重複的照片 | `coco_vehicle/` |
| `eval_coco_vehicle.py` | 在補充測試集上只評估 vehicle | `results/coco_vehicle_ci.json` |
| `eval_part2_per_class.py` | 四類階段（期末報告 Part 2）的 auto_only、auto_manual、auto_simfix 各類 AP 與配對差值 | `results/part2_per_class.json` |
| `plot_correction_value.py` | 作品集主圖：各類別的自動標註標對率 vs 人工修正後的 AP 變化 | `../figures/correction_value.png` |

`results/` 內是目前的結果，可直接查看。

## 執行

需要 Python 3.10 以上、`numpy`、`opencv-python`，以及 YOLOv7 官方程式碼（commit a207844）。

資料不在 repo 內，預設放在本資料夾：

```
analysis/
  dataset/            Ultralytics 版 African Wildlife（images/、labels/ 的 train、val、test）
  preds/<組別>_s<seed>/labels/   test.py --save-txt --save-conf 的輸出（640 輸入）
  preds_part2/<組別>/labels/      四類模型的同一種輸出（需加 --no-trace）
  test_gt/            build_test_gt.py 產生
  yolov7/             YOLOv7 官方程式碼
```

位置不同時用環境變數指定：

```powershell
$env:WILDLIFE_DATA = "D:\wildlife-data"
$env:YOLOV7_DIR = "D:\yolov7"
python eval_bootstrap.py
```

`preds/` 底下的組別與 seed 會自動偵測，新增 seed 不用改程式。
