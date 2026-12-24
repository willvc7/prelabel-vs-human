---
license: gpl-3.0
library_name: onnx
pipeline_tag: object-detection
tags:
  - yolov7
  - onnx
  - wildlife
  - onnxruntime-web
---

# Prelabel vs. Human（網頁版 ONNX）

YOLOv7 在 African Wildlife 資料集（加上 person、bird、vehicle，共七類）上訓練的模型，轉成可在瀏覽器以 ONNX Runtime Web（WebGPU／WASM）執行的格式。供 GitHub Pages 上的示範頁載入。專案：https://github.com/willvc7/prelabel-vs-human

| 檔案 | 訓練標註 |
|---|---|
| `wildlife_E2v3_s0_640_web.onnx` | 新三類人工修正，加 COCO 擴增影像 |
| `wildlife_E0_s0_640_web.onnx` | 新三類只用 COCO 自動標註（對照組） |

- 輸入：`images`，`[1, 3, 640, 640]`，RGB，0–1，letterbox 灰邊 114。
- 輸出：`[1, 25200, 12]`，每列為 cx、cy、w、h（輸入像素）、objectness、7 個類別分數；尚未做 NMS。
- 類別順序：buffalo、elephant、rhino、zebra、person、bird、vehicle。
- 轉換：Detect head 的 `ScatterND` 改寫為 `Slice`＋`Concat`（WebGPU 相容），權重以 fp16 儲存、載入時轉回 fp32 計算。

訓練程式碼為 YOLOv7 官方實作（GPL-3.0）。訓練資料 African Wildlife Dataset 為 CC BY 4.0。課程專題，僅供示範，不適合實際生態調查。
