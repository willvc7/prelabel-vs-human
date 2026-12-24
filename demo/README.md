# 瀏覽器示範（GitHub Pages 用）

純靜態網頁：HTML/CSS/JS ＋ ONNX Runtime Web，不需要後端。分兩頁：

| 分頁 | 內容 |
|---|---|
| 即時偵測 | 上傳圖片用 E2v3 推論；可開「與 E0 對照」左右滑動比較兩個模型；「熱力圖」顯示 P3／P4／P5 三個偵測尺度各自在哪裡有反應 |
| 測試集評估 | 216 張測試圖、15 組實驗（E0／E1／E2v3 各 seed 0–4）的官方預測（640 輸入）。在瀏覽器內重算 mAP、各類別 AP、PR 曲線，並用 Web Worker 做 1000 次配對 bootstrap 求 95% 信賴區間；逐張檢視 TP／FP／FN |

## 本機執行

1. 準備網頁版模型，放到 `demo/model/`（或從 Hugging Face 下載）：

   ```powershell
   python tools/prepare_web_model.py E2v3_s0_640.onnx model/wildlife_E2v3_s0_640_web.onnx --check
   python tools/prepare_web_model.py E0_s0_640.onnx model/wildlife_E0_s0_640_web.onnx --check
   ```

   ONNX 由 YOLOv7 官方 `export.py --grid --img-size 640 640` 從 `last.pt` 匯出。

2. 產生評估資料（`eval/data.json` 與 `eval/images/`，已在 repo 內，換資料時才需要）：

   ```powershell
   python tools/build_eval_data.py ../../analysis .
   ```

3. 啟動伺服器並開 http://localhost:8000 （不能直接雙擊 `index.html`）：

   ```powershell
   python -m http.server 8000
   ```

網址參數：`?model=<網址>` 換主模型、`?ep=wasm` 強制使用 WASM、`#eval` 直接開評估頁。

## 檔案

| 檔案 | 說明 |
|---|---|
| `app.js` | 即時偵測：模型載入、推論、NMS、對照、熱力圖 |
| `eval.js` | 測試集評估頁：指標卡、長條圖、PR 曲線、圖片清單與單張檢視 |
| `metrics.js` | 配對規則與 AP 計算，逐行對應 YOLOv7 `test.py`／`utils/metrics.py` |
| `eval-worker.js` | 在背景執行 bootstrap，不卡住畫面 |
| `tools/prepare_web_model.py` | 把 YOLOv7 ONNX 轉成網頁版（見下） |
| `tools/build_eval_data.py` | 產生評估資料 |

## 指標與 Python 一致

`metrics.js` 重現 `analysis/eval_bootstrap.py` 的規則：每張圖、每個類別，預測依信心度由高到低取 IoU 最高的標註框，一個標註框只配對一次；AP 用 precision 包絡線做 101 點內插；mAP 為標註中出現類別的平均。15 組實驗的 mAP@.5:.95 與各類別 AP 和 Python 結果的差異在 1e-14 以內；唯一例外是 E2v3 seed 3 的斑馬（差 8e-6），因為有預測框信心度完全相同，兩邊的排序先後不同。Bootstrap 以「每張圖被抽中的次數」當權重，不必每次重新排序，1000 次配對重抽在瀏覽器約 1 秒。

## 網頁版模型做了什麼（`tools/prepare_web_model.py`）

| 處理 | 原因 |
|---|---|
| 把 Detect head 的 `ScatterND` 解碼改寫成 `Slice` ＋ `Concat` | ONNX Runtime Web 的 WebGPU 後端執行 `ScatterND` 會失敗，輸出全為 0（主控台出現 `Invalid ComputePipeline "ScatterND"`）。改寫後數學完全相同。 |
| 權重以 fp16 儲存，載入時轉回 fp32 計算 | 檔案從 147 MB 降到 74 MB，低於 GitHub 單檔 100 MB 上限；計算仍是 fp32。 |

若匯出的 ONNX 本來就沒有 `ScatterND`（取決於匯出方式），第一步會自動略過。

驗證（640 輸入）：在 40 張測試影像上與原始 fp32 模型比較，分數最大差異 0.004；信心度 0.3 以上的候選框，E2v3 有 729/730、E0 有 739/740 一致。

## 速度（640 輸入，本機 Intel Gen12 內顯筆電）

| 後端 | 單張推論 |
|---|---|
| WebGPU | 約 0.3–0.4 秒 |
| WASM（單執行緒） | 約 6–8.5 秒 |

- 調整門檻、切換熱力圖尺度、拖動對照分隔線時只重畫，不重跑模型。
- 模型下載顯示進度，並存進瀏覽器 Cache Storage；E0 模型在開啟對照時才下載。
- WebGPU 暖機時做健檢，輸出異常會自動改用 WASM。

## 部署到 GitHub Pages

模型放 Hugging Face（支援 CORS；GitHub Releases 不支援，GitHub Pages 也不提供 LFS 檔案）。

1. 在 https://huggingface.co/settings/tokens 建立一個 **Write** 權限的 token，然後登入：

   ```powershell
   pip install -U huggingface_hub
   hf auth login
   ```

2. 上傳兩個模型與說明（repo 不存在時會自動建立；`<帳號>` 換成你的 Hugging Face 使用者名稱）：

   ```powershell
   hf upload <帳號>/prelabel-vs-human model/wildlife_E2v3_s0_640_web.onnx wildlife_E2v3_s0_640_web.onnx
   hf upload <帳號>/prelabel-vs-human model/wildlife_E0_s0_640_web.onnx wildlife_E0_s0_640_web.onnx
   hf upload <帳號>/prelabel-vs-human tools/hf_model_card.md README.md
   ```

3. 把 `app.js` 的 `HF_REPO` 改成 `"<帳號>/prelabel-vs-human"`。正式站從 Hugging Face 讀模型，本機（localhost）仍讀 `demo/model/`。

## 資料授權

`eval/images/` 為 African Wildlife Dataset 的測試圖（Bianca Ferreira；Ultralytics 整理版），依 `eval/DATA_LICENSE.txt`（CC BY 4.0）轉載並縮圖。

## 已知限制

- 即時偵測與正式評估同為 640 輸入，但前處理與 NMS 不完全相同，單張結果可能和評估頁略有差異。即時偵測對四類動物做跨類別 NMS（同一隻只留分數最高的類別），人、鳥、車各自處理。
- 早期版本用 416 輸入，E2v3 會把低頭吃草的水牛認成大象（「鳥」範例圖）。改用 640 後，測試集 70 頭水牛中認成大象的由 6 頭降為 1 頭（E2v3 seed 0，信心度 0.3），並未完全消除。
- 測試集有少數漏標：15 個模型中至少 12 個都找到、但標註答案沒有的框共 6 個，人工檢視後 5 個是漏標的斑馬（例如 `4 (152)`），1 個是真的誤判（`3 (256)` 把獅子認成犀牛）。漏標會被算成 FP，使斑馬的 AP 略為低估；本專案沒有修改原始標註。
- 測試集只有 216 張，vehicle 只有 8 個框，信賴區間很寬。評估頁的區間只重抽測試圖，不含換 seed 重新訓練的變異；比較方法時請看 `../README.md` 的 5 個 seed 結果。
- GitHub Pages 沒有 cross-origin isolation，WASM 只能單執行緒。
