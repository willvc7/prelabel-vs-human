# 計畫書 v10：針對車、鳥、鴕鳥的改善（依老師對 v9 的回饋）

> 狀態：草案（2026-12-15）。決定：車的樣本不足**以擴增資料集處理，不做 Copy-Paste**；鴕鳥只刪除那一個錯誤的框。

## 1. 現況盤點（v9 的數字與本機檢查結果）

| 項目 | 數字／事實 | 來源 |
|---|---|---|
| vehicle | 訓練照片 15 張（val 9、test 5 張／8 框）；test mAP50-95 0.00，R = 0 | `..._ext_output2.ipynb` 13-1、13-6 |
| bird | 訓練照片 61 張；test 36 框，mAP50-95 0.18，P 0.67／R 0.33；框中位數約占圖邊 5% | 同上、v9 第 35 頁 |
| 新三類的訓練標註 | 全是 COCO 自動標註（conf ≥ 0.25），**沒有人工修正**；train+val 共 191 張、477 框 | 13-2 |
| test 的鳥 | 36 個框全部是白鷺等小鳥，**test 裡沒有鴕鳥** | 本機 `review/ext_test_answers/` |
| 全資料集的鴕鳥 | **只有 1 張**：`4 (5).jpg`（Kaggle 原檔 `zebra/005.jpg`，train），被 COCO 自動標成 bird（conf 0.91）。val、test 都沒有鴕鳥 | 2026-12-15 逐張目視 `data/african_wildlife_kaggle/`（原 `archive/`）共 1504 張縮圖 |
| YOLOv7 的 Copy-Paste | 內建的 `copy_paste`、`paste_in` 只對多邊形標註有效，我們的矩形框標註不會被貼；`hyp.scratch.custom.yaml` 中兩者都是 0.0 | 附錄 A（含 Colab 實測） |
| 訓練穩定度 | v9 的 5 組訓練有 4 組在中途崩潰（lr0 0.01）；單次分數差距不能當證據 | memory：yolov7-training-collapse |

## 2. 處理方式與理由

| 老師的回饋 | 我們的做法 | 理由 |
|---|---|---|
| 車：樣本不足，可用 Copy-Paste | **改用擴增資料集**，不做 Copy-Paste | Copy-Paste 只能把現有 15 張照片裡的車換位置貼，車的種類不會變多；擴增資料集能帶進新的車型、角度與光線，也就是老師說的「更 general 的作法」。YOLOv7 內建的 Copy-Paste 對矩形框標註無效（附錄 A），自己實作的成本也較高 |
| 鳥：標註品質影響大 | 人工修正新三類的訓練標註（E1），並擴增含鳥的照片（E2） | v9 新三類的訓練標註完全沒有人工修正 |
| 鴕鳥：先檢查是否已被標成鳥 | 已檢查：全資料集只有 1 張，被標成 bird；修正標註時**刪除這個框**，不另設類別 | 1 張訓練圖、0 張測試圖，無法學也無法評估 |
| 通用：擴充原始資料集 | 從 COCO 2017 挑出同時有非洲動物和車／鳥的照片加進 train（E2） | 見第 4 節第 2 步 |

## 3. 實驗設計

原則：**一次只改一件事**，才看得出每個做法的貢獻。所有組別改用 lr0 0.005（Part 3 的結果，可避開崩潰），每組至少跑 2 個 seed，報告平均值與範圍。

| 組別 | 新三類訓練標註 | 擴增資料（COCO） | 對應老師的建議 |
|---|---|---|---|
| E0 `ext_auto_lr005` | COCO 自動 | – | 基準重跑（v9 那次訓練崩過） |
| E1 `ext_manual` | **人工修正**（含刪除鴕鳥框） | – | 鳥：標註品質；鴕鳥：移除錯誤標註 |
| E2 `ext_aug` | 人工修正 | **有** | 車：樣本不足；通用：擴充資料集 |

評估：
- **主測試集**：現有 216 張 test（原四類 + 54 張已複核的新三類答案），所有組別相同，可和 v9 比較。
- **車的補充測試集**（尚未建立）：COCO val2017 用同樣條件挑出的照片，只用來看 vehicle，不和主測試集混算。
- 指標：各類 AP50、AP50-95、**Recall**（v9 的問題是漏抓）；原四類的 AP 是否沒有下降。

## 4. 執行步驟

### 第 1 步：修正新三類的訓練標註（鳥：標註品質）→ E1
- 程式：[wildlife_yolov7_colab_v10.ipynb](../../notebooks/wildlife_yolov7_colab_v10.ipynb) 第 14 節（14-2 匯出、14-3 匯入）。2026-12-15 用本機資料模擬跑過匯出、匯入與 E0～E2 資料集建立，尚未在 Colab 實跑。
- **候選框門檻**（2026-12-16 修正）：person、vehicle 只放信心度 ≥ 0.25；bird 另外放 0.10～0.25。第一版審查包三類都放了 0.10～0.25，抽查 48 個低信心 person 框，多半是草叢、象皮、犀牛頭；低信心 bird 框則大多是真的鳥（牛椋鳥、鵜鶘群、白鷺）。
- 審查包（用 2026-12-16 Colab 實際匯出的版本重產）：`review/review_package_v10_clean/`（zip 已歸檔到 `_archive/duplicates/`），239 張、573 個候選框（person 296、vehicle 36、bird 145 + 低信心 96）。`1_candidates` 191 張、`2_lowconf` 18 張、`3_spot_check` 30 張；每人約 80 張。第一版（274 張）作廢，已歸檔到 `_archive/voided/`。
- 另外從**沒有候選框**的水牛、犀牛圖隨機抽 30 張，掃一遍漏掉的小鳥（v9 中犀牛身上 5 隻鳥全漏）。
- 規則和 test 答案相同：框錯的刪除、重複框刪除、漏標的補上、遠方極小無法辨識的可不標。
- **鴕鳥**：`4 (5).jpg` 的 bird 框直接刪除。
- **人工修正結果（2026-12-16，Roboflow 匯出 `r1216.v1i.yolov7pytorch.zip`）**：239 張全部對上、無缺漏。新三類候選框：bird 保留 217、刪 24、補 56；person 保留 275、刪 17、補 19、改成 bird 4；vehicle 保留 32、刪 4。鴕鳥框已刪。逐框目視了所有刪除與新增的框，沒有發現刪錯或補錯；`3_spot_check` 30 張沒有補任何框。Roboflow 前處理（自動轉向、縮放成 512×512）不影響：239 張都沒有 EXIF 轉向，YOLO 座標是比例。
- **鳥群圖排除**：`2 (322)`、`4 (61)`（train）、`3 (75)`（val）是鳥群，組員判斷無法逐隻標註，E1、E2 整張不使用（notebook `V10_EXCLUDE`）。E0 仍保留這 3 張（和 v9 相同），所以 E0 與 E1 的 train/val 差 3 張，報告要註明。
- 可用 AI 初審 + 人工複核加速，但報告要照實寫成「AI 初審 + 人工複核」。
- 匯入：沿用 13-4 的匯入程式，把對象從 test 改成 train/val。

### 第 2 步：擴增資料集（COCO 2017）→ E2
- 程式：[colab_ext_coco_cell.py](../../colab_cells/colab_ext_coco_cell.py)，貼進全新的 Colab 筆記本執行，結果存到 Drive 的 `wildlife_yolov7/ext_coco/`。
- 挑圖規則：COCO 2017 **train** 中，至少有一隻大象、斑馬或長頸鹿，而且有 car／truck（車組）或 bird（鳥組）的照片；排除含 bus、cow 的圖（容易和 vehicle、buffalo 混淆）與含群體框（iscrowd）的圖。每組最多 150 張。
- 類別轉換：elephant → elephant、zebra → zebra、person → person、bird → bird、car／truck → vehicle；giraffe 等其他類別不標（當背景）。
- **為什麼選 COCO**：COCO 的 80 類在每張圖都是全部標完的（文獻指出仍有少量漏標），挑出的照片不需要再人工標註。Open Images 只標「確認存在的類別」，照片裡的人或車可能沒框，加進訓練會變成錯誤的負樣本。專門的遊獵車資料集目前找不到公開版本。
- 只加進 train；val、test 不動。
- 授權：COCO 標註為 CC BY 4.0，照片依各自的 Flickr 授權，`list.csv` 記錄每張的授權。
- **已完成（2026-12-15）**：Drive `wildlife_yolov7/ext_coco/`，本機副本 `data/ext_coco/`。共 294 張（車組 150、鳥組 150，重疊 6 張）；框數：vehicle 317（151 張，v9 只有 15 張）、bird 355（151 張）、person 447、elephant 244、zebra 208。標註格式檢查無誤（無空檔、無越界、無壞圖）。
  - 特性：105 張只有長頸鹿、沒有大象或斑馬（長頸鹿不標，當背景）；bird 框有 114 個小於圖邊 3%（COCO 連極小的鳥也標）；照片授權多為 CC BY-NC 系列，課堂用途可用，簡報要註明來源。

### 第 3 步：訓練與評估
- 3 組 × 2 seed × 約 45 分鐘 ≈ 4.5 小時 Colab GPU（估計值，E2 資料較多會更久）。可先用 1 個 seed 跑完 3 組，再對差距最大的組別補第 2 個 seed。
- 每組訓練後先看 `results.png` 有沒有崩潰，再看分數。
- **seed**：YOLOv7 的 `train.py` 第 62 行固定寫 `init_seeds(2 + rank)`，沒有 `--seed` 參數；要跑不同 seed，需在 notebook 裡改這一行（例如改讀環境變數）。
- notebook 另存為 `..._v10.ipynb`，`RUN_TAG` 加上組別與 seed，不覆蓋 v9 的結果。
- E2 要把 `ext_coco/` 併入 train：檔名開頭是 `coco_`，不能用檔名判斷資料夾（`tag`），併入時要另外處理。

### 第 3 步的結果（seed 0，2026-12-16，`notebooks/runs/wildlife_yolov7_colab_v10_output1216.ipynb`）
- 三組都沒有中途崩潰（E0 最大下滑 0.075、E1 0.13、E2 0.031）。E1 到第 30 輪仍在上升。
- **E2 的 `best.pt` 寫入 Drive 時損壞**，14-5 無法評估 E2；`last.pt` 正常。改成三組都用 `last.pt` 評估（notebook `V10_CKPT`）。也比較公平：E0 的 val 答案是自動標註、E1／E2 是人工修正，用 val 挑 best.pt 的基準不同。
- 用 best.pt 的 test mAP50-95（E2 待補）：

  | 組別 | 原四類平均 | person | bird | vehicle | bird R | vehicle R |
  |---|---|---|---|---|---|---|
  | v9 ext_auto（lr0 0.01，崩潰過） | 0.773 | 0.281 | 0.183 | 0.001 | 0.313 | 0.000 |
  | E0 | 0.812 | 0.432 | 0.394 | 0.308 | 0.500 | 0.299 |
  | E1 | 0.797 | 0.355 | 0.366 | 0.066 | 0.444 | 0.000 |

- 解讀限制：只有 1 個 seed；test 的車只有 8 個框（vehicle 0.308 vs 0.066 約是「抓到 2～3 台」vs「0 台」）。E1 低於 E0 還不能當結論。可能原因（尚未驗證）：test 的新三類答案是由 COCO ≥ 0.25 候選框人工確認而來，框的畫法和 E0 的訓練標註（同一批候選框）最接近。
- val（同一份人工修正答案）上 E2 明顯高於 E1：val mAP@0.5 0.909 vs 0.717；bird 0.78 vs 0.26、vehicle 0.73 vs 0.28。

### 改用 last.pt 評估後（seed 0，2026-12-16）與資料外洩

| 組別 | 原四類平均 | person | bird | vehicle | bird R | vehicle R |
|---|---|---|---|---|---|---|
| E0 | 0.808 | 0.426 | 0.403 | 0.268 | 0.500 | 0.230 |
| E1 | 0.797 | 0.355 | 0.366 | 0.066 | 0.444 | 0.000 |
| E2（**含外洩，作廢**） | 0.811 | 0.663 | 0.676 | 0.516 | 0.806 | 0.875 |

- **E2 有資料外洩**：ext_coco 的 294 張 COCO 照片中，有 13 張和 African Wildlife 原資料集的照片完全相同（差異雜湊距離 0；其餘照片最近的距離都 ≥ 70，是不同照片）。其中 `coco_000000038513` = test 的 `4 (90).jpg`（1 台車、2 個人，COCO 標註和我們的 test 答案幾乎相同），test 的車只有 8 台，所以 vehicle 分數被灌水；另有 `coco_000000001777` = 鴕鳥圖 `4 (5).jpg`（COCO 把鴕鳥標成 bird）、`coco_000000003668` = val 的 `2 (11).jpg`，其餘多在 train。
- 修正：notebook 的 E2 自動排除和原資料集重複的 COCO 照片（`coco_duplicates()`），改存到新資料夾 `…_v10_E2nd_…` 重訓；舊的 `…_v10_E2_…` 不再使用。
- 報告要寫：「African Wildlife 資料集本身收錄了部分 COCO 照片，擴增前已用影像雜湊去除重複」。

### 全面檢查（2026-12-16，發現 E2 外洩之後）

| 項目 | 結果 |
|---|---|
| COCO 擴增 vs 原資料集（含左右翻轉、裁切 80%） | 只有那 13 張重複；其餘最近距離 ≥ 70，目視是不同照片 |
| 原資料集內的重複 | 1504 張中有 67 組重複，其中 25 組**不是位元相同**（同一張照片、不同解析度，例如 1920×1236 vs 280×180）。第 2 節的 md5 去重複抓不到。是否橫跨 train／test 要在 Colab 用 14-3b 檢查；若有，**所有組別（含 v7、v9）**的分數都偏高 |
| test 新三類答案 | 已人工確認的 54 張：低信心候選框中沒被答案涵蓋的 bird 4 個，目視都是石頭，答案正確。未確認的 162 張要在 Colab 用 14-3b 的 C 檢查 |
| 第 14 節程式 | 逐行重讀；新增：接續訓練前確認 last.pt 讀得到，損壞就從頭訓練（模擬三種情況皆正確） |

**Colab 14-3b 結果（2026-12-17）**

| 項目 | 結果 |
|---|---|
| A 原資料集內的重複 | 22 組，全部在同一個 split 內；test 與 train／val 之間沒有重複 → v7、v9、v10 的分數都沒有這類外洩 |
| B COCO vs 原資料集 | 13 張，與本機的結果一致（含 test `4 (90)`、鴕鳥 `4 (5)`）；E2nd 自動排除 |
| C 未確認的 test 162 張 | 7 個 bird 候選框（信心度 0.12～0.25），用原圖放大目視：`2 (175)`、`2 (326)`、`4 (153)` 是石頭，`4 (105)` 是斑馬腿，`4 (136)` 是樹幹；`3 (54)`（天空中約 8 px 的小點）、`3 (120)`（圖邊緣、失焦的白色物體）無法辨認是不是鳥。**不加入 test 答案**，test 答案維持不變 |

### E2nd 結果（seed 0，2026-12-17，`notebooks/runs/wildlife_yolov7_colab_v10_output1217.ipynb`）

E2nd：E1 的人工修正 ＋ COCO 擴增 281 張（294 張扣掉 13 張重複，只加進 train）。新增的框：person 429、bird 338、vehicle 308（原資料集 train＋val 修正後只有 person 294、bird 197、vehicle 32）。訓練 0.84 小時，沒有崩潰（最大下滑 0.06）。

test mAP50-95（last.pt）：

| 組別 | 原四類平均 | person | bird | vehicle | bird R | vehicle R |
|---|---|---|---|---|---|---|
| v9 ext_auto（lr0 0.01，崩潰過，僅供參考） | 0.773 | 0.281 | 0.183 | 0.001 | 0.313 | 0.000 |
| E0 基準 | 0.808 | 0.426 | 0.403 | 0.268 | 0.500 | 0.230 |
| E1 人工修正 | 0.797 | 0.355 | 0.366 | 0.066 | 0.444 | 0.000 |
| **E2nd 人工修正＋COCO** | **0.811** | **0.715** | **0.642** | **0.368** | **0.694** | **0.750** |

- E2nd vs E0：person +0.29、bird +0.24、vehicle +0.10，vehicle recall 0.23 → 0.75；原四類不變（0.808 → 0.811），擴增沒有傷到原本的動物。
- 和作廢的 E2（含外洩）比：vehicle 0.516 → 0.368、vehicle R 0.875 → 0.750，符合「外洩的 `4 (90)` 灌高車的分數」的判斷；person、bird 變動不大。
- E1 沒有比 E0 好，所以 E2nd 的進步主要來自 COCO 擴增，不是標註修正。
- 限制：只有 1 個 seed；test 的車只有 8 個框（recall 0.75 = 抓到 6 台），vehicle +0.10 的差距不穩。
- **之後發現（2026-12-17）：E2nd 的 COCO 擴增資料裡有鴕鳥被標成 bird**，和「鴕鳥不算鳥」的處理不一致，改用 E2v3 重訓（見下一節）。E2nd 的分數只留作紀錄，報告用 E2v3。

### COCO 擴增資料中的鴕鳥 → E2v3（2026-12-17）

- 原資料集（1504 張）只有 1 隻鴕鳥，這點不變。但後來加入的 COCO 擴增照片當時**沒有用同樣的標準檢查**：COCO 沒有鴕鳥類別，把鴕鳥標成 bird。
- 逐框目視 ext_coco 去重複後的全部 338 個 bird 框：**45 個是鴕鳥，在 32 張照片**（43 個確定、2 個太小但同圖有鴕鳥）。清單與放大圖：`review/coco_ostrich_check/`。
- 使用者決定：刪除這些框，重訓 E2，資料夾 `…_v10_E2v3_…`。刪完沒有任何框的 17 張（只有長頸鹿和鴕鳥）不加入，COCO 擴增從 281 張變成 264 張；COCO 新增的 bird 框從 338 變成 293。
- 舊資料夾保留不用：`…_v10_E2_…`（含 test 重複照片，作廢）、`…_v10_E2nd_…`（含 COCO 鴕鳥）。
- 同一次 notebook 修改（`notebook_versions/CHANGELOG.md` 2026-12-17 11:03、11:14）：
  - 可調設定與三個重做開關（`REDO_REVIEW_4CLS`、`REDO_TEST_REVIEW`、`REDO_V10_REVIEW`）集中到第 0 節。
  - 資料集：Drive 的 `african-wildlife/` 只有 Kaggle 原始版 `archive.zip`（沒有 train／val／test 分割，不能用），所以每次都從 Ultralytics 下載。改成下載後存一份到 Drive 的 `african-wildlife.zip`，之後固定用這份；並檢查張數是否為 1027／220／216。
  - notebook 裡的日期、「報告可用」等筆記移除；原第 12 節「報告建議」、13-7「報告時要註明的限制」移到 `report/docs/notebook_report_notes.md`。第 12 節因此空號，課程結束整理時再重新編號。
- 簡報與作品集用圖：`report/assets_v10/`（由 `report/make_v10_assets.py` 產生）。

### 第 4 步：簡報
- 期末簡報與講稿不放在本 repo。

## 5. 預估時間（估計值，尚未實測）

| 項目 | 人工 | Colab |
|---|---|---|
| 第 1 步修正 287 張 | 約 1.5～2 小時（三人分工各約 30～40 分鐘） | – |
| 第 2 步 COCO 挑圖與下載 | 看預覽圖約 10 分鐘 | 約 5～10 分鐘 |
| 第 3 步訓練 | – | 約 4.5 小時以上 |

## 6. 限制（先寫好，報告時用）
- 主測試集的車只有 5 張照片、8 個框，即使改善，AP 也只能參考。
- COCO 照片的場景（含亞洲街道上的大象、動物園）和非洲野外不完全相同。
- COCO 的標註雖然號稱全類別標完，仍有少量漏標。
- 鴕鳥只有 1 張，無法評估「鴕鳥被誤認成鳥」這件事；只做到移除錯誤標註。

## 附錄 A：如何驗證「YOLOv7 內建 Copy-Paste 對純框標註無效」

YOLOv7 論文（arXiv 2207.02696）沒有寫 copy_paste 的實作細節，依據是**程式碼**。

1. **讀原始碼**：`utils/datasets.py`（https://github.com/WongKinYiu/yolov7/blob/main/utils/datasets.py，行號為 2026-12-15 的 main 分支）
   - 第 481、490 行（`cache_labels`）：`segments = []`，只有 `if any([len(x) > 8 for x in l])`（多邊形）時才填入；一般 5 欄的框標註，`segments` 是空的。
   - 第 755 行：`copy_paste` 在 `load_mosaic` 裡被呼叫；第 894～897 行 `def copy_paste`：`n = len(segments)`、`if probability and n:` 才會貼，並用 `cv2.drawContours` 依多邊形畫 mask。
   - 第 590～598 行（`__getitem__`）：`paste_in` 透過 `load_samples` 取素材，取不到就 `break`。
   - 第 889 行：`load_samples` 呼叫 `sample_segments`；第 935～941 行 `def sample_segments`：同樣 `n = len(segments)`、`if probability and n:`，取出的是**依多邊形剪下的物件與 mask**（第 955 行 `drawContours`）。
   - 第 1161 行起 `def pastein`：只有 `len(sample_labels)` 不為 0 才貼，貼上時用 `sample_masks`。所以 `paste_in` 也不是「貼整塊矩形」。
   - 網路上「`paste_in` 直接用矩形框、整塊貼上，不需要多邊形」的說法和 main 分支的程式碼不符（2026-12-15 核對）。
2. **Colab 實測**：[colab_check_copy_paste.py](../../colab_cells/colab_check_copy_paste.py)。整格貼進**全新**的 Colab 筆記本第一格執行即可，不需要 GPU、Drive 或我們的資料集。它建兩份圖片相同、只有標註格式不同（矩形框／多邊形）的小資料集，直接呼叫 YOLOv7 官方的 `LoadImagesAndLabels`、`copy_paste`、`paste_in`，比較兩者有沒有被貼上新物件，最後自動印出結論。
   - **已實測（2026-12-15，`notebooks/runs/驗證Copy_Paste.ipynb`，YOLOv7 commit `a207844`）**：

     | 測試 | 矩形框標註 | 多邊形標註 |
     |---|---|---|
     | 讀到的多邊形 | 16 個物件中 0 個 | 16 個物件中 16 個 |
     | copy_paste（機率 1.0） | 2 → 2 個框 | 2 → 4 個框 |
     | paste_in（各抽 50 次平均） | 0 → 2.0、1 → 2.0 個框 | 0 → 2.0、1 → 9.7 個框 |

     結論：矩形框標註時兩者都沒有貼任何東西；同樣的物件改用多邊形標註，兩者才會作用。`hyp.scratch.custom.yaml` 中兩者都是 0.0，`hyp.scratch.p5.yaml` 的 `paste_in` 是 0.15。
3. **概念來源**：Copy-Paste 擴增出自 Ghiasi et al., *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*（CVPR 2021，arXiv 2012.07177）。它是為**實例分割**設計的，依物件的 mask 把物件剪下來貼，所以實作時需要輪廓資料。

## 重跑與備份（2026-12-17）

**Drive 清空後整份重跑需要的人工成果**（程式無法重建；本機備份都在 `human_labels/`）：

| 檔案 | 內容 | 本機備份 |
|---|---|---|
| `corrected_labels.zip` | Part 2 的 4 類人工修正（398 張） | 有（2026-12-17 從 Drive 下載） |
| `ext_test_answers.zip` | test 的新三類答案（AI 初審＋人工複核） | 有 |
| `v10_train_corrections.zip` | v10 的 train／val 新三類人工修正 | 有 |

其餘都能由 notebook 重建（資料集、自動標註、COCO 擴增 `colab_cells/colab_ext_coco_cell.py`）。已完成的匯出（第 7 節工作包、13-3 test 確認包、14-2 審查包）保留成有開關、預設不執行的格（`REDO_REVIEW_4CLS`、`REDO_TEST_REVIEW`、`REDO_V10_REVIEW`），只有上表的 zip 遺失、要重做人工標註時才打開；打開時輸出到帶時間的新資料夾，不覆蓋舊檔。

**備份機制**
- notebook 由 `notebooks/notebook_src/` 產生，每次產生都在 `notebooks/notebook_versions/` 另存一份帶時間的副本，`CHANGELOG.md` 記錄改了什麼。
- Colab 上 14-3b 的檢查結果、14-5 的評估結果，除了固定檔名的最新版，另存帶時間的副本到 Drive 的 `wildlife_yolov7/history/`。
- 訓練紀錄的資料夾名稱含組別與 seed，不會互相覆蓋；`last.pt` 損壞時舊紀錄改名為 `…_corrupt_時間` 保留，不刪除。
- 舊檔歸檔在 `_archive/`（只搬移不刪除），清單見 `_archive/MANIFEST.md`。

### E2v3 結果（seed 0，`notebooks/runs/wildlife_yolov7_colab_v10_output1217_E2v3.ipynb`）

- 14-4：COCO 重複 13 張排除；刪除 COCO 鴕鳥框 45 個（32 張），17 張刪完無框不加入；COCO 擴增 264 張，train 共 1019 + 264 = 1283 張。訓練 0.834 小時，沒有崩潰（best val mAP50 0.922、last 0.917）。
- 第 6、10 節：auto_only 等四組皆「已訓練完成，略過」，第 10 節分數與 output1217 完全相同（auto_only 的權重在 Drive 上已從版本紀錄還原成功）。

| 組別（test mAP50-95，last.pt） | 原四類 | person | bird | vehicle | bird R | vehicle R |
|---|---|---|---|---|---|---|
| v9 ext_auto | 0.773 | 0.281 | 0.183 | 0.001 | 0.313 | 0.000 |
| E0 | 0.808 | 0.426 | 0.403 | 0.268 | 0.500 | 0.230 |
| E1 | 0.797 | 0.355 | 0.366 | 0.066 | 0.444 | 0.000 |
| **E2（E2v3）** | **0.819** | **0.651** | **0.617** | **0.515** | **0.694** | **0.750** |
| E2nd（含 COCO 鴕鳥，只留作紀錄） | 0.811 | 0.715 | 0.642 | 0.368 | 0.694 | 0.750 |

- 解讀：E2 三個新類別都明顯高於 E0、E1，結論和 E2nd 相同：進步主要來自 COCO 擴增的框數。
- E2v3 和 E2nd 的差異（person −0.06、bird −0.03、vehicle +0.15）兩組 recall 完全一樣，只有 1 個 seed，test 的車只有 8 個框，屬於隨機波動範圍，不能解讀成「刪鴕鳥框讓車變好」。
- 2026-12-17 中午另有一次執行，因 Drive 上 auto_only 的 results.txt 異常，第 6 節從頭重訓 auto_only 並覆蓋權重（已中斷，權重已從 Drive 版本紀錄還原）。之後 notebook 加上保護：資料夾已有權重時不會從頭重訓（`notebook_versions/CHANGELOG.md` 12:52）。

### seed 1 訓練（`notebooks/runs/wildlife_yolov7_colab_v10_output1217_seed1.ipynb`，用 11:14 版 notebook；14-5 尚未執行）

- E0_s1（之前已訓練）：沒有崩潰（最大下滑 0.254，best val mAP50 0.686）。E1_s1：沒有崩潰（0.227，0.666）。
- E2v3_s1 曾在另一次 Colab 執行中跑到第 18 輪中斷。下一次執行時，Drive 上有 18 行的 results.txt、卻沒有可接續的 last.pt，程式從頭訓練 30 輪（0.880 小時），而 YOLOv7 把新紀錄接在舊的 results.txt 後面（48 行），跨兩次的落差被誤判成崩潰（0.644）。
  - 在 Colab 用檢查格確認：前 18 行是第 0～17 輪、後 30 行是完整的第 0～29 輪；只看後 30 行最大下滑 0.119，沒有崩潰。results.txt 已改成只留後 30 行，原檔備份為 Drive 上同資料夾的 `results_含中斷紀錄_20261217-121437.txt`。該資料夾的 `results.png` 仍是用 48 行畫的。
  - 權重是完整 30 輪的結果（從第 0 輪重新開始、`30 epochs completed`）。
  - notebook 修正（CHANGELOG 20:17）：從頭訓練前，若資料夾裡有上次沒跑完的紀錄，先改名為 `…_incomplete_時間` 保留。
- 下一步：用最新的 notebook 全部執行（訓練都會略過），由 14-5 算出 seed 0、1 的平均與範圍，再更新簡報的結果頁與解讀頁。
- 用 20:17 版全部執行時，E2v3_s1 判定已跑完後停下：Drive 上沒有 best.pt。訓練結束時連線中斷，權重可能沒寫進 Drive。修正（CHANGELOG 21:56）：改成檢查評估用的 V10_CKPT（last.pt）；它也不在時，舊資料夾改名為 …_noweights_時間 保留，從頭訓練。

### seed 0、1 評估結果（`notebooks/runs/wildlife_yolov7_colab_v10_output1217_seed01_eval.ipynb`，last.pt，test mAP50-95）

- E2v3_s1 重訓：Drive 上舊資料夾的 weights 是空的（best.pt、last.pt 都沒寫進 Drive），results.txt 仍是 48 行（之前修正成 30 行的結果沒留在 Drive 上）。程式把它改名為 `…_E2v3_lr005_s1_noweights_20261217-141450` 保留後從頭訓練 30 輪（0.847 小時），沒有崩潰（最大下滑 0.068，best val mAP50 0.897）。
- 六次訓練都沒有崩潰。seed 0 的分數和之前完全相同。

| 組別 | seed | animals4 | person | bird | vehicle | bird_R | vehicle_R |
|---|---|---|---|---|---|---|---|
| E0 | 0 | .808 | .426 | .403 | .268 | .500 | .230 |
| E0 | 1 | .784 | .291 | .343 | .008 | .426 | .000 |
| E1 | 0 | .797 | .355 | .366 | .066 | .444 | .000 |
| E1 | 1 | .793 | .350 | .322 | .001 | .361 | .000 |
| E2v3 | 0 | .819 | .651 | .617 | .515 | .694 | .750 |
| E2v3 | 1 | .816 | .608 | .637 | .526 | .750 | .750 |
| 初版（v9） | – | .773 | .281 | .183 | .001 | .313 | .000 |

平均（兩個 seed 的範圍）：

| 組別 | animals4 | person | bird | vehicle | bird_R | vehicle_R |
|---|---|---|---|---|---|---|
| E0 | .796 (.784～.808) | .358 (.291～.426) | .373 (.343～.403) | .138 (.008～.268) | .463 (.426～.500) | .115 (.000～.230) |
| E1 | .795 (.793～.797) | .352 (.350～.355) | .344 (.322～.366) | .033 (.001～.066) | .402 (.361～.444) | .000 |
| E2v3 | .817 (.816～.819) | .629 (.608～.651) | .627 (.617～.637) | .520 (.515～.526) | .722 (.694～.750) | .750 |

解讀：
- E2v3（加 COCO 擴增）在新三類明顯最好，兩個 seed 的範圍和 E0、E1 完全沒有重疊；動物四類也最高（差距小，約 +0.02）。
- E0 的 vehicle 在兩個 seed 間差很大（.268 vs .008），seed 0 的 .268 主要是運氣。seed 0 時 E0 車大幅領先 E1（.268 vs .066），seed 1 沒有重現（.008 vs .001，兩者都幾乎是 0）。
- E1（人工修正）和 E0 平均差不多：person 兩次一高一低、bird 兩次都是 E1 略低（−.02～−.04）、vehicle 兩者都很低。只有 2 個 seed，不能說人工修正讓分數變差，也看不出變好。對照 E2 加資料後大幅進步，推測新三類主要受限於訓練資料量，而不是標註品質（推論，未另外驗證）。
- 限制：只有 2 個 seed；test 的車只有 8 個框（recall .750 = 抓到 6 台）。

## 2026-12-24 更新：5 個 seed 的最終結果

- 三組各 seed 0–4 共 15 次訓練全部完成（E2v3 的 seed 3 後段與 seed 4 在 Kaggle），並在同一次 Kaggle 執行中評估：`results/results_v10_runs_20261223-132646.csv`。
- E0 seed 0、E1 seed 1 在 2026-12-22 接續訓練完成，上方 seed 0、1 的數字已由新的評估取代。
- 5 個 seed 的平均、信賴區間與解讀見 `README.md`「新三類」一節。
