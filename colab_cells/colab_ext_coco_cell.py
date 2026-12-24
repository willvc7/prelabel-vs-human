# ===== v10 擴增資料集：從 COCO 2017 train 挑出「非洲動物＋車／鳥」的照片，轉成本專案 7 類 YOLO 格式 =====
# 用法：開一本全新的 Colab 筆記本，把這整格貼進第一格執行（不需要 GPU）。
#       會要求掛載 Google Drive，結果存到下面的 OUT_DIR。
# 流程：下載 COCO 標註（約 241 MB）→ 先印出符合條件的張數 → 下載這些照片（每張約 150 KB）
#       → 轉成 7 類 YOLO 標註 → 輸出清單 list.csv 與預覽圖 preview.jpg。
# 為什麼選 COCO：COCO 的 80 類在每張圖都是「全部標完」的，挑出來的照片中，人、鳥、車、大象、斑馬
#       都已經有人工框，不需要再自己標。Open Images 只標「確認存在的類別」，照片裡的人或車可能沒框，
#       加進訓練會變成錯誤的負樣本。
import os, json, zipfile, random, csv, urllib.request
from collections import defaultdict, Counter
from PIL import Image, ImageDraw

OUT_DIR = '/content/drive/MyDrive/課程資料/研究方法/野生動物 yolo7/wildlife_yolov7/ext_coco'
MAX_PER_SET = 150   # 每一組最多收幾張（車、鳥各自計算）；符合條件的不到這個數就全收
SEED = 42

from google.colab import drive
drive.mount('/content/drive')

# ---- 1. 下載並讀取 COCO 2017 train 的標註 ----
ANN_ZIP = '/content/annotations_trainval2017.zip'
if not os.path.exists(ANN_ZIP):
    print('下載 COCO 2017 標註（約 241 MB）…')
    urllib.request.urlretrieve('http://images.cocodataset.org/annotations/annotations_trainval2017.zip', ANN_ZIP)
with zipfile.ZipFile(ANN_ZIP) as z:
    coco = json.load(z.open('annotations/instances_train2017.json'))
cat = {c['id']: c['name'] for c in coco['categories']}
lic = {l['id']: l['name'] for l in coco['licenses']}
imgs = {im['id']: im for im in coco['images']}
anns = defaultdict(list)
for a in coco['annotations']:
    anns[a['image_id']].append(a)
names = {i: {cat[a['category_id']] for a in L} for i, L in anns.items()}
print(f'COCO 2017 train：{len(imgs)} 張圖、{len(coco["annotations"])} 個框')

# ---- 2. 挑圖規則 ----
EXT_NAMES = ['buffalo', 'elephant', 'rhino', 'zebra', 'person', 'bird', 'vehicle']   # 與 v9 的 7 類相同順序
MAP = {'elephant': 1, 'zebra': 3, 'person': 4, 'bird': 5, 'car': 6, 'truck': 6}      # COCO 類別 → 本專案類別
ANIMALS = {'elephant', 'zebra', 'giraffe'}   # 至少有一種非洲動物，場景才接近我們的資料集
VEHICLES = {'car', 'truck'}                  # 和 v9 的 vehicle 定義相同（car + truck）
SKIP = {'bus', 'cow'}   # 含這些的圖不收：bus 看起來像車卻不算 vehicle；cow 容易和 buffalo 混淆

def crowd_free(i):
    # COCO 的 iscrowd 框是「一群物件一個框」，和我們的標註方式不同；含這種框的圖不收
    return not any(a['iscrowd'] and cat[a['category_id']] in MAP for a in anns[i])

def ok(i):
    return bool(names[i] & ANIMALS) and not (names[i] & SKIP) and crowd_free(i)

cand = {'vehicle': sorted(i for i in anns if ok(i) and names[i] & VEHICLES),
        'bird':    sorted(i for i in anns if ok(i) and 'bird' in names[i])}

print('\n=== 符合條件的張數（還沒下載照片）===')
for k, L in cand.items():
    n_box = sum(1 for i in L for a in anns[i] if MAP.get(cat[a['category_id']]) == EXT_NAMES.index(k) and not a['iscrowd'])
    print(f'{k:8s}：{len(L)} 張圖、{n_box} 個{k}框（會收 {min(len(L), MAX_PER_SET)} 張）')
    if k == 'vehicle' and len(L) < 80:
        print('  ⚠️ 車的照片不到 80 張，把這段輸出貼回來討論要不要放寬條件')
print('（參考：v9 的 vehicle 訓練照片只有 15 張；bird 訓練照片 61 張）')

random.seed(SEED)
pick = {k: sorted(random.sample(L, min(len(L), MAX_PER_SET))) for k, L in cand.items()}
chosen = sorted(set(pick['vehicle']) | set(pick['bird']))
print(f'合計要下載 {len(chosen)} 張（車、鳥兩組重疊的只下載一次）')

# ---- 3. 下載照片並寫出 7 類 YOLO 標註 ----
os.makedirs(f'{OUT_DIR}/images', exist_ok=True); os.makedirs(f'{OUT_DIR}/labels', exist_ok=True)
open(f'{OUT_DIR}/classes.txt', 'w').write('\n'.join(EXT_NAMES) + '\n')
rows, fail = [], []
for n, i in enumerate(chosen, 1):
    im = imgs[i]; W, H = im['width'], im['height']
    fn = f'coco_{im["file_name"]}'          # 加 coco_ 前綴，和原資料集的檔名區分
    dst = f'{OUT_DIR}/images/{fn}'
    if not os.path.exists(dst):
        try: urllib.request.urlretrieve(im['coco_url'], dst)
        except Exception as e: fail.append((fn, str(e))); continue
    lines, cnt = [], Counter()
    for a in anns[i]:
        k = MAP.get(cat[a['category_id']])
        if k is None or a['iscrowd']: continue
        x, y, w, h = a['bbox']
        if w < 1 or h < 1: continue
        lines.append(f'{k} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}')
        cnt[EXT_NAMES[k]] += 1
    open(f'{OUT_DIR}/labels/{fn[:-4]}.txt', 'w').write('\n'.join(lines) + '\n')
    rows.append({'file': fn, 'coco_id': i,
                 'set': '+'.join(k for k in pick if i in pick[k]),
                 'license': lic.get(im['license'], ''), 'flickr_url': im.get('flickr_url', ''),
                 **{f'n_{c}': cnt[c] for c in ['vehicle', 'bird', 'person', 'elephant', 'zebra']}})
    if n % 50 == 0: print(f'  已處理 {n}/{len(chosen)}')
with open(f'{OUT_DIR}/list.csv', 'w', newline='', encoding='utf-8-sig') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

print(f'\n完成：{len(rows)} 張存到 {OUT_DIR}')
if fail: print(f'⚠️ 下載失敗 {len(fail)} 張（例如 {fail[:2]}），可以重跑這格補齊')
tot = Counter()
for r in rows:
    for c in ['vehicle', 'bird', 'person', 'elephant', 'zebra']: tot[c] += r[f'n_{c}']
print('框數合計：', dict(tot))

# ---- 4. 預覽圖：隨機 24 張，框上類別顏色（紫 person、黃 bird、藍 vehicle、灰 大象／斑馬）----
COL = {1: (150, 150, 150), 3: (150, 150, 150), 4: (148, 0, 211), 5: (255, 215, 0), 6: (0, 191, 255)}
T = 320; sample = random.sample(rows, min(24, len(rows)))
sheet = Image.new('RGB', (6 * T, 4 * T), 'white')
for j, r in enumerate(sample):
    im = Image.open(f'{OUT_DIR}/images/{r["file"]}').convert('RGB'); W, H = im.size
    d = ImageDraw.Draw(im)
    for ln in open(f'{OUT_DIR}/labels/{r["file"][:-4]}.txt').read().split('\n'):
        if not ln.strip(): continue
        k, cx, cy, w, h = ln.split(); k = int(k); cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=COL[k], width=max(2, W // 160))
    im.thumbnail((T - 6, T - 6)); sheet.paste(im, ((j % 6) * T + 3, (j // 6) * T + 3))
sheet.save(f'{OUT_DIR}/preview.jpg', quality=85)
from IPython.display import display
display(sheet)
print('預覽圖已存為 preview.jpg；檔名、授權、各類框數見 list.csv')
