# ===== 驗證：YOLOv7 內建的 copy_paste / paste_in，對「只有矩形框」的標註有沒有作用 =====
# 用法：開一本全新的 Colab 筆記本，把這整格貼進第一格執行。
#       不需要 GPU、不需要 Google Drive、不需要我們的資料集；約 1～2 分鐘。
# 做法：建兩份一模一樣的小資料集（8 張圖，每張 2 個物件），唯一差別是標註格式：
#       box     = 一般 YOLO 矩形框（class cx cy w h），也就是我們現在用的格式
#       polygon = 同一個物件改用 4 個頂點的多邊形描述（class x1 y1 x2 y2 x3 y3 x4 y4）
#       再呼叫 YOLOv7 官方程式碼，看兩種格式各自有沒有被貼上新物件。
import os, sys, glob, shutil, random, subprocess
import numpy as np, cv2, yaml

os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'   # 新版 PyTorch 讀標註快取時需要
YOLO_DIR = '/content/yolov7'
if not os.path.exists(YOLO_DIR):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/WongKinYiu/yolov7.git', YOLO_DIR], check=True)
# 和專案 notebook 相同的相容性修正（新版 NumPy 移除了 np.int 與 np.trapz）
for f, old, new in [('utils/datasets.py', 'astype(np.int)', 'astype(int)'),
                    ('utils/metrics.py', 'np.trapz(', "getattr(np, 'trapezoid', getattr(np, 'trapz', None))(")]:
    p = f'{YOLO_DIR}/{f}'
    s = open(p).read()
    open(p, 'w').write(s.replace(old, new))
os.chdir(YOLO_DIR); sys.path.insert(0, YOLO_DIR)
import utils.datasets as D

commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('YOLOv7 官方程式碼版本（commit）：', commit)

# ---- 1. 官方超參數檔裡的設定 ----
print('\n=== 1. 官方超參數檔的設定 ===')
for name in ['hyp.scratch.custom.yaml', 'hyp.scratch.p5.yaml']:
    h = yaml.safe_load(open(f'data/{name}'))
    print(f'{name:25s} copy_paste = {h["copy_paste"]}   paste_in = {h["paste_in"]}')
print('（我們的 notebook 用的是 hyp.scratch.custom.yaml）')

# ---- 2. 建兩份小資料集：圖片完全相同，只有標註格式不同 ----
ROOT = '/content/cp_test'
shutil.rmtree(ROOT, ignore_errors=True)
W, H = 640, 480
OBJS = [(40, 60, 200, 200), (40, 280, 220, 440)]   # 每張圖 2 個物件，都在左半邊（xmin, ymin, xmax, ymax，像素）
rng = np.random.default_rng(0)
for fmt in ['box', 'polygon']:
    os.makedirs(f'{ROOT}/{fmt}/images/train'); os.makedirs(f'{ROOT}/{fmt}/labels/train')
for k in range(8):
    img = (np.full((H, W, 3), 90, np.uint8) + rng.integers(0, 40, (H, W, 3), dtype=np.uint8))   # 灰色雜訊背景
    color = tuple(int(c) for c in rng.integers(0, 256, 3))
    box_lines, poly_lines = [], []
    for x1, y1, x2, y2 in OBJS:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        box_lines.append(f'0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}')
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        poly_lines.append('0 ' + ' '.join(f'{x / W:.6f} {y / H:.6f}' for x, y in pts))
    for fmt, lines in [('box', box_lines), ('polygon', poly_lines)]:
        cv2.imwrite(f'{ROOT}/{fmt}/images/train/{k}.jpg', img)
        open(f'{ROOT}/{fmt}/labels/train/{k}.txt', 'w').write('\n'.join(lines) + '\n')

# 用官方的 LoadImagesAndLabels 讀入（就是 train.py 訓練時用的那個類別）
# 關掉 mosaic、mixup 與幾何變形，讓框的數量只會因為「貼上」而改變
base_hyp = yaml.safe_load(open('data/hyp.scratch.custom.yaml'))
test_hyp = dict(base_hyp, mosaic=0.0, mixup=0.0, degrees=0.0, translate=0.0, scale=0.0,
                shear=0.0, perspective=0.0, paste_in=0.0)
ds = {fmt: D.LoadImagesAndLabels(f'{ROOT}/{fmt}/images/train', img_size=640, batch_size=4,
                                  augment=True, hyp=dict(test_hyp))
      for fmt in ['box', 'polygon']}

# ---- 3. 測試 A：官方程式讀到幾個「多邊形」----
print('\n=== 2. 測試 A：官方程式讀進來的多邊形數量 ===')
for fmt in ['box', 'polygon']:
    n_obj = sum(len(l) for l in ds[fmt].labels)
    n_seg = sum(len(s) for s in ds[fmt].segments)
    print(f'{fmt:8s} 標註：物件 {n_obj} 個，其中有多邊形的 {n_seg} 個')

# ---- 4. 測試 B：copy_paste（機率設 1.0，也就是能貼就貼）----
print('\n=== 3. 測試 B：copy_paste，機率 = 1.0 ===')
cp = {}
for fmt in ['box', 'polygon']:
    d = ds[fmt]
    img, _, (h, w) = D.load_image(d, 0)
    labels = d.labels[0].copy()
    labels[:, 1:] = D.xywhn2xyxy(labels[:, 1:], w, h)
    segs = [D.xyn2xy(s, w, h) for s in d.segments[0]]
    random.seed(0)
    _, out, _ = D.copy_paste(img.copy(), labels, segs, probability=1.0)
    cp[fmt] = (len(labels), len(out))
    print(f'{fmt:8s} 標註：貼之前 {len(labels)} 個框 → 貼之後 {len(out)} 個框')

# ---- 5. 測試 C：paste_in（走訓練時真正的資料讀取流程，各抽 50 次取平均）----
print('\n=== 4. 測試 C：paste_in，訓練時的資料讀取流程，各抽 50 次 ===')
pi = {}
for fmt in ['box', 'polygon']:
    d = ds[fmt]
    for p in [0.0, 1.0]:
        d.hyp['paste_in'] = p
        random.seed(0); np.random.seed(0)
        pi[fmt, p] = np.mean([d[i % len(d)][1].shape[0] for i in range(50)])
    print(f'{fmt:8s} 標註：paste_in = 0 時平均每張 {pi[fmt, 0.0]:.1f} 個框；paste_in = 1 時平均每張 {pi[fmt, 1.0]:.1f} 個框')

# ---- 6. 看圖：paste_in = 1.0 時，兩種標註各抽一張 ----
import matplotlib.pyplot as plt, matplotlib.patches as patches
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, fmt in zip(axes, ['box', 'polygon']):
    d = ds[fmt]; d.hyp['paste_in'] = 1.0
    random.seed(1); np.random.seed(1)
    im, lab, _, _ = d[0]
    im = im.numpy().transpose(1, 2, 0); hh, ww = im.shape[:2]
    ax.imshow(im)
    for _, c, x, y, bw, bh in lab.numpy():
        ax.add_patch(patches.Rectangle(((x - bw / 2) * ww, (y - bh / 2) * hh), bw * ww, bh * hh,
                                       fill=False, ec='red', lw=2))
    ax.set_title(f'{fmt} labels, paste_in = 1.0 -> {len(lab)} boxes (original: 2)')
    ax.axis('off')
plt.tight_layout(); plt.show()

# ---- 7. 結論（依上面實際跑出來的數字自動判斷）----
box_no_effect = (sum(len(s) for s in ds['box'].segments) == 0 and cp['box'][0] == cp['box'][1]
                 and pi['box', 0.0] == pi['box', 1.0])
poly_effect = cp['polygon'][1] > cp['polygon'][0] and pi['polygon', 1.0] > pi['polygon', 0.0]
print('\n=== 結論 ===')
print('矩形框標註：copy_paste、paste_in', '都沒有貼任何東西' if box_no_effect else '⚠️ 有作用，與預期不同，請把輸出貼回來討論')
print('多邊形標註：copy_paste、paste_in', '都有貼上新物件' if poly_effect else '⚠️ 沒有作用，與預期不同，請把輸出貼回來討論')
