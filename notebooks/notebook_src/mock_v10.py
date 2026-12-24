# Mock run of v10 section 14 (cells 14-0, 14-2, 14-3, build_v10) with local data; no GPU / YOLOv7 needed.
import os, sys, glob, json, shutil, random, re, zipfile, csv
import numpy as np, pandas as pd, yaml
import xml.etree.ElementTree as ET
from PIL import Image
from IPython.core.inputtransformer2 import TransformerManager

import tempfile
NB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # notebooks/（notebook_src 的上一層）
PROJ = os.path.dirname(NB_DIR)                                         # 專案資料夾
T = os.path.join(tempfile.gettempdir(), 'yolo_v10_mock')               # 模擬用的暫存資料夾，每次重建
MOCK_T = T                                                             # notebook 的格會覆蓋 T（例如 14-3b 的 T, cols = 160, 8），後面一律用 MOCK_T
shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
WORKDIR = f'{T}/content'; SAVE_ROOT = f'{T}/drive/wildlife_yolov7'; YOLO_DIR = f'{WORKDIR}/yolov7'
for d in [WORKDIR, SAVE_ROOT, f'{YOLO_DIR}/data', f'{WORKDIR}/imgs']: os.makedirs(d, exist_ok=True)
open(f'{YOLO_DIR}/data/hyp.scratch.custom.yaml', 'w').write('lr0: 0.01\nlrf: 0.1\nmomentum: 0.937\npaste_in: 0.0\n')
open(f'{YOLO_DIR}/train.py', 'w').write('import os\ndef train():\n    init_seeds(2 + rank)\n')
shutil.copytree(f'{PROJ}/data/ext_coco', f'{SAVE_ROOT}/ext_coco')

MODEL, EPOCHS, BATCH, IMG_SIZE, DEVICE, SEED = 'yolov7', 30, 8, 640, '0', 42
CFG = {'yolov7': ('cfg/training/yolov7.yaml', 'yolov7_training.pt', 'data/hyp.scratch.custom.yaml')}
PROJECT = f'{SAVE_ROOT}/runs'; RUN_TAG = 'yolov7_e30_coco_dedup'
CLASS_NAMES = ['buffalo', 'elephant', 'rhino', 'zebra']
ANIMAL_NAMES = list(CLASS_NAMES); EXT_EXTRA = ['person', 'bird', 'vehicle']; EXT_NAMES = ANIMAL_NAMES + EXT_EXTRA
EXT_COCO = {'person': 'person', 'bird': 'bird', 'car': 'vehicle', 'truck': 'vehicle'}; EXT_CONF = 0.25
corrected = {}; DUP_ALIAS = {}; ext_test_ans = {}
display = lambda x: print(x if not hasattr(x, 'size') or isinstance(x, pd.DataFrame) else f'[image {x.size}]')
IPImage = lambda p, width=None: f'<img {p}>'

# --- original helper functions (copied from the notebook) ---
def lines_to_items(lines):
    out = []
    for l in lines:
        c, cx, cy, w, h = l.split()[:5]; cx, cy, w, h = map(float, (cx, cy, w, h))
        out.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out
def items_to_lines(items):
    return [f'{int(c)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}' for c, x1, y1, x2, y2, *_ in items]
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
def match_boxes(pred, gt, thr=0.5):
    cand = sorted(((iou(g[1:5], p[1:5]), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred)), reverse=True)
    pairs, ug, up = [], set(), set()
    for v, gi, pi in cand:
        if v < thr: break
        if gi in ug or pi in up: continue
        ug.add(gi); up.add(pi); pairs.append((gt[gi][0], pred[pi][0]))
    pairs += [(g[0], -1) for gi, g in enumerate(gt) if gi not in ug]
    pairs += [(-1, p[0]) for pi, p in enumerate(pred) if pi not in up]
    return pairs
norm_ = lambda s: re.sub(r'[^0-9a-z]+', '-', s.lower()).strip('-')
rf_name_ = re.compile(r'^(.*)_(jpe?g|png|bmp)\.rf\.[0-9a-f]+$', re.I)
def ext_class_table(folder, stop):
    d = folder
    for _ in range(3):
        if os.path.exists(f'{d}/classes.txt'): return [l.strip() for l in open(f'{d}/classes.txt') if l.strip()]
        if os.path.exists(f'{d}/data.yaml'):
            n = yaml.safe_load(open(f'{d}/data.yaml')).get('names', [])
            return list(n.values()) if isinstance(n, dict) else list(n)
        if os.path.normpath(d) == os.path.normpath(stop): break
        d = os.path.dirname(d)
    return EXT_NAMES
ext_raw = json.load(open(f'{PROJ}/data/ext_raw.json', encoding='utf-8'))
def ext_items_of(image, conf=EXT_CONF):
    a = ext_raw['images'][image]; W, H = a['w'], a['h']; out = []
    for x1, y1, x2, y2, cf, k in a['boxes']:
        nm = ext_raw['names'][int(k)]
        if cf < conf or nm not in EXT_COCO: continue
        x1, x2 = np.clip([x1 / W, x2 / W], 0, 1); y1, y2 = np.clip([y1 / H, y2 / H], 0, 1)
        if x2 <= x1 or y2 <= y1: continue
        out.append((EXT_NAMES.index(EXT_COCO[nm]), float(x1), float(y1), float(x2), float(y2), float(cf)))
    return out

# --- fake df: real image names from ext_raw, test split from the known test package, rest train/val ---
test_imgs = {r['image'] for r in csv.DictReader(open(f'{PROJ}/review/review_package_ext/review_list.csv', encoding='utf-8-sig'))}
rng = random.Random(0); rows = []
FOLD = {'1': 0, '2': 1, '3': 2, '4': 3}
for im in sorted(ext_raw['images']):
    stem = im[:-4]; p = f'{WORKDIR}/imgs/{im}'
    Image.fromarray(np.random.default_rng(len(rows)).integers(0, 255, (3, 4, 3), dtype=np.uint8)).resize((32, 24), Image.BILINEAR).save(p)  # 平滑的假照片，w, h = 32, 24
    tag = FOLD[im[0]]
    sp = 'test' if im in test_imgs else ('val' if rng.random() < 0.15 else 'train')
    rows.append({'image': im, 'stem': stem, 'path': p, 'split': sp, 'tag': tag, 'tag_name': CLASS_NAMES[tag],
                 'gt_lines': [f'{tag} 0.5 0.5 0.4 0.4'], 'auto_lines': [f'{tag} 0.5 0.5 0.4 0.4'], 'w': 32, 'h': 24})
df = pd.DataFrame(rows)
df['ext_items'] = df.image.map(ext_items_of); df['ext_lines'] = df.ext_items.map(items_to_lines)
if df.loc[df.image == '4 (5).jpg', 'split'].iloc[0] == 'test': df.loc[df.image == '4 (5).jpg', 'split'] = 'train'

def write_ext_test_labels(root):
    d = f'{root}/labels/test'
    for r in df[df.split == 'test'].itertuples():
        open(f'{d}/{r.stem}.txt', 'w').write('\n'.join(list(r.gt_lines) + ext_test_ans.get(r.image, [])) + '\n')
def build_dataset_ext(exp, label_of):
    root = f'{WORKDIR}/ds_{exp}'; shutil.rmtree(root, ignore_errors=True)
    kept, dropped = {'train': 0, 'val': 0, 'test': 0}, 0
    for s in kept: os.makedirs(f'{root}/images/{s}'); os.makedirs(f'{root}/labels/{s}')
    for r in df.itertuples():
        if r.split != 'test' and not label_of(r): dropped += 1; continue
        shutil.copy(r.path, f'{root}/images/{r.split}/{r.image}')
        if r.split != 'test': open(f'{root}/labels/{r.split}/{r.stem}.txt', 'w').write('\n'.join(label_of(r)) + '\n')
        kept[r.split] += 1
    write_ext_test_labels(root)
    yaml_path = f'{root}/wildlife.yaml'
    yaml.safe_dump({'train': f'{root}/images/train', 'nc': 7, 'names': EXT_NAMES}, open(yaml_path, 'w'))
    print(f'ds_{exp}: {kept}，排除 {dropped} 張'); return yaml_path
def ext_label_of(r):
    base = corrected.get(r.image, r.auto_lines) if corrected else r.auto_lines
    return list(base) + list(r.ext_lines)

# --- run notebook cells 14-0, 14-2 ---
tm = TransformerManager()
nb = json.load(open(f'{NB_DIR}/wildlife_yolov7_colab_v10.ipynb', encoding='utf-8'))
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
cell = {s.splitlines()[0]: s for s in code if s.startswith('# ===== 14-')}
def run(key):
    k = [h for h in cell if h.startswith(f'# ===== {key}')][0]
    print(f'\n######## {k}')
    exec(tm.transform_cell(cell[k]), globals())
# 第 6 節的 train_progress（14-x 的 train_v10 會用到）：從那一格只取出這個函式
import re as _re
_c6 = [s_ for s_ in code if 'def train_progress(' in s_][0]   # 這一格含 !python，不能整格 parse，只取出函式本體
for _fn in ('train_progress', 'set_aside_incomplete'):
    exec(_re.search(rf'^def {_fn}\(.*?(?=^\S)', _c6, _re.S | _re.M).group(0), globals())
import time
# 第 0 節的設定格（可調的設定與重做開關都在這裡）
_s0 = [s for s in code if s.startswith('USE_DRIVE')][0]
exec(_s0, globals())
assert REDO_REVIEW_4CLS is False and REDO_TEST_REVIEW is False and REDO_V10_REVIEW is False and V10_SEEDS == [0]
assert not any(f'{k} = False' in s for s in code if not s.startswith('USE_DRIVE') for k in ('REDO_REVIEW_4CLS', 'REDO_TEST_REVIEW', 'REDO_V10_REVIEW')), '開關只能定義在第 0 節'
run('14-0')
assert "V10_SEED" in open(f'{YOLO_DIR}/train.py').read()
assert yaml.safe_load(open(f'{YOLO_DIR}/data/hyp.v10.yaml'))['lr0'] == 0.005
print('v10_name:', v10_name('E0', 0))
REDO_V10_REVIEW = True; run('14-2'); REDO_V10_REVIEW = False   # 打開開關，產生審查包
assert os.path.basename(PKG).startswith('review_package_v10_') and os.path.exists(zip_path)

# --- fake Roboflow export: per person, rename to rf names, class order alphabetical (data.yaml), drop one bird, keep ostrich bird ---
PKG_ = PKG
EXP = f'{T}/rf_export'; os.makedirs(EXP)
alpha = sorted(EXT_NAMES); remap = {EXT_NAMES.index(n): alpha.index(n) for n in EXT_NAMES}
dropped_one = None
for person in os.listdir(PKG_):
    if not os.path.isdir(f'{PKG_}/{person}'): continue
    root = f'{T}/rf_{person}'; os.makedirs(f'{root}/train/labels'); os.makedirs(f'{root}/train/images')
    yaml.safe_dump({'names': alpha, 'nc': 7}, open(f'{root}/data.yaml', 'w'))
    for f in glob.glob(f'{PKG_}/{person}/*/*.txt'):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem == 'classes': continue
        L = [l.split() for l in open(f).read().splitlines() if l.strip()]
        if dropped_one is None and stem != '4 (5)' and any(l[0] == '5' for l in L):
            i = [l[0] for l in L].index('5'); L.pop(i); dropped_one = stem + '.jpg'
        rfstem = re.sub(r'[^0-9a-z]+', '-', stem.lower()) + '_jpg.rf.' + 'abc123'
        open(f'{root}/train/labels/{rfstem}.txt', 'w').write('\n'.join(' '.join([str(remap[int(l[0])])] + l[1:]) for l in L) + '\n')
    shutil.make_archive(f'{EXP}/{person}', 'zip', root)
shutil.make_archive(V10_ZIP[:-4], 'zip', EXP)
run('14-3')
ext_seen = set(df[(df.split == 'test')].image[:30])
_tr = df[df.split == 'train'].iloc[0]; _te = df[(df.split == 'test') & (df.image != '4 (90).jpg')].iloc[0]   # 不能選到下一行要覆蓋成 COCO 照片的 4 (90)
Image.open(_tr.path).resize((64, 48)).resize((32, 24)).save(_te.path)   # 同一張照片、不同壓縮，跨 train／test
shutil.copy(f'{SAVE_ROOT}/ext_coco/images/coco_000000038513.jpg', df.loc[df.image == '4 (90).jpg', 'path'].iloc[0])
run('14-3b')
assert _te.image in LEAK_TEST, LEAK_TEST
assert 'coco_000000038513.jpg' in CHECK['B']
assert os.path.exists(f'{SAVE_ROOT}/check_v10_test_candidates.jpg')
print('CHECK 14-3b PASSED')

# --- checks ---
n_pkg = len(REVIEW_V10); print('\nCHECK package images', n_pkg, '| imported', len(V10_CORR))
assert set(REVIEW_V10.image) == set(V10_CORR), 'every package image should be imported'
r5 = df[df.image == '4 (5).jpg'].iloc[0]
print('ostrich ext_lines:', r5.ext_lines, '| E1 label:', v10_label_of(r5))
assert not any(l.startswith('5 ') for l in v10_label_of(r5))
rd = df[df.image == dropped_one].iloc[0]
print('dropped one bird on', dropped_one, ': ext birds', sum(l.startswith('5 ') for l in rd.ext_lines),
      '-> corr birds', sum(l.startswith('5 ') for l in V10_CORR[dropped_one]))
# class remap correct? compare non-dropped image: corr lines should equal package new-class lines
some = [im for im in V10_CORR if im not in (dropped_one, '4 (5).jpg') and V10_CORR[im]][0]
pkg_new = [l for l in open(glob.glob(f'{PKG_}/*/*/{some[:-4]}.txt')[0]).read().splitlines() if l and int(l.split()[0]) >= 4]
print('remap check', some, pkg_new[:2], V10_CORR[some][:2])
assert [l.split()[0] for l in pkg_new] == [l.split()[0] for l in V10_CORR[some]]
for e in ['E0', 'E1', 'E2']:
    y = build_v10(e)
n_tr = len(glob.glob(f'{WORKDIR}/ds_v10_E2/images/train/*')); n_tr1 = len(glob.glob(f'{WORKDIR}/ds_v10_E1/images/train/*'))
print('E2 train', n_tr, 'E1 train', n_tr1, 'diff', n_tr - n_tr1)
assert not os.path.exists(f'{WORKDIR}/ds_v10_E2/images/train/coco_000000038513.jpg')
# 鴕鳥框：用 review/coco_ostrich_check 的清單（和 notebook 的 COCO_OSTRICH 分開維護）獨立算出預期結果
_ost = {}
for r in csv.DictReader(open(f'{PROJ}/review/coco_ostrich_check/coco_ostrich_boxes.csv', encoding='utf-8-sig')):
    if r['delete'] == 'yes': _ost.setdefault(r['image'][:-4], []).append((int(r['line']), r['label_line']))
assert {int(k.split('_')[-1]): sorted(i for i, _ in v) for k, v in _ost.items()} == {k: sorted(v) for k, v in COCO_OSTRICH.items()}, 'notebook 的清單和 csv 不同'
exp_imgs, exp_bird = 0, 0
for lab in glob.glob(f'{SAVE_ROOT}/ext_coco/labels/*.txt'):
    st = os.path.basename(lab)[:-4]
    if st == 'coco_000000038513' or st == 'classes': continue          # 模擬資料裡唯一會被判成重複的照片
    L = [l for i, l in enumerate(open(lab).read().splitlines()) if l.strip() and i not in [j for j, _ in _ost.get(st, [])]]
    exp_imgs += bool(L); exp_bird += sum(l.split()[0] == '5' for l in L)
got_bird = sum(l.split()[0] == '5' for f in glob.glob(f'{WORKDIR}/ds_v10_E2/labels/train/coco_*.txt') for l in open(f).read().splitlines() if l.strip())
print('COCO 加入', n_tr - n_tr1, '張（預期', exp_imgs, '）；COCO bird 框', got_bird, '（預期', exp_bird, '）')
assert n_tr - n_tr1 == exp_imgs == 276 and got_bird == exp_bird
for st, v in _ost.items():
    f = f'{WORKDIR}/ds_v10_E2/labels/train/{st}.txt'
    if os.path.exists(f):
        body = open(f).read().splitlines()
        assert not any(t in body for _, t in v), f'{st} 的鴕鳥框沒刪掉'
print('COCO OSTRICH CHECK PASSED')
print('DEDUP CHECK PASSED; E2 run name:', v10_name('E2', 0))
print('ALL MOCK CHECKS PASSED')

# 新規則：審查包裡不能有低信心的人、車框
low_pv = [it for im in REVIEW_V10.image for it in ext_items_of(im, 0.10) if it[0] in (4, 6) and it[5] < 0.25]
pkg_low_pv = [it for im in REVIEW_V10.image for it in review_items(im) if it[0] in (4, 6) and it[5] < 0.25]
print('low-conf person/vehicle in ext_raw for package images:', len(low_pv), '| in package:', len(pkg_low_pv))
assert not pkg_low_pv
print('NEW RULE CHECK PASSED')

for im in V10_EXCLUDE:
    sp = df.loc[df.image == im, 'split'].iloc[0]
    inE1 = os.path.exists(f'{WORKDIR}/ds_v10_E1/images/{sp}/{im}'); inE0 = os.path.exists(f'{WORKDIR}/ds_v10_E0/images/{sp}/{im}')
    print('exclude', im, sp, '| in E0:', inE0, '| in E1:', inE1)
    assert sp == 'test' or (inE0 and not inE1)
print('EXCLUDE CHECK PASSED')

# --- train_v10 接續訓練的分支測試（不真的訓練，只記錄會下哪個指令）---
calls = []
class _IP:
    def system(self, cmd): calls.append(cmd)
get_ipython = lambda: _IP()
rd = f'{PROJECT}/{v10_name("E1", 0)}'
def _setup(lastpt_text):
    shutil.rmtree(rd, ignore_errors=True); os.makedirs(f'{rd}/weights')
    open(f'{rd}/results.txt', 'w').write('x\n' * 5); open(f'{rd}/weights/last.pt', 'w').write(lastpt_text)
# 1) last.pt 損壞 → 刪掉紀錄、從頭訓練（不是 --resume）
_setup('bad'); ckpt_ok = lambda p: False; calls.clear()
try: train_v10('y.yaml', 'E1', 0)
except RuntimeError: pass
assert len(calls) == 1 and '--resume' not in calls[0] and '--weights' in calls[0], calls
assert not os.path.exists(f'{rd}/results.txt')
assert glob.glob(f'{rd}_corrupt_*/results.txt'), '損壞的紀錄應該改名保留，不是刪除'
# 2) last.pt 正常 → 接續訓練
_setup('ok'); ckpt_ok = lambda p: True; calls.clear()
try: train_v10('y.yaml', 'E1', 0)
except RuntimeError: pass
assert len(calls) == 1 and '--resume' in calls[0], calls
# 3) 已訓練 30 輪 → 略過
_setup('ok'); open(f'{rd}/results.txt', 'w').write('x\n' * 30); open(f'{rd}/weights/best.pt', 'w').write('ok'); calls.clear()
assert train_v10('y.yaml', 'E1', 0).endswith(V10_CKPT) and calls == []
# 4) results.txt 不見了，但有權重：有 results.png → 視為完成、不訓練；沒有 results.png → 停下來，不覆蓋
shutil.rmtree(rd); os.makedirs(f'{rd}/weights'); open(f'{rd}/weights/best.pt', 'w').write('old'); open(f'{rd}/weights/last.pt', 'w').write('old')
open(f'{rd}/results.png', 'w').write('png'); calls.clear()
assert train_v10('y.yaml', 'E1', 0).endswith(V10_CKPT) and calls == [] and open(f'{rd}/weights/best.pt').read() == 'old'
os.remove(f'{rd}/results.png'); calls.clear()
try: train_v10('y.yaml', 'E1', 0); raise AssertionError('應該停下來')
except RuntimeError as e: assert '不自動重新訓練' in str(e) and calls == [], e
assert open(f'{rd}/weights/best.pt').read() == 'old'
# 5) 上次中斷：results.txt 有 18 行、沒有 last.pt → 舊資料夾改名保留，從頭訓練，新紀錄不會接在舊的後面
shutil.rmtree(rd); os.makedirs(rd); open(f'{rd}/results.txt', 'w').write('x\n' * 18); calls.clear()
try: train_v10('y.yaml', 'E1', 0)
except RuntimeError: pass
assert len(calls) == 1 and '--weights' in calls[0] and '--resume' not in calls[0], calls
assert not os.path.exists(f'{rd}/results.txt'), '從頭訓練前，舊的 results.txt 應該已經移走'
_inc = glob.glob(f'{rd}_incomplete_*/results.txt'); assert len(_inc) == 1 and open(_inc[0]).read().count('\n') == 18
# 6) 已跑完 30 輪、best.pt 不在、last.pt 正常 → 略過，用 last.pt 評估
assert V10_CKPT == 'last.pt'
shutil.rmtree(rd, ignore_errors=True); os.makedirs(f'{rd}/weights'); open(f'{rd}/results.txt', 'w').write('x\n' * 30); open(f'{rd}/weights/last.pt', 'w').write('ok'); calls.clear()
assert train_v10('y.yaml', 'E1', 0) == f'{rd}/weights/last.pt' and calls == []
# 7) 已跑完 30 輪，但 last.pt 不在 → 舊資料夾改名保留，從頭訓練
os.remove(f'{rd}/weights/last.pt'); open(f'{rd}/weights/best.pt', 'w').write('ok'); calls.clear()
try: train_v10('y.yaml', 'E1', 0)
except RuntimeError: pass
assert len(calls) == 1 and '--weights' in calls[0] and '--resume' not in calls[0], calls
_nw = glob.glob(f'{rd}_noweights_*/results.txt'); assert len(_nw) == 1 and not os.path.exists(f'{rd}/results.txt')
print('RESUME BRANCH CHECK PASSED; seed env =', os.environ['V10_SEED'])

# --- 第 7 節、13-3 的匯出開關：關閉時只印訊息；打開時輸出到帶時間的新資料夾，不覆蓋舊檔 ---
nbc = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
c7 = [s for s in nbc if s.startswith('# ===== 7-匯出')][0]; c133 = [s for s in nbc if s.startswith("tst  = df[df.split == 'test']")][0]
EXT_SPOT = 20
for c in EXT_EXTRA: df[f'n_{c}'] = df.ext_items.map(lambda L, k=EXT_NAMES.index(c): sum(it[0] == k for it in L))
df['review_group'] = ['1_class_check' if i % 5 == 0 else '2_missing_lowconf' if i % 7 == 0 else '' for i in range(len(df))]
df['unmapped'] = [[] for _ in range(len(df))]
before = set(os.listdir(SAVE_ROOT))
exec(tm.transform_cell(c7), globals()); exec(tm.transform_cell(c133), globals())   # 開關都是 False
assert set(os.listdir(SAVE_ROOT)) == before, '開關關閉時不應產生任何檔案'
assert len(cand) + len(spot) > 0
open(f'{SAVE_ROOT}/review_package_ext.zip', 'w').write('OLD'); open(f'{SAVE_ROOT}/work_packages_keep.txt', 'w').write('OLD')
REDO_REVIEW_4CLS = REDO_TEST_REVIEW = True
exec(tm.transform_cell(c7), globals()); exec(tm.transform_cell(c133), globals())
REDO_REVIEW_4CLS = REDO_TEST_REVIEW = False
new = set(os.listdir(SAVE_ROOT)) - before
print('開關打開後新增：', sorted(new))
assert open(f'{SAVE_ROOT}/review_package_ext.zip').read() == 'OLD', '舊的 test 確認包被覆蓋了'
assert any(n.startswith('work_packages_') and os.path.isdir(f'{SAVE_ROOT}/{n}') for n in new)
assert any(n.startswith('review_package_ext_') and n.endswith('.zip') for n in new)
print('REDO SWITCH CHECK PASSED')

# --- 第 2 節讀取資料集：Drive 上沒有 → 下載並存一份到 Drive；第二次改讀 Drive 上的 zip，不再下載 ---
c8 = [s_ for s_ in nbc if s_.startswith('from PIL import Image\nLOCAL_DATA')][0]
_fake = f'{MOCK_T}/fake_dl'; os.makedirs(f'{_fake}/african-wildlife/images/train'); os.makedirs(f'{_fake}/african-wildlife/labels/train')
for sp_ in ['train', 'val', 'test']:
    os.makedirs(f'{_fake}/african-wildlife/images/{sp_}', exist_ok=True); os.makedirs(f'{_fake}/african-wildlife/labels/{sp_}', exist_ok=True)
    Image.new('RGB', (8, 6)).save(f'{_fake}/african-wildlife/images/{sp_}/1 (1).jpg'); open(f'{_fake}/african-wildlife/labels/{sp_}/1 (1).txt', 'w').write('0 0.5 0.5 0.2 0.2\n')
_fz = shutil.make_archive(f'{MOCK_T}/fake_african', 'zip', _fake)
dl = []
class _IP2:
    def system(self, cmd):
        cmd = re.sub(r'\{(\w+)\}', lambda m: str(globals()[m.group(1)]), cmd)   # 和 IPython 一樣展開 {變數}
        dl.append(cmd); dest = re.search(r'-O (\S+)', cmd).group(1); shutil.copy(_fz, dest)
get_ipython = lambda: _IP2()
WORKDIR_ = WORKDIR; WORKDIR = f'{MOCK_T}/content2'; os.makedirs(WORKDIR)
USE_DRIVE = True; DRIVE_BASE = f'{MOCK_T}/drive_base'; DATA_NAME = 'african-wildlife'
os.makedirs(f'{DRIVE_BASE}/african-wildlife'); open(f'{DRIVE_BASE}/african-wildlife/archive.zip', 'w').write('kaggle')
FOLDER_CLASS = {'1': 0, '2': 1, '3': 2, '4': 3}
_df_keep = df
exec(tm.transform_cell(c8), globals())
assert len(dl) == 1 and os.path.exists(f'{DRIVE_BASE}/african-wildlife.zip'), '第一次應該下載並存到 Drive'
shutil.rmtree(f'{WORKDIR}/african-wildlife'); dl.clear()
exec(tm.transform_cell(c8), globals())
assert dl == [] and len(df) == 3, '第二次應該改讀 Drive 上的 zip，不再下載'
df = _df_keep; WORKDIR = WORKDIR_
print('DATASET SOURCE CHECK PASSED')
