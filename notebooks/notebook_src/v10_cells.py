CELLS = []
def md(s): CELLS.append(('markdown', s.strip('\n')))
def code(s): CELLS.append(('code', s.strip('\n')))

md(r'''
## 14. v10：依老師對 v9 的回饋改善車、鳥、鴕鳥

計畫書：`plan_v10_car_bird_ostrich.md`。三組實驗，**一次只改一件事**：

| 組別 | 新三類的訓練標註 | COCO 擴增資料 | 對應老師的回饋 |
|---|---|---|---|
| `E0` | COCO 自動標註（和 v9 的 `ext_auto` 相同） | – | 基準重跑（v9 那次訓練中途崩潰過） |
| `E1` | **人工修正**（含刪除原資料集唯一的鴕鳥框） | – | 鳥：標註品質；鴕鳥：不標成鳥 |
| `E2` | 人工修正 | **有**（`ext_coco` 294 張：去掉和原資料集重複的 13 張；COCO 把鴕鳥標成 bird，這些框刪除；只加進 train） | 車：樣本不足；通用：擴增資料集 |

- 三組共同設定：**lr0 0.005**（Part 3 的結果，較不容易中途崩潰）、30 epochs、每組跑 `V10_SEEDS` 個 seed 取平均。可調的設定都在第 0 節。
- 原四類的訓練標註三組都一樣（第 8 節的 4 類人工修正）；test 答案和 13-6 相同（原始標註 + 已複核的新三類）。
- 鴕鳥一律不算 bird：原資料集只有 1 張鴕鳥（train 的 `4 (5).jpg`），val、test 都沒有。
- 訓練結果存在 Drive 的 `wildlife_yolov7/runs/{RUN_TAG}_v10_<組別>_lr005_s<seed>`，不會覆蓋 v9 的結果；Colab 斷線後重跑會接續或略過。

**執行順序**：選「執行階段 → 全部執行」。已完成的偵測、訓練會讀 Drive 上的結果或略過；訓練中斷後再全部執行一次，會從中斷的地方接續。
''')

code(r'''
# ===== 14-0 v10 準備（資料處理規則、函式）；可調的設定在第 0 節 =====
assert 'ext_label_of' in globals() and 'write_ext_test_labels' in globals(), '請先從頭依序執行第 0～13 節'
assert 'V10_SEEDS' in globals(), '第 0 節缺少 v10 的設定（V10_SEEDS 等），請重新執行第 0 節'

OSTRICH_IMAGE  = '4 (5).jpg'                    # 原資料集唯一的鴕鳥（train）：bird 框在 E1、E2 刪除，不另設鴕鳥類別
V10_EXCLUDE    = ['2 (322).jpg', '4 (61).jpg', '3 (75).jpg']   # 鳥群圖：無法逐隻標註，E1、E2 不使用（2 張 train、1 張 val）
EXT_COCO_DRIVE = f'{SAVE_ROOT}/ext_coco'        # colab_ext_coco_cell.py 產生的 COCO 擴增資料
V10_ZIP        = f'{SAVE_ROOT}/v10_train_corrections.zip'   # 14-3 要匯入的人工修正 zip
# COCO 沒有鴕鳥類別，把鴕鳥標成 bird：E2 刪除這些框（COCO 編號 → 標註檔的行號，從 0 起算），共 45 個框、32 張。
# 逐框目視的清單與檢查圖：review/coco_ostrich_check/（同圖有鴕鳥、太小看不清的 2 個框也算鴕鳥）
COCO_OSTRICH = {40884: [0], 56850: [0], 71330: [0], 80782: [0], 148986: [0], 163106: [0, 1, 2], 164104: [0],
                181393: [2], 230679: [0, 3], 240836: [0, 1, 2], 253796: [4], 259446: [0, 1], 276770: [1], 278393: [0],
                279012: [0, 4], 282009: [0, 1], 295647: [0], 306383: [0], 361888: [0], 382706: [0, 4], 417626: [0, 3],
                431901: [1, 2, 3], 433568: [0], 449108: [0], 461744: [0], 464737: [0], 471962: [0], 479712: [0],
                488632: [4], 505733: [0, 1], 529532: [0], 553034: [0]}
assert sum(map(len, COCO_OSTRICH.values())) == 45 and len(COCO_OSTRICH) == 32
import time
V10_HIST = f'{SAVE_ROOT}/history'   # 每次的檢查與評估結果另存一份帶時間的檔案，不會被下一次覆蓋
os.makedirs(V10_HIST, exist_ok=True)
def stamp(): return time.strftime('%Y%m%d-%H%M%S')   # Colab 的時間是 UTC
BIRD = EXT_NAMES.index('bird')

# 學習率：複製官方超參數檔，只改 lr0（其餘和前面各節相同）
_hyp = yaml.safe_load(open(f'{YOLO_DIR}/{CFG[MODEL][2]}'))
_hyp['lr0'] = V10_LR0
V10_HYP = 'data/hyp.v10.yaml'
yaml.safe_dump(_hyp, open(f'{YOLO_DIR}/{V10_HYP}', 'w'), sort_keys=False)

# seed：官方 train.py 第 62 行固定寫 init_seeds(2 + rank)。單張 GPU 時 rank = -1，所以實際 seed 是 1。
# 改成 init_seeds(V10_SEED + 1 + rank)：單張 GPU 時實際 seed 就等於 V10_SEED；沒設定 V10_SEED 時等於原本的 2 + rank，前面各節不受影響
# （yolov7 每次都重新下載到 /content，所以每個新的執行階段都會重新修改一次）
_tp = f'{YOLO_DIR}/train.py'
_src = open(_tp).read()
_fixed = "init_seeds(int(os.environ.get('V10_SEED', '1')) + 1 + rank)"
if _fixed not in _src:
    assert 'init_seeds(2 + rank)' in _src, 'train.py 的寫法和預期不同，請把這段訊息貼回來'
    open(_tp, 'w').write(_src.replace('init_seeds(2 + rank)', _fixed))
print(f'超參數檔：{V10_HYP}（lr0 = {V10_LR0}）；train.py 可用環境變數 V10_SEED 指定 seed')

V10_CORR = globals().get('V10_CORR', {})   # 14-3 匯入的新三類人工修正：圖片 → YOLO 行
V10_YAML = globals().get('V10_YAML', {})   # 組別 → 資料集 yaml
V10_WEIGHTS = globals().get('V10_WEIGHTS', {})   # (組別, seed) → 評估用的權重（V10_CKPT）

def need_gpu():
    # 沒有 GPU 就停下來，不要在 CPU 上默默跑好幾個小時（執行階段類型選了 T4，實際仍可能分配到 CPU）
    if not torch.cuda.is_available():
        raise RuntimeError('目前沒有 GPU（PyTorch 版本 ' + torch.__version__ + '）：請到「執行階段 → 變更執行階段類型」選 T4 GPU，'
                           '再從第 0 節重新執行。若出現「無法連線到 GPU 後端」，代表免費額度暫時用完，要等一段時間再試。')
    print('GPU：', torch.cuda.get_device_name(0))

# 資料夾名稱：E2 用 E2v3（去除和原資料集重複的照片＋刪除 COCO 鴕鳥框）。Drive 上的舊版保留不用：
# …_v10_E2_…（擴增資料含 1 張 test 照片 4 (90)）、…_v10_E2nd_…（含 COCO 標成 bird 的鴕鳥）
V10_TAG = {'E2': 'E2v3'}

def v10_name(exp, seed):
    return f'{RUN_TAG}_v10_{V10_TAG.get(exp, exp)}_lr{str(V10_LR0).replace("0.", "")}_s{seed}'

def train_v10(data_yaml, exp, seed):
    # 和第 6 節的 train() 相同；差別：超參數檔用 V10_HYP、用 V10_SEED 指定 seed、資料夾名稱含組別與 seed
    cfg, weights, _ = CFG[MODEL]
    name = v10_name(exp, seed); run = f'{PROJECT}/{name}'
    os.environ['V10_SEED'] = str(seed)
    done = train_progress(run, name)          # 第 6 節定義：已有權重卻沒有 results.txt 時不會默默重訓
    if 0 < done < EPOCHS and os.path.exists(f'{run}/weights/last.pt') and not ckpt_ok(f'{run}/weights/last.pt'):
        bad = f'{run}_corrupt_{stamp()}'          # 不刪除：整個資料夾改名保留，再從頭訓練
        print(f'⚠️ {name} 的 last.pt 損壞（上次中斷時沒寫完）：舊紀錄改名為 {os.path.basename(bad)} 保留，從頭訓練')
        shutil.move(run, bad); done = 0
    ck = f'{run}/weights/{V10_CKPT}'
    if done >= EPOCHS and not (os.path.exists(ck) and ckpt_ok(ck)):
        # results.txt 顯示已跑完，但評估要用的權重不在或讀不到（訓練結束時連線中斷，權重沒寫進 Drive）：這次訓練的結果無法使用
        wd = f'{run}/weights'
        print(f'⚠️ {name} 已跑完 {done} 輪，但 {V10_CKPT} {"讀不到" if os.path.exists(ck) else "不在"}'
              f'（weights 資料夾內：{sorted(os.listdir(wd)) if os.path.isdir(wd) else "沒有這個資料夾"}）')
        bad = f'{run}_noweights_{stamp()}'
        print(f'   舊資料夾改名為 {os.path.basename(bad)} 保留，從頭訓練')
        shutil.move(run, bad); done = 0
    if os.path.exists(f'{run}/weights/last.pt') and 0 < done < EPOCHS:
        print(f'▶ 從第 {done} 個 epoch 接續訓練 {name}')
        !python train.py --resume "{run}/weights/last.pt"
    elif done >= EPOCHS:
        print(f'✔ {name} 已訓練完成，略過')
    else:
        print(f'▶ 開始訓練 {name}')
        set_aside_incomplete(run, name)       # 第 6 節定義：資料夾裡有上次沒跑完、又無法接續的紀錄 → 改名保留，避免新紀錄接在舊的後面
        !python train.py --workers 2 --device {DEVICE} --batch-size {BATCH} --data "{data_yaml}" \
            --img {IMG_SIZE} {IMG_SIZE} --cfg {cfg} --weights {weights} --hyp {V10_HYP} \
            --epochs {EPOCHS} --project "{PROJECT}" --name {name} --exist-ok
    for f in glob.glob(f'{run}/weights/epoch_*.pt') + glob.glob(f'{run}/weights/init.pt'):
        os.remove(f)   # 刪除中間 checkpoint，節省 Drive 空間
    if not (os.path.exists(ck) and ckpt_ok(ck)):   # 寫入 Drive 偶爾會失敗；評估只用 V10_CKPT，best.pt 不在不影響
        raise RuntimeError(f'訓練後找不到可用的 {ck}，請往上查看錯誤訊息（常見：CUDA out of memory → 調小 BATCH）')
    return ck

def ckpt_ok(path):
    # 權重檔讀得到才算正常（Drive 寫入中斷時，檔案會在但內容損壞）
    try:
        torch.load(path, map_location='cpu'); return True
    except Exception:
        return False

def collapse_info(exp, seed):
    # 讀 results.txt 的 val mAP@0.5（第 11 欄），找訓練中途的崩潰：比之前的最高點掉超過 0.3 就算崩潰
    p = f'{PROJECT}/{v10_name(exp, seed)}/results.txt'
    if not os.path.exists(p): return None
    m = [float(l.split()[10]) for l in open(p) if len(l.split()) >= 12]
    if not m: return None
    peak, drop = 0.0, 0.0
    for v in m:
        peak = max(peak, v); drop = max(drop, peak - v)
    return {'epochs': len(m), 'best_val_mAP50': round(max(m), 3), 'last_val_mAP50': round(m[-1], 3),
            'max_drop': round(drop, 3), 'collapsed': drop > 0.3}

def show_v10(exp, seed):
    info = collapse_info(exp, seed)
    print(f'{exp} seed {seed}：', info)
    if info and info['collapsed']: print('  ⚠️ 訓練中途崩潰過，這次的分數不能直接拿來比較')
    p = f'{PROJECT}/{v10_name(exp, seed)}/results.png'
    if os.path.exists(p): display(IPImage(p, width=900))

def review_items(image):
    # 審查包的新三類候選框：bird ≥ REVIEW_BIRD_CONF；person、vehicle ≥ EXT_CONF
    # （低信心的人、車框實測多半是草叢、象皮、犀牛頭，不放進審查包；低信心的鳥多半是真的鳥）
    return [it for it in ext_items_of(image, REVIEW_BIRD_CONF) if it[0] == BIRD or it[5] >= EXT_CONF]

def drop_ostrich(image, lines):
    # 唯一的鴕鳥圖：刪掉 bird 框（不另設鴕鳥類別）
    return [l for l in lines if int(l.split()[0]) != BIRD] if image == OSTRICH_IMAGE else list(lines)

def v10_label_of(r):
    # E1、E2 的 train/val 標註：4 類同 ext_auto（第 8 節人工修正），新三類有人工修正就用修正、沒有就沿用 COCO 自動標註
    if r.image in V10_EXCLUDE and r.split != 'test': return []   # 回傳空的 → build_dataset_ext 會把這張圖排除
    base = corrected.get(r.image, r.auto_lines) if corrected else r.auto_lines
    new = V10_CORR[r.image] if r.image in V10_CORR else r.ext_lines
    return drop_ostrich(r.image, list(base) + list(new))

EXT_COCO_LOCAL = f'{WORKDIR}/ext_coco'

def _dhash(p, n=16):
    # 差異雜湊：縮成 17×16 灰階，比較左右相鄰像素；縮放、重新壓縮後仍相同，用來找重複照片
    a = np.asarray(Image.open(p).convert('L').resize((n + 1, n), getattr(Image, 'Resampling', Image).LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def coco_duplicates():
    # African Wildlife 資料集本身就收錄了一些 COCO 照片：找出 ext_coco 裡和原資料集（train／val／test 全部）重複的照片
    # 目前的 ext_coco 有 13 張，其中 4 (90).jpg 在 test，4 (5).jpg 是鴕鳥圖
    global _DF_HASH
    if '_DF_HASH' not in globals():
        _DF_HASH = np.array([_dhash(p) for p in df.path])
    dup = {}
    for p in sorted(glob.glob(f'{EXT_COCO_LOCAL}/images/*.jpg')):
        d = (_DF_HASH != _dhash(p)).sum(1)
        if d.min() <= 10:
            r = df.iloc[int(d.argmin())]; dup[os.path.basename(p)] = (r.image, r.split)
    return dup

def add_ext_coco(root):
    # 把 COCO 擴增資料（只加進 train）放進資料集資料夾；回傳加入的張數
    if not os.path.exists(EXT_COCO_LOCAL):
        assert os.path.exists(EXT_COCO_DRIVE), f'找不到 {EXT_COCO_DRIVE}：請先執行 colab_ext_coco_cell.py'
        shutil.copytree(EXT_COCO_DRIVE, EXT_COCO_LOCAL)
    names_ = [l.strip() for l in open(f'{EXT_COCO_LOCAL}/classes.txt') if l.strip()]
    assert names_ == EXT_NAMES, f'ext_coco 的類別順序 {names_} 和 EXT_NAMES {EXT_NAMES} 不同'
    dup = coco_duplicates()
    print(f'  COCO 照片和原資料集重複 {len(dup)} 張，不加入：',
          {k: f'{im}（{sp}）' for k, (im, sp) in dup.items()})
    n, n_ost, n_empty = 0, 0, 0
    for p in sorted(glob.glob(f'{EXT_COCO_LOCAL}/images/*.jpg')):
        if os.path.basename(p) in dup: continue
        stem = os.path.splitext(os.path.basename(p))[0]
        lab = f'{EXT_COCO_LOCAL}/labels/{stem}.txt'
        L = [l for l in open(lab).read().splitlines() if l.strip()] if os.path.exists(lab) else []
        drop = COCO_OSTRICH.get(int(stem.split('_')[-1]), [])
        assert all(i < len(L) and int(L[i].split()[0]) == BIRD for i in drop), f'{stem} 的鴕鳥框行號和標註檔對不上，請把這段訊息貼回來'
        L = [l for i, l in enumerate(L) if i not in drop]; n_ost += len(drop)
        if not L:
            n_empty += bool(drop); continue          # 沒有任何框的照片不加入（和原本的規則相同）
        try:    os.symlink(p, f'{root}/images/train/{os.path.basename(p)}')
        except OSError: shutil.copy(p, f'{root}/images/train/')
        open(f'{root}/labels/train/{stem}.txt', 'w').write('\n'.join(L) + '\n')
        n += 1
    assert n_ost == sum(map(len, COCO_OSTRICH.values())), f'只刪到 {n_ost} 個鴕鳥框，請把這段訊息貼回來'
    print(f'  刪除 COCO 鴕鳥框 {n_ost} 個（{len(COCO_OSTRICH)} 張）；其中 {n_empty} 張刪完沒有任何框（只有長頸鹿和鴕鳥），不加入')
    return n

def build_v10(exp):
    # E0：標註同 v9 的 ext_auto；E1：新三類換成人工修正；E2：E1 再加上 COCO 擴增
    if exp == 'E0':
        return build_dataset_ext('v10_E0', ext_label_of)
    yml = build_dataset_ext(f'v10_{exp}', v10_label_of)
    if exp == 'E2':
        print(f'  ＋ COCO 擴增 {add_ext_coco(f"{WORKDIR}/ds_v10_E2")} 張（只加進 train）')
    return yml

def read_ext_zip(zip_path, splits):
    # 讀 Roboflow／LabelImg 匯出的 zip，只取新三類（person、bird、vehicle）的框；檔名對應方式同 13-4
    # 回傳 (圖片 → YOLO 行, 無法對應的檔名, 不屬於 splits 的張數, 類別名稱不對的框數)
    out_dir = f'{WORKDIR}/v10_import'
    shutil.rmtree(out_dir, ignore_errors=True)
    zipfile.ZipFile(zip_path).extractall(out_dir)
    for z in glob.glob(f'{out_dir}/**/*.zip', recursive=True):   # 巢狀 zip（多人各自匯出）
        zipfile.ZipFile(z).extractall(os.path.splitext(z)[0])
    by_stem = {norm_(s): i for s, i in zip(df.stem, df.index)}
    for st, kept in DUP_ALIAS.items():
        by_stem.setdefault(norm_(st), df.index[df.image == kept][0])
    res, unmatched, other, badcls = {}, [], 0, 0
    for f in glob.glob(f'{out_dir}/**/*.txt', recursive=True) + glob.glob(f'{out_dir}/**/*.xml', recursive=True):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem.lower() in ('classes', 'readme', 'readme.dataset', 'readme.roboflow') or 'review_list' in stem: continue
        m = rf_name_.match(stem); stem = m.group(1) if m else stem
        if norm_(stem) not in by_stem: unmatched.append(os.path.basename(f)); continue
        r = df.loc[by_stem[norm_(stem)]]
        if r.split not in splits: other += 1; continue
        items = []
        if f.endswith('.xml'):   # PascalVOC
            root = ET.parse(f).getroot()
            W = float(root.findtext('size/width') or r.w); H = float(root.findtext('size/height') or r.h)
            for o in root.iter('object'):
                n, bb = o.findtext('name', '').strip(), o.find('bndbox')
                if n not in EXT_EXTRA or bb is None:
                    badcls += int(n not in EXT_NAMES); continue
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
                items.append((EXT_NAMES.index(n), x1 / W, y1 / H, x2 / W, y2 / H))
        else:
            table = ext_class_table(os.path.dirname(f), out_dir)
            for ln in open(f).read().splitlines():
                p = ln.split()
                if len(p) < 5: continue
                if len(p) > 5:   # 多邊形 → 外接矩形
                    xy = np.array(p[1:], float).reshape(-1, 2)
                    (x1, y1), (x2, y2) = xy.min(0), xy.max(0)
                    p = [p[0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
                k = int(float(p[0])); name = table[k] if k < len(table) else None
                if name not in EXT_NAMES: badcls += 1; continue
                if name not in EXT_EXTRA: continue          # 動物的框一律忽略（4 類沿用第 8 節的標註）
                cx, cy, w, h = (float(v) for v in p[1:5])
                items.append((EXT_NAMES.index(name), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        res[r.image] = items_to_lines(items)
    return res, unmatched, other, badcls

print(f'E1、E2 會刪除 {OSTRICH_IMAGE} 的 bird 框；E2 另外刪除 COCO 的鴕鳥框。COCO 擴增資料：{EXT_COCO_DRIVE}',
      '（已找到）' if os.path.exists(EXT_COCO_DRIVE) else '（⚠️ 找不到，E2 前要先執行 colab_ext_coco_cell.py）')
''')

md(r'''
### 14-1 訓練 E0（基準重跑）

標註和 v9 的 `ext_auto` 完全相同，只把 lr0 改成 0.005、跑 `V10_SEEDS` 個 seed。
每個 seed 訓練完會印出「有沒有中途崩潰」（val mAP@0.5 比之前最高點掉超過 0.3 就算崩潰），並顯示訓練曲線。
''')

code(r'''
# ===== 14-1 訓練 E0 =====
need_gpu()
V10_YAML['E0'] = build_v10('E0')
for sd in V10_SEEDS:
    V10_WEIGHTS['E0', sd] = train_v10(V10_YAML['E0'], 'E0', sd)
    show_v10('E0', sd)
''')

md(r'''
### 14-2 E1 審查包（預設不執行）

人工修正的結果在 Drive 的 `wildlife_yolov7/v10_train_corrections.zip`，14-3 會自動匯入：239 張（有候選框 191、只有低信心鳥框 18、水牛／犀牛抽查 30），候選框門檻 bird ≥ 0.10、person／vehicle ≥ 0.25（`review_items`）。

**什麼時候要執行這格**：修正 zip 遺失、或要整批重標時，把第 0 節的 `REDO_V10_REVIEW` 改成 `True`。輸出到**帶時間的新資料夾與新 zip**，不會覆蓋任何舊檔。同樣的資料與 `SEED` 下，抽查的 30 張和每人分到的圖都和原本那一版相同。
''')

code(r'''
# ===== 14-2 匯出 E1 審查包（預設不執行）=====
if not REDO_V10_REVIEW:
    print('略過：E1 審查包已修完，結果在 v10_train_corrections.zip。要重做時把第 0 節的 REDO_V10_REVIEW 改成 True')
else:
    REVIEW_SPOT = 30                             # 從沒有任何候選框的水牛、犀牛圖隨機抽查幾張
    TEAM        = ['member1', 'member2', 'member3']  # 依人數平分
    trv = df[df.split != 'test'].copy()
    trv['cand_all'] = trv.image.map(review_items)                               # 審查包的新三類候選框（見 14-0 的 review_items）
    trv['n_hi'] = trv.ext_items.map(len)                                       # ≥ EXT_CONF（0.25），v9 用來訓練的
    trv['n_lo'] = trv.cand_all.map(len) - trv.n_hi                             # 0.10～0.25 的低信心鳥框
    g1 = trv[trv.n_hi > 0]
    g2 = trv[(trv.n_hi == 0) & (trv.n_lo > 0)]
    pool = trv[(trv.cand_all.map(len) == 0) & trv.tag_name.isin(['buffalo', 'rhino'])]
    g3 = pool.sample(min(REVIEW_SPOT, len(pool)), random_state=SEED)
    GROUPS = [('1_candidates', g1), ('2_lowconf', g2), ('3_spot_check', g3)]
    if OSTRICH_IMAGE not in set(g1.image) | set(g2.image):
        print(f'⚠️ {OSTRICH_IMAGE} 不在審查包裡（可能不在 train／val，或沒有 bird 候選框）；E1、E2 仍會用程式刪除它的 bird 框')

    _st = stamp()
    PKG = f'{WORKDIR}/review_package_v10_{_st}'
    shutil.rmtree(PKG, ignore_errors=True)
    rows_ = []
    for g, sub in GROUPS:
        for k, r in enumerate(sub.sort_values('image').itertuples()):
            who = TEAM[k % len(TEAM)]                    # 每組輪流分配，每人張數相差不超過 1
            d = f'{PKG}/{who}/{g}'
            if not os.path.exists(d):
                os.makedirs(d); open(f'{d}/classes.txt', 'w').write('\n'.join(EXT_NAMES) + '\n')
            shutil.copy(r.path, d)
            base = corrected.get(r.image, r.auto_lines) if corrected else r.auto_lines
            open(f'{d}/{r.stem}.txt', 'w').write('\n'.join(list(base) + items_to_lines(r.cand_all)) + '\n')
            rows_.append({'person': who, 'group': g, 'image': r.image, 'split': r.split, 'tag_name': r.tag_name,
                          'n_person': sum(it[0] == 4 for it in r.cand_all), 'n_bird': sum(it[0] == 5 for it in r.cand_all),
                          'n_vehicle': sum(it[0] == 6 for it in r.cand_all), 'n_lowconf': r.n_lo,
                          'note': '鴕鳥：請刪除 bird 框' if r.image == OSTRICH_IMAGE else ''})
    REVIEW_V10 = pd.DataFrame(rows_)
    REVIEW_V10.to_csv(f'{PKG}/review_list.csv', index=False, encoding='utf-8-sig')

    _in = trv.image.isin(REVIEW_V10.image)
    print(f'審查包共 {len(REVIEW_V10)} 張；候選框 {int(trv.loc[_in, "cand_all"].map(len).sum())} 個'
          f'（其中低信心 {int(trv.loc[_in, "n_lo"].sum())} 個）')
    display(pd.crosstab(REVIEW_V10.person, REVIEW_V10.group, margins=True))
    zip_path = shutil.make_archive(f'{SAVE_ROOT}/review_package_v10_{_st}', 'zip', PKG)
    print('已輸出：', zip_path)
    try:
        from google.colab import files; files.download(zip_path)
    except Exception:
        pass
''')

md(r'''
### 14-3 匯入 E1 人工修正

把 `v10_train_corrections.zip` 放到 Drive 的 `wildlife_yolov7/`，或執行這格時上傳；還沒修完可以直接取消上傳。
檔名自動對應（Roboflow 改過的檔名、被刪除的重複照片都會處理）；**只取新三類的框**，動物的框一律忽略。沒有出現在 zip 裡的圖，沿用 COCO 自動標註。
''')

code(r'''
# ===== 14-3 匯入 E1 人工修正 =====
if not os.path.exists(V10_ZIP):
    try:
        from google.colab import files
        print('上傳 Roboflow 匯出的修正 zip（還沒做好就直接按「取消上傳」）')
        up = files.upload()
        if up: shutil.move(list(up)[0], V10_ZIP)
    except Exception:
        pass

if os.path.exists(V10_ZIP):
    _corr, _um, _other, _bad = read_ext_zip(V10_ZIP, {'train', 'val'})
    V10_CORR = {im: drop_ostrich(im, L) for im, L in _corr.items()}
    print(f'匯入 train／val 修正：{len(V10_CORR)} 張；鳥群圖 {V10_EXCLUDE} 在 E1、E2 整張不使用')
    if _um:    print(f'  無法對應到資料集的檔案：{len(_um)}（例如 {_um[:3]}）')
    if _other: print(f'  對應到 test 圖片而略過：{_other} 張（test 答案固定用 13-4 的版本）')
    if _bad:   print(f'  ⚠️ 類別名稱不在 {EXT_NAMES} 的框：{_bad} 個（已略過，請檢查 classes.txt／data.yaml）')
    # 修正結果：審查包裡的 COCO 候選框有多少被保留／改類別／刪掉，另外補了多少框
    # 候選框分兩種：≥ 0.25（v9 拿來訓練的）、0.10～0.25（低信心，這次新加進審查包的）
    LOW = 100   # 低信心候選框的類別編號先加 100，配對後再還原，才能分開統計
    rows_ = []
    for r in df[df.image.isin(list(V10_CORR))].itertuples():
        cand_ = [(c + (LOW if cf < EXT_CONF else 0), x1, y1, x2, y2) for c, x1, y1, x2, y2, cf in review_items(r.image)]
        for g, p in match_boxes(cand_, lines_to_items(V10_CORR[r.image])):
            pc = p % LOW if p >= 0 else -1
            rows_.append({'cand': ('(added by human)' if p < 0 else
                                   EXT_NAMES[pc] + ('  (0.10-0.25)' if p >= LOW else '  (>= 0.25)')),
                          'result': 'kept' if (p >= 0 and g == pc) else 'class changed' if (g >= 0 and p >= 0) else
                                    'deleted' if g < 0 else 'added'})
    if rows_:
        qa = pd.crosstab(pd.Series([x['cand'] for x in rows_], name='COCO candidate'),
                         pd.Series([x['result'] for x in rows_], name='after human check'))
        display(qa.reindex(columns=['kept', 'class changed', 'deleted', 'added'], fill_value=0))
    trv_ = df[df.split != 'test']
    print('新三類訓練框數（train＋val）：v9 自動標註',
          {c: int(sum(int(l.split()[0]) == EXT_NAMES.index(c) for L in trv_.ext_lines for l in L)) for c in EXT_EXTRA},
          '→ v10 修正後',
          {c: int(sum(int(l.split()[0]) == EXT_NAMES.index(c) for r in trv_.itertuples() for l in v10_label_of(r)))
           for c in EXT_EXTRA})
else:
    print('⚠️ 尚未匯入修正：14-4 會先略過 E1、E2')
''')

md(r'''
### 14-3b 資料檢查（訓練 E2 前執行一次，不需要 GPU）

African Wildlife 資料集本身收錄了部分 COCO 照片，所以擴增資料可能和原資料集重複；test 也可能有沒標到的人、鳥、車。這格檢查：

| 檢查 | 看什麼 | 有問題時的影響 |
|---|---|---|
| A | 原資料集裡「同一張照片、不同解析度」的重複，是否橫跨 train／val／test | 第 2 節只刪「檔案完全相同」的重複；不同解析度的會漏掉。橫跨到 test 時，**所有組別（含 v7、v9）**的分數都偏高 |
| B | COCO 擴增照片和原資料集的重複（E2 會自動排除） | 列出來確認張數與 split |
| C | test 中**沒人工確認過**的圖，有沒有新三類候選框 | 若有真的鳥／人／車沒標，偵測到它們的模型反而被扣分 |

C 會輸出一張剪下來的候選框圖（`check_v10_test_candidates.jpg`，另存一份帶時間的到 `history/`），逐一確認是不是真的鳥／人／車。
''')

code(r'''
# ===== 14-3b 資料檢查 =====
assert 'ext_seen' in globals(), '請先執行 13-4（匯入 test 答案）'
from PIL import ImageDraw
CHECK = {}

# A：原資料集內的重複照片（差異雜湊 ≤ 10 = 同一張照片，只是解析度或壓縮不同）
if '_DF_HASH' not in globals():
    _DF_HASH = np.array([_dhash(p) for p in df.path])
pairs = []
for i in range(len(df)):
    d = (_DF_HASH[i + 1:] != _DF_HASH[i]).sum(1)
    for j in np.where(d <= 10)[0]:
        pairs.append((df.image.iloc[i], df.split.iloc[i], df.image.iloc[i + 1 + j], df.split.iloc[i + 1 + j], int(d[j])))
cross = [p for p in pairs if p[1] != p[3]]
CHECK['A_pairs'] = pairs; CHECK['A_cross'] = cross
print(f'A. 原資料集內的重複照片：{len(pairs)} 組，其中橫跨不同 split：{len(cross)} 組')
for p in cross: print(f'   {p[0]}（{p[1]}） = {p[2]}（{p[3]}）  距離 {p[4]}')
LEAK_TEST = sorted({p[0] if p[1] == 'test' else p[2] for p in cross if 'test' in (p[1], p[3])})
print(f'   → 和 train／val 重複的 test 照片：{len(LEAK_TEST)} 張 {LEAK_TEST}')

# B：COCO 擴增照片和原資料集的重複
if not os.path.exists(EXT_COCO_LOCAL): shutil.copytree(EXT_COCO_DRIVE, EXT_COCO_LOCAL)
dupc = coco_duplicates(); CHECK['B'] = dupc
print(f'\nB. COCO 擴增照片和原資料集重複：{len(dupc)} 張（E2 會自動排除）')
for k, (im, sp) in dupc.items(): print(f'   {k} = {im}（{sp}）')

# C：test 中沒人工確認過的圖，候選框（規則同審查包：bird ≥ 0.10，person／vehicle ≥ 0.25）
tst_ = df[(df.split == 'test') & ~df.image.isin(list(ext_seen))]
cands = [(r, it) for r in tst_.itertuples() for it in review_items(r.image)]
CHECK['C'] = [(r.image, EXT_NAMES[it[0]], round(it[5], 2)) for r, it in cands]
json.dump({k: v for k, v in CHECK.items()}, open(f'{V10_HIST}/check_v10_{stamp()}.json', 'w'), ensure_ascii=False, indent=1)
print(f'\nC. test 共 {int((df.split == "test").sum())} 張，人工確認過 {len(ext_seen)} 張；'
      f'其餘 {len(tst_)} 張中有候選框的：{len({r.image for r, _ in cands})} 張、{len(cands)} 個框',
      dict(pd.Series([EXT_NAMES[it[0]] for _, it in cands]).value_counts()) if cands else '')
if cands:
    T, cols = 160, 8
    sheet = Image.new('RGB', (cols * T, ((len(cands) + cols - 1) // cols) * (T + 16)), 'white')
    for i, (r, (c, x1, y1, x2, y2, cf)) in enumerate(cands):
        im = Image.open(r.path).convert('RGB'); W, H = im.size
        bx = [x1 * W, y1 * H, x2 * W, y2 * H]; m = max(bx[2] - bx[0], bx[3] - bx[1]) * 1.5 + 10
        ox, oy = max(0, bx[0] - m), max(0, bx[1] - m)
        crop = im.crop((ox, oy, min(W, bx[2] + m), min(H, bx[3] + m)))
        ImageDraw.Draw(crop).rectangle([bx[0] - ox, bx[1] - oy, bx[2] - ox, bx[3] - oy], outline='red', width=2)
        crop.thumbnail((T, T)); x, y = (i % cols) * T, (i // cols) * (T + 16)
        sheet.paste(crop, (x, y + 16)); ImageDraw.Draw(sheet).text((x + 2, y + 2), f'{r.stem} {EXT_NAMES[c]} {cf:.2f}', fill='black')
    sheet.save(f'{SAVE_ROOT}/check_v10_test_candidates.jpg'); sheet.save(f'{V10_HIST}/check_v10_test_candidates_{stamp()}.jpg'); display(sheet)
    print(f'   已存到 {SAVE_ROOT}/check_v10_test_candidates.jpg：逐一確認哪些是真的鳥／人／車')
''')

md(r'''
### 14-4 訓練 E1、E2

`V10_RUN` 裡的組別 × `V10_SEEDS` 個 seed。已訓練完的會略過，未完成的會接續。
''')

code(r'''
# ===== 14-4 訓練 E1、E2 =====
need_gpu()
for exp in V10_RUN:
    if exp in ('E1', 'E2') and not V10_CORR:
        print(f'略過 {exp}（14-3 尚未匯入人工修正）'); continue
    V10_YAML[exp] = build_v10(exp)
    for sd in V10_SEEDS:
        V10_WEIGHTS[exp, sd] = train_v10(V10_YAML[exp], exp, sd)
        show_v10(exp, sd)
''')

md(r'''
### 14-5 評估：E0 → E1 → E2

- test 答案和 13-6 相同（原始標註 + 已複核的新三類），三組完全一樣。
- 主要看 **bird、vehicle 的 AP 與 Recall**（v9 的問題是漏抓），以及原四類平均 AP 有沒有下降。
- 每組列出各 seed 的**平均與最小～最大值**；中途崩潰過的 run 會標出來。
- **vehicle 在 test 只有 5 張照片、8 個框**，差距要很大才有意義。
- 參考列 `v9 ext_auto` 是 lr0 0.01、只跑一次、而且中途崩潰過的結果，只當對照。
- 權重：三組都用 `V10_CKPT`（預設 `last.pt`，第 30 輪）。E0 的 val 答案是自動標註、E1／E2 是人工修正，用 val 挑 best.pt 的基準不同，三組都用第 30 輪比較公平；另外 `best.pt` 曾在寫入 Drive 時損壞過。
''')

code(r'''
# ===== 14-5 評估 =====
V10_EVAL = {}
for (exp, sd), w in sorted(V10_WEIGHTS.items()):   # 三組都用同一種權重 V10_CKPT（預設 last.pt）
    if not ckpt_ok(w):
        print(f'⚠️ {w} 讀不到（可能寫入 Drive 時損壞），這次訓練略過評估'); continue
    yml = V10_YAML[exp]
    write_ext_test_labels(os.path.dirname(yml))   # 寫入 test 答案（含 13-4 的新三類）並清掉快取
    name = v10_name(exp, sd)
    out = !python test.py --data "{yml}" --weights "{w}" --img {IMG_SIZE} --batch 16 --conf 0.001 --iou 0.65 --device {DEVICE} --task test --project "{PROJECT}_test" --name {name} --exist-ok 2>&1
    V10_EVAL[exp, sd] = parse_test_ext(out)
    if 'all' not in V10_EVAL[exp, sd]: print(f'⚠️ {name} 無法解析測試結果：'); print('\n'.join(out[-20:]))

recs = []
for (exp, sd), ev in V10_EVAL.items():
    info = collapse_info(exp, sd) or {}
    rec = {'exp': exp, 'seed': sd, 'collapsed': info.get('collapsed')}
    for c in EXT_NAMES:
        rec[f'{c}_AP'] = ev.get(c, {}).get('mAP50_95', np.nan)
        rec[f'{c}_R'] = ev.get(c, {}).get('R', np.nan)
    rec['animals4_AP'] = np.nanmean([rec[f'{c}_AP'] for c in ANIMAL_NAMES])
    recs.append(rec)
if 'EXT_EVAL' in globals() and EXT_EVAL:   # v9 的 ext_auto（13-6）當參考
    rec = {'exp': 'v9 ext_auto', 'seed': '-', 'collapsed': None}
    for c in EXT_NAMES:
        rec[f'{c}_AP'] = EXT_EVAL.get(c, {}).get('mAP50_95', np.nan); rec[f'{c}_R'] = EXT_EVAL.get(c, {}).get('R', np.nan)
    rec['animals4_AP'] = np.nanmean([rec[f'{c}_AP'] for c in ANIMAL_NAMES])
    recs.append(rec)

V10_RES = pd.DataFrame(recs)
_st = stamp()
V10_RES.to_csv(f'{SAVE_ROOT}/results_v10_runs.csv', index=False)
V10_RES.assign(ckpt=V10_CKPT).to_csv(f'{V10_HIST}/results_v10_runs_{_st}.csv', index=False)   # 歷史紀錄：每次評估各存一份
KEY = ['animals4_AP', 'person_AP', 'bird_AP', 'vehicle_AP', 'bird_R', 'vehicle_R']
print('各次訓練（mAP50-95 與 Recall）：')
display(V10_RES[['exp', 'seed', 'collapsed'] + KEY].style.format({k: '{:.3f}' for k in KEY}, na_rep='—'))
if V10_RES.collapsed.eq(True).any():
    print('⚠️ 有訓練中途崩潰：', V10_RES[V10_RES.collapsed.eq(True)][['exp', 'seed']].values.tolist())

agg = V10_RES[V10_RES.exp.isin(['E0', 'E1', 'E2'])].groupby('exp')[KEY].agg(['mean', 'min', 'max'])
agg.to_csv(f'{SAVE_ROOT}/results_v10_summary.csv'); agg.to_csv(f'{V10_HIST}/results_v10_summary_{_st}.csv')
print('各組平均（括號內為各 seed 的最小～最大）：')
display(pd.DataFrame({k: [f'{agg.loc[e, (k, "mean")]:.3f} ({agg.loc[e, (k, "min")]:.3f}～{agg.loc[e, (k, "max")]:.3f})'
                          for e in agg.index] for k in KEY}, index=agg.index))

fig, ax = plt.subplots(figsize=(10, 4))
ks = ['animals4_AP', 'person_AP', 'bird_AP', 'vehicle_AP']
xs = np.arange(len(ks)); wd = 0.8 / max(len(agg), 1)
for j, e in enumerate(agg.index):
    mean = [agg.loc[e, (k, 'mean')] for k in ks]
    err = [[mean[i] - agg.loc[e, (k, 'min')] for i, k in enumerate(ks)], [agg.loc[e, (k, 'max')] - mean[i] for i, k in enumerate(ks)]]
    ax.bar(xs + j * wd, mean, wd, yerr=err, capsize=3, label=e)
ax.set_xticks(xs + wd * (len(agg) - 1) / 2); ax.set_xticklabels(['4 animals (mean)', 'person', 'bird', 'vehicle'])
ax.set(ylim=(0, 1), ylabel='test mAP50-95', title='v10: E0 -> E1 -> E2 (bar = mean, line = min-max over seeds)'); ax.legend()
plt.tight_layout(); plt.show()
print(f'評估用的權重：{V10_CKPT}；結果已存到 {SAVE_ROOT}/results_v10_runs.csv、results_v10_summary.csv（歷史版本在 history/，時間 {_st} UTC）')
''')
