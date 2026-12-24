import json, sys, os, shutil, time
SRC, CELLS_PY, OUT, NOTE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]   # NOTE：這一版改了什麼（寫進 CHANGELOG）
ns = {}
exec(open(CELLS_PY, encoding='utf-8').read(), ns)
nb = json.load(open(SRC, encoding='utf-8'))

def lines(s):
    L = s.split('\n')
    return [l + '\n' for l in L[:-1]] + [L[-1]]

for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = []; c['execution_count'] = None
    c.get('metadata', {}).pop('id', None)

def rep_any(old, new, kind=None):
    # 在「剛好一格」裡把 old 換成 new；找不到或不只一格就停下來（避免底稿改版後默默沒換到）
    hit = [i for i, c in enumerate(nb['cells']) if old in ''.join(c['source']) and (kind is None or c['cell_type'] == kind)]
    assert len(hit) == 1, (old[:60], hit)
    s = ''.join(nb['cells'][hit[0]]['source']); assert s.count(old) == 1, old[:60]
    nb['cells'][hit[0]]['source'] = lines(s.replace(old, new))

# ---- 標題格 ----
rep_any('| **13** | **延伸（本檔新增）**：4 類 → 7 類，加入 `person`、`bird`、`vehicle`（見 `plan_extend_classes.md`） |',
        '| 13 | 延伸：4 類 → 7 類，加入 `person`、`bird`、`vehicle`（見 `plan_extend_classes.md`） |\n'
        '| 14 | v10：依老師對 v9 的回饋改善車、鳥、鴕鳥：E0 基準重跑 → E1 人工修正新三類標註 → E2 加入 COCO 擴增資料（見 `plan_v10_car_bird_ostrich.md`） |')
rep_any('資料集：**African Wildlife**（Bianca Ferreira, Kaggle；Ultralytics YOLO 格式整理版）\n'
        '4 類：`buffalo` 水牛、`elephant` 大象、`rhino` 犀牛、`zebra` 斑馬，共 1,504 張（train 1052 / val 225 / test 227）',
        '資料集：**African Wildlife**（Bianca Ferreira, Kaggle；Ultralytics YOLO 格式整理版，CC BY 4.0）\n'
        '4 類：`buffalo` 水牛、`elephant` 大象、`rhino` 犀牛、`zebra` 斑馬，共 1,463 張（train 1027 / val 220 / test 216；Ultralytics 版已去除重複照片）\n'
        '第 14 節的擴增資料：COCO 2017 train（標註 CC BY 4.0，照片依各自的 Flickr 授權）')
rep_any('| 5 | **自動標註品質**：與原始人工標註比對（報告用數字） |', '| 5 | **自動標註品質**：與原始人工標註比對 |')

# ---- 第 0 節：所有可調的設定與重做開關集中在這格 ----
rep_any("FOLDER_CLASS = {'1': 0, '2': 1, '3': 2, '4': 3}             # 檔名開頭 1~4 = 原始資料夾 = 圖中主要動物",
        "FOLDER_CLASS = {'1': 0, '2': 1, '3': 2, '4': 3}             # 檔名開頭 1~4 = 原始資料夾 = 圖中主要動物\n"
        "\n"
        "# ---- 延伸：新三類（第 13 節）----\n"
        "EXT_CONF     = 0.25          # 新類別自動標註的信心度門檻（偵測結果以 0.10 快取，改這裡不必重跑偵測）\n"
        "EXT_SPOT     = 20            # test 中沒有任何候選框的圖，隨機抽幾張快速掃過（估計漏網之魚）\n"
        "BASE_EXP     = 'auto_manual' # 對照的 4 類基準（第 9 節）；若沒有匯入人工修正，改成 'auto_only'\n"
        "\n"
        "# ---- v10（第 14 節）----\n"
        "V10_RUN      = ['E0', 'E1', 'E2']   # 14-4 要訓練的組別（已訓練完的會略過）\n"
        "V10_SEEDS    = [0]           # 每組跑哪些 seed；要補 seed 1 時改成 [0, 1]（已完成的會略過）\n"
        "V10_LR0      = 0.005         # Part 3 選出的學習率\n"
        "V10_CKPT     = 'last.pt'     # 14-5 用哪個權重評估：last.pt（第 30 輪，三組一致）\n"
        "REVIEW_BIRD_CONF = 0.10      # E1 審查包：鳥另外放入信心度 0.10～0.25 的候選框；人、車只放 ≥ EXT_CONF\n"
        "\n"
        "# ---- 重做開關：已完成的人工流程，預設 False；只有結果 zip 遺失或要整批重做時才改 True（輸出到帶時間的新資料夾，不覆蓋舊檔）----\n"
        "REDO_REVIEW_4CLS = False     # 第 7 節：匯出 4 類人工檢查工作包（結果：corrected_labels.zip）\n"
        "REDO_TEST_REVIEW = False     # 13-3：匯出 test 新三類確認包（結果：ext_test_answers.zip）\n"
        "REDO_V10_REVIEW  = False     # 14-2：匯出 E1 新三類審查包（結果：v10_train_corrections.zip）", 'code')
for l in ["EXT_CONF     = 0.25      # 新類別自動標註的信心度門檻（偵測結果以 0.10 快取，改這裡不必重跑偵測）\n",
          "EXT_SPOT     = 20        # test 中沒有任何候選框的圖，隨機抽幾張快速掃過（估計漏網之魚）\n",
          "BASE_EXP     = 'auto_manual'   # 對照的 4 類基準（第 9 節）；若沒有匯入人工修正，改成 'auto_only'\n"]:
    rep_any(l, '', 'code')   # 13-1 的設定移到第 0 節

# ---- 第 2 節：讀取資料集。Drive 上沒有時從 Ultralytics 下載，並存一份到 Drive，之後固定用這份 ----
rep_any("Drive 裡找不到時，會自動改從 Ultralytics 下載同一份資料。",
        "Drive 裡找不到時，從 Ultralytics 下載（1,463 張，train 1027 / val 220 / test 216），並存一份到 `DRIVE_BASE/african-wildlife.zip`，之後都用這份。"
        "這樣 Ultralytics 改版也不影響：所有人工標註、test 答案都是對應這個版本的檔名與分割。\n\n"
        "注意：Kaggle 的原始版（`archive.zip`，依動物分資料夾、沒有 train／val／test 分割）不能直接用，分割不同，人工標註會對不上。", 'markdown')
rep_any("""        zipfile.ZipFile(f'{SRC_DIR}.zip').extractall(LOCAL_DATA)
    else:
        print(f'在 {SRC_DIR} 找不到資料集，改從 Ultralytics 下載')
        !wget -q -O {WORKDIR}/african-wildlife.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip
        zipfile.ZipFile(f'{WORKDIR}/african-wildlife.zip').extractall(LOCAL_DATA)""",
"""        print(f'解壓 Drive 上的資料集：{SRC_DIR}.zip')
        zipfile.ZipFile(f'{SRC_DIR}.zip').extractall(LOCAL_DATA)
    else:
        _have = os.listdir(SRC_DIR) if USE_DRIVE and os.path.isdir(SRC_DIR) else []
        print(f'Drive 上沒有 YOLO 格式的資料集（{SRC_DIR} 底下沒有 images/train，也沒有 {SRC_DIR}.zip；目前有：{_have}）')
        print('→ 從 Ultralytics 下載')
        !wget -q -O {WORKDIR}/african-wildlife.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip
        zipfile.ZipFile(f'{WORKDIR}/african-wildlife.zip').extractall(LOCAL_DATA)
        if USE_DRIVE:
            shutil.copy(f'{WORKDIR}/african-wildlife.zip', f'{SRC_DIR}.zip')
            print(f'已存一份到 {SRC_DIR}.zip，之後都用這份（不受 Ultralytics 改版影響）')""", 'code')
rep_any("""print(f'資料集位置：{DATA_ROOT}')
print(df.split.value_counts().reindex(['train', 'val', 'test']).to_string())""",
"""print(f'資料集位置：{DATA_ROOT}')
print(df.split.value_counts().reindex(['train', 'val', 'test']).to_string())
EXPECTED_SPLIT = {'train': 1027, 'val': 220, 'test': 216}   # v9、v10 使用的版本（所有人工標註、test 答案都對應這個版本）
if df.split.value_counts().to_dict() != EXPECTED_SPLIT:
    print(f'⚠️ 資料集張數和 v9、v10 使用的版本 {EXPECTED_SPLIT} 不同：分數不能和之前比較，人工標註也可能對不上')""", 'code')

# ---- 第 6 節 train()：已有權重時絕不默默重訓（舊結果曾因 results.txt 不見而被覆蓋）；RETRAIN 改成整個資料夾改名保留，不刪除 ----
rep_any("""    if exp in RETRAIN and os.path.exists(run) and exp not in RETRAINED:
        print(f'🗑 依 RETRAIN 設定刪除舊的 {name}，重新訓練')
        shutil.rmtree(run, ignore_errors=True); RETRAINED.add(exp)
        for f in glob.glob(f'{SAVE_ROOT}/pred_{name}.json'): os.remove(f)
    done = sum(1 for _ in open(f'{run}/results.txt')) if os.path.exists(f'{run}/results.txt') else 0
""", """    if exp in RETRAIN and os.path.exists(run) and exp not in RETRAINED:
        _old = time.strftime('%Y%m%d-%H%M%S')
        print(f'依 RETRAIN 設定重新訓練 {name}：舊資料夾改名為 {name}_old_{_old} 保留')
        shutil.move(run, f'{run}_old_{_old}'); RETRAINED.add(exp)
        for f in glob.glob(f'{SAVE_ROOT}/pred_{name}.json'): shutil.move(f, f[:-5] + f'_old_{_old}.json')
    done = train_progress(run, name)
""", 'code')
rep_any("""def train(data_yaml, exp):
    cfg, weights, hyp = CFG[MODEL]""", """import time
def train_progress(run, name):
    # 已訓練幾個 epoch（results.txt 的行數）。資料夾裡已經有權重、卻沒有 results.txt 時，不能當成「沒訓練過」：
    # results.png 只在訓練跑完時產生，有它就視為已完成；連它也沒有就停下來，絕不默默重訓覆蓋舊權重
    if os.path.exists(f'{run}/results.txt'):
        return sum(1 for _ in open(f'{run}/results.txt'))
    if os.path.exists(f'{run}/weights/best.pt') or os.path.exists(f'{run}/weights/last.pt'):
        if os.path.exists(f'{run}/results.png'):
            print(f'⚠️ {name} 的 results.txt 不見了；資料夾裡有 results.png（訓練跑完才會產生），視為已訓練完成')
            return EPOCHS
        raise RuntimeError(f'{name} 已有權重檔，但沒有 results.txt 可判斷訓練進度。為了不覆蓋舊結果，不自動重新訓練，'
                           '請把這段訊息貼回來')
    return 0

def set_aside_incomplete(run, name):
    # 從頭訓練前，資料夾必須是空的：YOLOv7 會把新紀錄「接在」舊的 results.txt 後面（曾因此把中斷的 18 輪和新的 30 輪混在一起，誤判成崩潰）。
    # 上次中斷時 results.txt 已寫進 Drive、last.pt 卻沒有，就無法接續、只能從頭訓練：舊資料夾改名保留，不刪除
    if os.path.exists(run):
        old = f'{run}_incomplete_{time.strftime("%Y%m%d-%H%M%S")}'
        print(f'⚠️ {name} 有上次沒跑完的紀錄，但沒有可接續的 last.pt：舊資料夾改名為 {os.path.basename(old)} 保留，從頭訓練')
        shutil.move(run, old)

def train(data_yaml, exp):
    cfg, weights, hyp = CFG[MODEL]""", 'code')
rep_any("""    else:
        !python train.py --workers 2 --device {DEVICE} --batch-size {BATCH} --data "{data_yaml}" \\
            --img {IMG_SIZE} {IMG_SIZE} --cfg {cfg} --weights {weights} --hyp {hyp} \\""", """    else:
        set_aside_incomplete(run, name)
        !python train.py --workers 2 --device {DEVICE} --batch-size {BATCH} --data "{data_yaml}" \\
            --img {IMG_SIZE} {IMG_SIZE} --cfg {cfg} --weights {weights} --hyp {hyp} \\""", 'code')

# ---- 不在 notebook 裡寫「報告可用」：報告要用什麼，記在 report/docs/ ----
rep_any('# 規則找錯的效果（用原始標註驗證，報告可用）', '# 規則找錯的效果（用原始標註驗證）', 'code')
rep_any('### 人工修正品質（報告可用）', '### 人工修正品質', 'markdown')
rep_any('# 人工確認的結果：COCO 候選框有多少被保留／改類別／刪掉，另外補了多少框（報告可用）',
        '# 人工確認的結果：COCO 候選框有多少被保留／改類別／刪掉，另外補了多少框', 'code')
rep_any("print(f'抽查 {len(sp)} 張沒有候選框的 test 圖，其中 {len(hit)} 張有新類別目標（{len(hit)/len(sp):.0%}）：{hit}')",
        "print(f'抽查 {len(sp)} 張沒有候選框的 test 圖，其中 {len(hit)} 張有新類別目標（{len(hit)/len(sp):.0%}）' + (f'：{hit}' if hit else ''))", 'code')

for t, s in ns['CELLS']:
    cell = {'cell_type': t, 'metadata': {}, 'source': lines(s)}
    if t == 'code': cell.update(outputs=[], execution_count=None)
    nb['cells'].append(cell)

# ---- 已完成的匯出：保留成「有開關、預設不執行」的格（Drive 清空或要重做人工標註時才需要）----
def find(prefix, kind):
    hit = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == kind and ''.join(c['source']).startswith(prefix)]
    assert len(hit) == 1, (prefix, hit); return hit[0]
def indent(code): return '\n'.join(('    ' + l) if l.strip() else l for l in code.split('\n'))

# 第 7 節：實際使用的是「依人數切分工作包」那格；另一格（單一檢查包）早已被它取代，空標題一併移除
i30 = find('# ===== 依人數切分工作包', 'code')
old30 = ''.join(nb['cells'][i30]['source'])
code30 = '\n'.join(l[2:] if l.startswith('# ') else ('' if l == '#' else l) for l in old30[old30.index('# TEAM = '):].split('\n'))
code30 = code30.replace("WORK_DIR = f'{WORKDIR}/work_packages'", "WORK_DIR = f'{WORKDIR}/work_packages_{_st}'")
code30 = code30.replace("PKG_DIR  = f'{SAVE_ROOT}/work_packages'", "PKG_DIR  = f'{SAVE_ROOT}/work_packages_{_st}'   # 帶時間的新資料夾，不覆蓋原本那一版")
code30 = code30.replace('rows = []', 'rows_wp = []').replace('rows.append(', 'rows_wp.append(').replace('pd.DataFrame(rows)', 'pd.DataFrame(rows_wp)')
assert "work_packages_{_st}'" in code30 and 'rows_wp' in code30 and '\n# ' not in code30
nb['cells'][i30]['source'] = lines(
    '# ===== 7-匯出 人工檢查工作包（預設不執行）=====\n'
    'if not REDO_REVIEW_4CLS:\n'
    "    print('略過：4 類人工檢查包已修正完，結果在 corrected_labels.zip。要重做時把第 0 節的 REDO_REVIEW_4CLS 改成 True')\n"
    'else:\n'
    '    import time\n'
    "    _st = time.strftime('%Y%m%d-%H%M%S')\n"
    + indent(code30.rstrip('\n')))
nb['cells'][find('### 匯出人工檢查包', 'markdown')]['source'] = lines(
    '### 匯出人工檢查工作包（預設不執行）\n\n'
    '人工修正的結果在 Drive 的 `wildlife_yolov7/corrected_labels.zip`，第 8 節會自動匯入。\n\n'
    '**什麼時候要執行下一格**：`corrected_labels.zip` 遺失、或要整批重標時，把第 0 節的 `REDO_REVIEW_4CLS` 改成 `True`。'
    '工作包依人數切分（stage1 犀牛、stage2 其他動物的規則 1、2），每人一個 zip，輸出到**帶時間的新資料夾**，不會覆蓋任何舊檔。\n'
    '注意：工作包是在第 2 節加入「刪除重複照片」之前匯出的，所以重做時每人分到的照片會和原本那一版不同。')
drop = [find('# REVIEW_DIR = ', 'code'), find('###\n 匯出組員需要標註的資料', 'markdown'),
        find('## 12. 報告建議', 'markdown'), find('### 13-7 報告時要註明的限制', 'markdown')]   # 報告相關的筆記移到 report/docs/notebook_report_notes.md

# 13-3：cand／spot 清單照常計算；匯出 test 確認包改成有開關
i51 = find("tst  = df[df.split == 'test']", 'code')
src = ''.join(nb['cells'][i51]['source'])
keep, exp51 = src[:src.index('\nEXT_REVIEW_DIR')].rstrip('\n'), src[src.index('EXT_REVIEW_DIR'):]
exp51 = exp51.replace("EXT_REVIEW_DIR = f'{WORKDIR}/review_package_ext'", "EXT_REVIEW_DIR = f'{WORKDIR}/review_package_ext_{_st}'")
exp51 = exp51.replace("zip_path = shutil.make_archive(f'{SAVE_ROOT}/review_package_ext', 'zip', EXT_REVIEW_DIR)",
                      "zip_path = shutil.make_archive(f'{SAVE_ROOT}/review_package_ext_{_st}', 'zip', EXT_REVIEW_DIR)   # 帶時間的新 zip，不覆蓋舊檔")
assert "review_package_ext_{_st}'" in exp51 and "review_package_ext_{_st}', 'zip'" in exp51
nb['cells'][i51]['source'] = lines(
    keep + '\n\n'
    '# 匯出 test 確認包（預設不執行）\n'
    'if not REDO_TEST_REVIEW:\n'
    "    print('略過匯出：test 答案已複核完，結果在 ext_test_answers.zip。要重做時把第 0 節的 REDO_TEST_REVIEW 改成 True')\n"
    'else:\n'
    '    import time\n'
    "    _st = time.strftime('%Y%m%d-%H%M%S')\n"
    + indent(exp51.rstrip('\n')))
nb['cells'][find('### 13-3 匯出 test 人工確認包', 'markdown')]['source'] = lines(
    '### 13-3 test 確認清單（匯出確認包預設不執行）\n\n'
    '這格一定會建立兩份清單：`cand`（有新三類候選框的 test 圖）、`spot`（從沒有候選框的 test 圖抽查的 `EXT_SPOT` 張），13-4 的統計會用到。\n\n'
    '**匯出確認包**只在 `ext_test_answers.zip` 遺失、或要重新確認時才需要：把第 0 節的 `REDO_TEST_REVIEW` 改成 `True`，輸出到**帶時間的新資料夾與新 zip**。\n\n'
    + ''.join(nb['cells'][find('### 13-3 匯出 test 人工確認包', 'markdown')]['source']).split('\n', 2)[2])
nb['cells'] = [c for i, c in enumerate(nb['cells']) if i not in drop]
nb['metadata'].pop('widgets', None)
json.dump(nb, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ---- 版本備份：每次產生 notebook，另存一份帶時間的副本，並在 CHANGELOG 記下改了什麼 ----
vdir = os.path.join(os.path.dirname(os.path.abspath(OUT)), 'notebook_versions')
os.makedirs(vdir, exist_ok=True)
st = time.strftime('%Y%m%d-%H%M%S')
snap = os.path.join(vdir, f'{os.path.splitext(os.path.basename(OUT))[0]}_{st}.ipynb')
shutil.copy(OUT, snap)
with open(os.path.join(vdir, 'CHANGELOG.md'), 'a', encoding='utf-8') as f:
    f.write(f'- {st}　{os.path.basename(snap)}：{NOTE}\n')
print('cells:', len(nb['cells']), '| 版本備份：', snap)
