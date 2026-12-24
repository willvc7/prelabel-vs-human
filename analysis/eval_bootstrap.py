# -*- coding: utf-8 -*-
"""Bootstrap confidence intervals for the v10 test metrics.

Uses the same per-image matching as YOLOv7 test.py (greedy by confidence,
one target per prediction) and the same ap_per_class function, so the point
estimates are comparable to the numbers in the project report.
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

if not hasattr(np, "trapz"):  # numpy >= 2.0 removed the alias used by YOLOv7
    np.trapz = np.trapezoid

# 路徑：資料夾預設與本腳本相同，可用環境變數覆寫
#   WILDLIFE_DATA  放 dataset/、preds/、test_gt/、coco/、coco_vehicle/ 的資料夾
#   YOLOV7_DIR     YOLOv7 官方程式碼（commit a207844）
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WILDLIFE_DATA", HERE)
YOLOV7 = os.environ.get("YOLOV7_DIR", os.path.join(HERE, "yolov7"))
REPO = YOLOV7
GT = os.path.join(DATA, "test_gt", "gt.json")
PRED_ROOT = os.path.join(DATA, "preds")
OUT = os.path.join(DATA, "results")
sys.path.insert(0, REPO)
import utils.general  # noqa: E402,F401  (import first to avoid the metrics<->general circular import)
from utils.metrics import ap_per_class  # noqa: E402

NAMES = ["buffalo", "elephant", "rhino", "zebra", "person", "bird", "vehicle"]
EXPERIMENTS = ["E0", "E1", "E2v3"]
RUN_RE = re.compile(r"^(E0|E1|E2v3)_s(\d+)$")
# 同一個 seed 內的配對比較：後者減前者
PAIRS = [("E0", "E1"), ("E1", "E2v3"), ("E0", "E2v3")]
IOUV = np.linspace(0.5, 0.95, 10)
B = 1000
SEED = 42


def xywh2xyxy(b):
    x, y, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-16)


def load_gt():
    gt = json.load(open(GT, encoding="utf-8"))
    out = {}
    for fn, boxes in gt.items():
        arr = np.array(boxes, dtype=float).reshape(-1, 5)
        arr = arr[(arr[:, 3] > 0) & (arr[:, 4] > 0)]
        out[os.path.splitext(fn)[0]] = (arr[:, 0].astype(int), xywh2xyxy(arr[:, 1:5]))
    return out


def load_preds(run):
    d = os.path.join(PRED_ROOT, run, "labels")
    out = {}
    for fn in os.listdir(d):
        if not fn.endswith(".txt"):
            continue
        arr = np.loadtxt(os.path.join(d, fn), ndmin=2)
        if arr.size == 0:
            continue
        arr = arr[(arr[:, 3] > 0) & (arr[:, 4] > 0)]  # drop degenerate boxes
        if len(arr) == 0:
            continue
        arr = arr[np.argsort(-arr[:, 5])]  # detect.py writes reversed(det); matching must be high-confidence first
        out[os.path.splitext(fn)[0]] = (arr[:, 0].astype(int), xywh2xyxy(arr[:, 1:5]), arr[:, 5])
    return out


def per_image_stats(gt, preds):
    """Return a list of (correct[n,10], conf[n], pred_cls[n], tcls[n]) per image."""
    items = []
    for stem in sorted(gt):
        gt_cls, gt_box = gt[stem]
        if stem in preds:
            p_cls, p_box, p_conf = preds[stem]
        else:
            p_cls, p_box, p_conf = np.array([], int), np.zeros((0, 4)), np.array([])
        correct = np.zeros((len(p_cls), len(IOUV)), dtype=bool)
        if len(gt_cls):
            for c in np.unique(gt_cls):
                ti = np.where(gt_cls == c)[0]
                pi = np.where(p_cls == c)[0]
                if len(pi) == 0:
                    continue
                ious_all = box_iou(p_box[pi], gt_box[ti])
                ious, ids = ious_all.max(1), ious_all.argmax(1)
                detected = set()
                for j in np.where(ious > IOUV[0])[0]:
                    d = int(ids[j])
                    if d in detected:
                        continue
                    detected.add(d)
                    correct[pi[j]] = ious[j] > IOUV
                    if len(detected) == len(ti):
                        break
        items.append((correct, p_conf, p_cls, gt_cls))
    return items


def concat(items, idx):
    picked = [items[i] for i in idx]
    return (
        np.concatenate([p[0] for p in picked]) if picked else np.zeros((0, 10), bool),
        np.concatenate([p[1] for p in picked]) if picked else np.array([]),
        np.concatenate([p[2] for p in picked]) if picked else np.array([]),
        np.concatenate([p[3] for p in picked]) if picked else np.array([]),
    )


def metrics(items, idx):
    correct, conf, pred_cls, tcls = concat(items, idx)
    if len(conf) == 0:
        return dict(map5095=np.nan, map50=np.nan, per_class={}, recall={})
    p, r, ap, f1, ap_class = ap_per_class(correct, conf, pred_cls, tcls)
    return dict(
        map5095=float(ap.mean()),
        map50=float(ap[:, 0].mean()),
        per_class={NAMES[c]: float(ap[i].mean()) for i, c in enumerate(ap_class)},
        precision={NAMES[c]: float(p[i]) for i, c in enumerate(ap_class)},
        recall={NAMES[c]: float(r[i]) for i, c in enumerate(ap_class)},
    )


def find_runs():
    """preds/ 底下所有 <組別>_s<seed>/labels，新的 seed 放進去就會自動納入。"""
    found = []
    for d in os.listdir(PRED_ROOT):
        m = RUN_RE.match(d)
        if m and os.path.isdir(os.path.join(PRED_ROOT, d, "labels")):
            found.append((EXPERIMENTS.index(m.group(1)), int(m.group(2)), d))
    return [d for _, _, d in sorted(found)]


def run_samples(run):
    """一次訓練的點估計與 B 次重抽樣。每個 run 都用同一個亂數種子產生相同的抽樣索引，才能配對比較。"""
    gt = load_gt()
    n = len(gt)
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    items = per_image_stats(gt, load_preds(run))
    return run, n, metrics(items, np.arange(n)), [metrics(items, idx) for idx in boots]


def ci(point, values):
    return [float(point), float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]


def series(point, samples, key):
    """取出某指標的 (點估計, B 次重抽樣)；key 是 map5095、animals4 或類別名稱。"""
    def get(m):
        if key == "map5095":
            return m["map5095"]
        if key == "animals4":
            return np.mean([m["per_class"].get(c, np.nan) for c in NAMES[:4]])
        return m["per_class"].get(key, np.nan)
    return get(point), np.array([get(m) for m in samples])


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = find_runs()
    workers = int(os.environ.get("BOOTSTRAP_WORKERS", "1"))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            done = list(ex.map(run_samples, runs))
    else:
        done = [run_samples(r) for r in runs]
    n = done[0][1]
    data = {run: (point, samples) for run, _, point, samples in done}

    result = {"n_images": n, "n_boot": B, "seed": SEED, "runs": {}}
    for run, (point, samples) in data.items():
        per_class = {}
        for c in NAMES:
            vals = series(point, samples, c)[1]
            if not np.all(np.isnan(vals)):
                per_class[c] = ci(np.nanmean(vals), vals)
        p, v = series(point, samples, "map5095")
        result["runs"][run] = {"point": point, "map5095_ci": ci(p, v), "per_class_ci": per_class}
        print("{}: mAP50-95 {:.4f}  CI [{:.4f}, {:.4f}]".format(run, *ci(p, v)))

    # 配對差值：同一個 seed、同一組 bootstrap 抽樣
    result["paired"] = {}
    seeds = sorted({int(r.split("_s")[1]) for r in runs})
    for sd in seeds:
        for x, y in PAIRS:
            a, b = f"{x}_s{sd}", f"{y}_s{sd}"
            if a in data and b in data:
                (pa, va), (pb, vb) = series(*data[a], "map5095"), series(*data[b], "map5095")
                result["paired"][f"{b}_minus_{a}"] = r = ci(pb - pa, vb - va)
                print("{}-{}: {:+.4f}  CI [{:+.4f}, {:+.4f}]".format(b, a, *r))

    # 跨 seed 平均。image：只重抽測試圖；image_seed：同時重抽 seed（包含換 seed 重新訓練的變異）
    keys = ["map5095", "animals4"] + NAMES
    groups = {e: [r for r in runs if r.split("_s")[0] == e] for e in EXPERIMENTS}
    rng = np.random.default_rng(SEED + 1)
    pick = {e: rng.integers(0, len(g), (B, len(g))) for e, g in groups.items() if g}
    table = {}
    for e in pick:
        for k in keys:
            pv = [series(*data[r], k) for r in groups[e]]
            v = np.stack([x[1] for x in pv], 1)                      # B × seeds
            table[e, k] = (np.mean([x[0] for x in pv]), v.mean(1), np.take_along_axis(v, pick[e], 1).mean(1))
    result["group_mean"] = {e: {"seeds": [int(r.split("_s")[1]) for r in groups[e]],
                                **{k: {"image": ci(table[e, k][0], table[e, k][1]), "image_seed": ci(table[e, k][0], table[e, k][2])}
                                   for k in keys}} for e in pick}
    result["group_diff"] = {}
    for x, y in PAIRS:
        if x in pick and y in pick:
            d = {k: {"image": ci(table[y, k][0] - table[x, k][0], table[y, k][1] - table[x, k][1]),
                     "image_seed": ci(table[y, k][0] - table[x, k][0], table[y, k][2] - table[x, k][2])} for k in keys}
            result["group_diff"][f"{y}_minus_{x}"] = d
            for k in keys:
                print("{}-{} {:9s} {:+.4f}  image [{:+.4f}, {:+.4f}]  image+seed [{:+.4f}, {:+.4f}]".format(y, x, k, *d[k]["image"], *d[k]["image_seed"][1:]))

    with open(os.path.join(OUT, "bootstrap_ci.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(OUT, "bootstrap_ci.json"))


if __name__ == "__main__":
    main()
