# -*- coding: utf-8 -*-
"""Bootstrap CI for the COCO val2017 vehicle supplement.

Only the vehicle class is scored: class-6 predictions are matched against the
COCO car/truck ground truth, with the same greedy per-image matching as test.py.
"""
import json
import os
import sys

import numpy as np

# 路徑：資料夾預設與本腳本相同，可用環境變數覆寫
#   WILDLIFE_DATA  放 dataset/、preds/、test_gt/、coco/、coco_vehicle/ 的資料夾
#   YOLOV7_DIR     YOLOv7 官方程式碼（commit a207844）
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WILDLIFE_DATA", HERE)
YOLOV7 = os.environ.get("YOLOV7_DIR", os.path.join(HERE, "yolov7"))
REPO = YOLOV7
BASE = os.path.join(DATA, "coco_vehicle")
SEL = os.path.join(BASE, "selected.json")
PRED = os.path.join(BASE, "preds")
OUT = os.path.join(DATA, "results")
VEH = 6
IOUV = np.linspace(0.5, 0.95, 10)
B = 1000
SEED = 42

sys.path.insert(0, REPO)
import utils.general  # noqa: E402,F401
from utils.metrics import ap_per_class  # noqa: E402

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid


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
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-16)


def load_gt():
    sel = json.load(open(SEL, encoding="utf-8"))
    gt = {}
    for v in sel.values():
        if v.get("duplicate_of_wildlife"):
            continue
        W, H = v["width"], v["height"]
        boxes = np.array(v["vehicle_boxes"], float).reshape(-1, 4).copy()
        boxes[:, :2] += boxes[:, 2:] / 2   # COCO bbox 是左上角 [x, y, w, h]，轉成中心點
        boxes[:, [0, 2]] /= W
        boxes[:, [1, 3]] /= H
        gt[os.path.splitext(v["file_name"])[0]] = xywh2xyxy(boxes)
    return gt


def load_preds(run):
    d = os.path.join(PRED, run, "labels")
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in os.listdir(d):
        if not fn.endswith(".txt"):
            continue
        a = np.loadtxt(os.path.join(d, fn), ndmin=2)
        if a.size == 0:
            continue
        a = a[a[:, 0] == VEH]
        a = a[(a[:, 3] > 0) & (a[:, 4] > 0)]  # drop degenerate boxes (zero width/height)
        if len(a) == 0:
            continue
        a = a[np.argsort(-a[:, 5])]
        out[os.path.splitext(fn)[0]] = (xywh2xyxy(a[:, 1:5]), a[:, 5])
    return out


def per_image(gt, preds):
    items = []
    for stem in sorted(gt):
        g = gt[stem]
        p, c = preds.get(stem, (np.zeros((0, 4)), np.array([])))
        correct = np.zeros((len(p), 10), bool)
        if len(p) and len(g):
            ious = box_iou(p, g)
            best_iou, best_id = ious.max(1), ious.argmax(1)
            detected = set()
            for j in np.where(best_iou > IOUV[0])[0]:
                d = int(best_id[j])
                if d in detected:
                    continue
                detected.add(d)
                correct[j] = best_iou[j] > IOUV
                if len(detected) == len(g):
                    break
        items.append((correct, c, np.full(len(p), VEH), np.full(len(g), VEH)))
    return items


def ap_of(items, idx):
    picked = [items[i] for i in idx]
    correct = np.concatenate([x[0] for x in picked])
    conf = np.concatenate([x[1] for x in picked])
    pc = np.concatenate([x[2] for x in picked])
    tc = np.concatenate([x[3] for x in picked])
    if len(conf) == 0:
        return np.nan, np.nan
    _, _, ap, _, _ = ap_per_class(correct, conf, pc, tc)
    return float(ap.mean()), float(ap[:, 0].mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    gt = load_gt()
    n = len(gt)
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    res = {"n_images": n, "n_gt_boxes": int(sum(len(v) for v in gt.values())), "runs": {}}
    stats = {}
    for run in ("E0_s0", "E2v3_s0"):
        preds = load_preds(run)
        if not preds:
            print("skip", run)
            continue
        items = per_image(gt, preds)
        stats[run] = items
        p95, p50 = ap_of(items, np.arange(n))
        vals = np.array([ap_of(items, idx)[0] for idx in boots])
        res["runs"][run] = {"ap5095": p95, "ap50": p50,
                            "ci": [p95, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]}
        print(f"{run}: vehicle AP50-95 {p95:.4f} CI [{np.nanpercentile(vals, 2.5):.4f}, {np.nanpercentile(vals, 97.5):.4f}]  AP50 {p50:.4f}")
    if "E0_s0" in stats and "E2v3_s0" in stats:
        diffs = np.array([ap_of(stats["E2v3_s0"], i)[0] - ap_of(stats["E0_s0"], i)[0] for i in boots])
        point = ap_of(stats["E2v3_s0"], np.arange(n))[0] - ap_of(stats["E0_s0"], np.arange(n))[0]
        res["paired_E2v3_minus_E0"] = [float(point), float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))]
        print(f"paired E2v3-E0: {point:+.4f} CI [{np.nanpercentile(diffs, 2.5):+.4f}, {np.nanpercentile(diffs, 97.5):+.4f}]")
    with open(os.path.join(OUT, "coco_vehicle_ci.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(OUT, "coco_vehicle_ci.json"))


if __name__ == "__main__":
    main()
