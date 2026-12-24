# -*- coding: utf-8 -*-
"""Build the data for the demo's test-set evaluation view.

Reads the ground truth (test_gt/gt.json), the official 640-input predictions
of each run (preds/<run>/labels/*.txt, YOLO format + confidence) and the
test images, and writes:

    eval/data.json      ground truth + predictions for every run
    eval/images/*.jpg   test images, longest side 640 px

Usage:
    python build_eval_data.py <analysis_dir> <demo_dir>
"""
import json
import os
import re
import sys

import cv2

NAMES = ["buffalo", "elephant", "rhino", "zebra", "person", "bird", "vehicle"]
EXPERIMENTS = ["E0", "E1", "E2v3"]          # 顯示順序
RUN_RE = re.compile(r"^(E0|E1|E2v3)_s(\d+)$")


def find_runs(analysis):
    """自動找出 preds/<組別>_s<seed>/labels，新的 seed 跑完放進去即可，不用改程式。"""
    found = []
    for d in os.listdir(os.path.join(analysis, "preds")):
        m = RUN_RE.match(d)
        if m and os.path.isdir(os.path.join(analysis, "preds", d, "labels")):
            found.append((EXPERIMENTS.index(m.group(1)), int(m.group(2)), d, m.group(1)))
    return {d: f"{exp} · seed {seed}" for _, seed, d, exp in sorted(found)}
MAX_SIDE = 640


def safe_name(stem):
    return re.sub(r"[^0-9A-Za-z_-]+", "_", stem).strip("_")




def main():
    analysis, demo = sys.argv[1], sys.argv[2]
    out_img = os.path.join(demo, "eval", "images")
    os.makedirs(out_img, exist_ok=True)

    gt = json.load(open(os.path.join(analysis, "test_gt", "gt.json"), encoding="utf-8"))
    stems = sorted(os.path.splitext(k)[0] for k in gt)
    img_dir = os.path.join(analysis, "dataset", "images", "test")

    images = []
    for stem in stems:
        src = os.path.join(img_dir, stem + ".jpg")
        im = cv2.imread(src)
        assert im is not None, src
        h, w = im.shape[:2]
        s = min(1.0, MAX_SIDE / max(h, w))
        if s < 1:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        name = safe_name(stem) + ".jpg"
        cv2.imwrite(os.path.join(out_img, name), im, [cv2.IMWRITE_JPEG_QUALITY, 76])
        boxes = []
        for c, x, y, bw, bh in gt[stem + ".txt"]:
            if bw > 0 and bh > 0:                      # same filter as eval_bootstrap.py
                boxes.append([int(c), x, y, bw, bh])        # 原始 xywh，轉換在 JS 端做，與 Python 算式相同
        images.append({"id": stem, "file": name, "w": im.shape[1], "h": im.shape[0], "gt": boxes})

    runs = {}
    for run, label in find_runs(analysis).items():
        d = os.path.join(analysis, "preds", run, "labels")
        preds = []
        n = 0
        for stem in stems:
            f = os.path.join(d, stem + ".txt")
            rows = []
            if os.path.exists(f):
                for line in open(f, encoding="utf-8"):
                    p = line.split()
                    if len(p) != 6:
                        continue
                    c, x, y, bw, bh, conf = int(p[0]), *map(float, p[1:])
                    if bw > 0 and bh > 0:
                        rows.append([c, conf, x, y, bw, bh])
            rows.sort(key=lambda r: -r[1])
            n += len(rows)
            preds.append(rows)
        runs[run] = {"label": label, "preds": preds}
        print(f"{run}: {n} predictions")

    data = {"names": NAMES, "images": images, "runs": runs}
    path = os.path.join(demo, "eval", "data.json")
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"saved {path}: {os.path.getsize(path) / 1e6:.2f} MB, {len(images)} images")


if __name__ == "__main__":
    main()
