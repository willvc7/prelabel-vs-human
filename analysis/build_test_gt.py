# -*- coding: utf-8 -*-
"""Build the v10 test ground truth: base 4-class labels + human-reviewed new 3-class answers.

Mirrors section 13-4 of the v10 notebook:
- answer files may contain all 7 classes, but only the new three (person, bird, vehicle) are kept
- the base labels stay authoritative for the original four classes
"""
import collections
import json
import os
import re
import zipfile

# 路徑：資料夾預設與本腳本相同，可用環境變數覆寫
#   WILDLIFE_DATA  放 dataset/、preds/、test_gt/、coco/、coco_vehicle/ 的資料夾
#   YOLOV7_DIR     YOLOv7 官方程式碼（commit a207844）
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WILDLIFE_DATA", HERE)
YOLOV7 = os.environ.get("YOLOV7_DIR", os.path.join(HERE, "yolov7"))
BASE_LABELS = os.path.join(DATA, "dataset", "labels", "test")
ANSWERS_ZIP = os.environ.get("ANSWERS_ZIP", os.path.join(HERE, "..", "human_labels", "ext_test_answers.zip"))
OUT = os.path.join(DATA, "test_gt")
NAMES = ["buffalo", "elephant", "rhino", "zebra", "person", "bird", "vehicle"]
NEW = {"person", "bird", "vehicle"}

norm = lambda s: re.sub(r"[^0-9a-z]+", "-", s.lower()).strip("-")
rf_name = re.compile(r"^(.*)_(jpe?g|png|bmp)\.rf\.[0-9a-f]+$", re.I)


def class_table(z, folder):
    p = f"{folder}/classes.txt"
    if p in z.namelist():
        return [l.strip() for l in z.read(p).decode("utf-8").splitlines() if l.strip()]
    return NAMES


def main():
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    stems = {os.path.splitext(f)[0]: f for f in os.listdir(BASE_LABELS) if f.endswith(".txt")}
    by_stem = {norm(s): s for s in stems}
    merged = {}
    stats = collections.Counter()
    answer_images = set()

    with zipfile.ZipFile(ANSWERS_ZIP) as z:
        tables = {d: class_table(z, d) for d in ("1_candidates", "2_spot_check")}
        for n in z.namelist():
            if not n.endswith(".txt") or os.path.basename(n) == "classes.txt":
                continue
            folder = n.split("/")[0]
            table = tables[folder]
            raw = os.path.splitext(os.path.basename(n))[0]
            m = rf_name.match(raw)
            stem = m.group(1) if m else raw
            if norm(stem) not in by_stem:
                stats["unmatched"] += 1
                continue
            image = by_stem[norm(stem)]
            answer_images.add(image)
            items = []
            for ln in z.read(n).decode("utf-8").splitlines():
                p = ln.split()
                if len(p) < 5:
                    continue
                k = int(float(p[0]))
                name = table[k] if k < len(table) else None
                if name not in NAMES:
                    stats["bad_class"] += 1
                    continue
                if name not in NEW:
                    stats["original_class_ignored"] += 1
                    continue
                items.append((NAMES.index(name), *map(float, p[1:5])))
            merged[image] = items
            stats["answer_images"] += 1
            stats["new_boxes"] += len(items)

    gt = {}
    for stem, fn in stems.items():
        base = []
        with open(os.path.join(BASE_LABELS, fn), encoding="utf-8") as f:
            for ln in f:
                p = ln.split()
                if len(p) >= 5:
                    base.append((int(float(p[0])), *map(float, p[1:5])))
        new = merged.get(stem, [])
        gt[fn] = base + new
        with open(os.path.join(OUT, "labels", fn), "w", encoding="utf-8") as f:
            for k, x, y, w, h in gt[fn]:
                f.write(f"{k} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        stats["base_boxes"] += len(base)
        stats["merged_boxes"] += len(gt[fn])

    with open(os.path.join(OUT, "gt.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in gt.items()}, f)
    print(dict(stats))
    print("images", len(gt), "answer images", len(answer_images))


if __name__ == "__main__":
    main()
