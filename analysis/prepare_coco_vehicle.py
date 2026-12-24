# -*- coding: utf-8 -*-
"""Build a COCO val2017 vehicle supplement for the v10 models.

- selects every val2017 image that has at least one non-crowd car/truck box
- keeps the GT vehicle boxes (normalized) and marks the tiny "same condition" subset
  (images that also contain elephant/zebra/giraffe, matching the ext_coco filter)
- downloads only those images (no COCO image archive needed)
- afterwards de-duplicates against the African Wildlife images by dHash (distance 0)
"""
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image

# 路徑：資料夾預設與本腳本相同，可用環境變數覆寫
#   WILDLIFE_DATA  放 dataset/、preds/、test_gt/、coco/、coco_vehicle/ 的資料夾
#   YOLOV7_DIR     YOLOv7 官方程式碼（commit a207844）
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WILDLIFE_DATA", HERE)
YOLOV7 = os.environ.get("YOLOV7_DIR", os.path.join(HERE, "yolov7"))
ANN = os.path.join(DATA, "coco", "annotations", "instances_val2017.json")
WILD_IMG = os.path.join(DATA, "dataset", "images")
OUT = os.path.join(DATA, "coco_vehicle")
IMG_DIR = os.path.join(OUT, "images")
URL = "http://images.cocodataset.org/val2017/{name}"


def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    d = json.load(open(ANN, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {i["id"]: i for i in d["images"]}
    veh = {"car", "truck"}
    animals = {"elephant", "zebra", "giraffe"}

    boxes = collections.defaultdict(list)
    classes = collections.defaultdict(set)
    for a in d["annotations"]:
        name = cats[a["category_id"]]
        classes[a["image_id"]].add(name)
        if a.get("iscrowd"):
            continue
        if name in veh:
            boxes[a["image_id"]].append(a["bbox"])

    selected = {}
    for iid, bb in boxes.items():
        im = imgs[iid]
        selected[str(iid)] = {
            "file_name": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "vehicle_boxes": bb,
            "has_savanna_animal": bool(classes[iid] & animals),
        }
    print("selected images", len(selected), "vehicle boxes", sum(len(v["vehicle_boxes"]) for v in selected.values()))
    print("same-condition subset (animal+vehicle)", sum(v["has_savanna_animal"] for v in selected.values()))

    # download
    todo = [v["file_name"] for v in selected.values() if not os.path.exists(os.path.join(IMG_DIR, v["file_name"]))]

    def get(name):
        for _ in range(3):
            try:
                r = requests.get(URL.format(name=name), timeout=30)
                if r.status_code == 200:
                    with open(os.path.join(IMG_DIR, name), "wb") as f:
                        f.write(r.content)
                    return name, True
            except Exception:
                pass
        return name, False

    with ThreadPoolExecutor(max_workers=8) as ex:
        done = list(ex.map(get, todo))
    print("downloaded", sum(ok for _, ok in done), "failed", [n for n, ok in done if not ok][:5])

    # dHash de-dup against the African Wildlife images
    wild = []
    for split in ("train", "val", "test"):
        p = os.path.join(WILD_IMG, split)
        wild += [os.path.join(p, f) for f in os.listdir(p)]
    wild_h = np.stack([dhash(p) for p in wild])
    dup = []
    for iid, v in selected.items():
        p = os.path.join(IMG_DIR, v["file_name"])
        if not os.path.exists(p):
            continue
        h = dhash(p)
        dist = (wild_h != h).sum(1).min()
        v["wildlife_min_hamming"] = int(dist)
        if dist == 0:
            dup.append(iid)
    for iid in dup:
        selected[iid]["duplicate_of_wildlife"] = True
    print("exact duplicates (dHash distance 0) vs African Wildlife:", len(dup))

    with open(os.path.join(OUT, "selected.json"), "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=1)
    keep = [v for v in selected.values() if not v.get("duplicate_of_wildlife")]
    print("usable images after de-dup", len(keep), "vehicle boxes", sum(len(v["vehicle_boxes"]) for v in keep))


if __name__ == "__main__":
    main()
