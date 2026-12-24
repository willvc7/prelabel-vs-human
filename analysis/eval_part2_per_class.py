"""四類模型（期末報告 Part 2）在測試集上的各類 AP，規則同 eval_bootstrap.py；答案為原始四類標註。"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_bootstrap as eb  # 路徑設定（WILDLIFE_DATA、YOLOV7_DIR）同 eval_bootstrap.py
eb.NAMES = ["buffalo", "elephant", "rhino", "zebra"]
eb.PRED_ROOT = os.path.join(eb.DATA, "preds_part2")   # test.py --save-txt --save-conf --no-trace 的輸出
lab = os.path.join(eb.DATA, "dataset", "labels", "test")
gt = {}
for fn in os.listdir(lab):
    a = np.loadtxt(os.path.join(lab, fn), ndmin=2).reshape(-1, 5)
    gt[os.path.splitext(fn)[0]] = (a[:, 0].astype(int), eb.xywh2xyxy(a[:, 1:5]))
n = len(gt); rng = np.random.default_rng(42); boots = [rng.integers(0, n, n) for _ in range(1000)]
items = {r: eb.per_image_stats(gt, eb.load_preds(r)) for r in ["auto_only", "auto_manual", "auto_simfix"]}
out = {"n_images": n}
for r, it in items.items():
    m = eb.metrics(it, np.arange(n)); out[r] = {"map5095": m["map5095"], "per_class": m["per_class"]}
    print(r, round(m["map5095"], 3), {k: round(v, 3) for k, v in m["per_class"].items()})
for b in ["auto_manual", "auto_simfix"]:
    d = {}
    samp = [(eb.metrics(items[b], i)["per_class"], eb.metrics(items["auto_only"], i)["per_class"]) for i in boots]
    for c in eb.NAMES:
        point = out[b]["per_class"][c] - out["auto_only"]["per_class"][c]
        v = np.array([x[c] - y[c] for x, y in samp if c in x and c in y])
        d[c] = [point, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out[f"{b}_minus_auto_only"] = d
    print(b, "- auto_only", {c: [round(x, 3) for x in v] for c, v in d.items()})
json.dump(out, open(os.path.join(HERE, "results", "part2_per_class.json"), "w"), indent=1)
