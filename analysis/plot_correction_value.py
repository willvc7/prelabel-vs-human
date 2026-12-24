# -*- coding: utf-8 -*-
"""作品集主圖：人工修正的效果 vs 自動標註的正確率（每個類別一點）。

x：COCO 預訓練 YOLOv7 自動標註時，真實物件被標成正確類別的比例。
   四類動物取自期末報告的類別對應表；新三類取自訓練標註人工複核
   （保留框 ÷（保留框＋補上的框））。
y：人工修正後，該類別 test AP@0.5:0.95 的變化。
   四類：auto_manual − auto_only（各訓練一次，信賴區間為測試圖 bootstrap）。
   新三類：E1 − E0（seed 0–4 各一點，菱形為平均）。

輸出 figures/correction_value.png。
"""
import csv
import json
import os

import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "correction_value.png")

for f in ["C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/NotoSansTC-VF.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break

plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE = "#257de0", "#f47230"          # 類別色盤第 1、2 格
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# ---- 資料 -------------------------------------------------------------------
part2 = json.load(open(os.path.join(HERE, "results", "part2_per_class.json"), encoding="utf-8"))
d2 = part2["auto_manual_minus_auto_only"]
FOUR = [  # (英文, 中文, 自動標註標對率 %)
    ("buffalo", "水牛", 83.3), ("elephant", "大象", 98.7),
    ("rhino", "犀牛", 0.0), ("zebra", "斑馬", 98.6),
]
# 新三類：訓練標註人工複核（保留、補框），各 seed 的 AP 讀自 results_v10_runs_20261223-132646.csv
NEW = [("person", "人", 275, 19), ("bird", "鳥", 217, 56), ("vehicle", "車", 32, 0)]  # (英文, 中文, 保留, 補框)
with open(os.path.join(HERE, "..", "results", "results_v10_runs_20261223-132646.csv"), encoding="utf-8-sig") as fh:
    AP = {(r["exp"], r["seed"]): r for r in csv.DictReader(fh)}
SEEDS = sorted(s for e, s in AP if e == "E0")

fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=150)
fig.patch.set_facecolor("white")
ax.axhline(0, color=AXIS, lw=1, zorder=1)
ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(AXIS)
ax.tick_params(colors=MUTED, labelsize=9)

label_kw = dict(fontsize=10, color=INK, va="center")
# 四類動物（Part 2）
# 標籤位置（資料座標）：右側點很密，逐一指定避免重疊
LABEL = {"水牛": (83.3, -0.135, "center"), "大象": (98.2, 0.035, "right"),
         "犀牛": (2.5, 0.525, "left"), "斑馬": (97.0, -0.125, "right"),
         "人": (92.2, 0.115, "right"), "鳥": (77.8, 0.045, "right"), "車": (101.6, -0.104, "left")}
for en, zh, x in FOUR:
    p, lo, hi = d2[en]
    ax.plot([x, x], [lo, hi], color=BLUE, lw=2, alpha=0.45, zorder=2, solid_capstyle="round")
    ax.scatter([x], [p], s=70, color=BLUE, edgecolor="white", lw=2, zorder=4)
    lx, ly, ha = LABEL[zh]
    ax.text(lx, ly, zh, ha=ha, **label_kw)

# 新三類（Part 5）
for en, zh, keep, add in NEW:
    x = 100 * keep / (keep + add)
    ds = [float(AP["E1", s][en + "_AP"]) - float(AP["E0", s][en + "_AP"]) for s in SEEDS]
    m = sum(ds) / len(ds)
    ax.plot([x, x], [min(ds), max(ds)], color=ORANGE, lw=2, alpha=0.45, zorder=2, solid_capstyle="round")
    ax.scatter([x] * len(ds), ds, s=22, color=ORANGE, edgecolor="white", lw=1, zorder=3)
    ax.scatter([x], [m], s=80, marker="D", color=ORANGE, edgecolor="white", lw=2, zorder=4)
    lx, ly, ha = LABEL[zh]
    ax.text(lx, ly, zh, ha=ha, **label_kw)

ax.set_xlim(-6, 106)
ax.set_xlabel("自動標註的標對率（%）", color=MUTED, fontsize=10)
ax.set_ylabel("人工修正後的 AP@0.5:0.95 變化", color=MUTED, fontsize=10)

# 圖例（兩個系列）
ax.scatter([], [], s=70, color=BLUE, edgecolor="white", lw=2,
           label="四類動物：修正 398 張（Part 2，各訓練一次，線＝95% CI）")
ax.scatter([], [], s=80, marker="D", color=ORANGE, edgecolor="white", lw=2,
           label="新三類：修正 239 張（Part 5，E1 減 E0，點＝5 個 seed，線＝範圍）")
leg = ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK, handletextpad=0.4)

ax.set_title("預訓練模型沒學過的類別，人工修正才有大幅效果", loc="left", fontsize=13,
             color=INK, fontweight="bold", pad=14)
fig.text(0.012, 0.045, "犀牛：COCO 沒有這個類別，自動標註全錯，修正後 AP 增加 0.53。人、鳥、車：COCO 認得，自動標註八到十成正確，修正後的變化隨 seed 有正有負。",
         fontsize=8.5, color=MUTED)
fig.text(0.012, 0.012, "四類的修正組訓練時第 8 輪崩潰（lr0 0.01），水牛、斑馬的小幅下降可能來自這次崩潰。",
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT, facecolor="white")
print("saved", os.path.abspath(OUT))
