# ===== 13-8 匯出 ext_auto（7 類模型）在 test 的預測，給簡報畫範例圖用 =====
# 不會重新訓練，也不需要 GPU（CPU 約 2 分鐘）。
# 執行前只需要依序跑過：「0. 基本設定」→ 掛載 Drive／import 那格 →「1. 安裝 YOLOv7」。
# 讀取 Drive 上的 ext_auto best.pt，以及 13-3 匯出的 review_package_ext.zip（54 張 test 圖），
# 預測結果（信心度 ≥ 0.10）存成 ext_pred_test.json 並下載。
import os, json, zipfile, cv2, numpy as np, torch
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression, scale_coords

W_EXT = f'{SAVE_ROOT}/runs/yolov7_e30_coco_dedup_ext_auto/weights/best.pt'
PKG   = f'{SAVE_ROOT}/review_package_ext.zip'
for f in (W_EXT, PKG):
    assert os.path.exists(f), f'找不到 {f}'

dev  = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
half = dev.type == 'cuda'
m = attempt_load(W_EXT, map_location=dev).eval()
m = m.half() if half else m
names  = list(m.module.names if hasattr(m, 'module') else m.names)
stride = int(m.stride.max())
print('模型類別：', names)

out = {'names': names, 'images': {}}
with zipfile.ZipFile(PKG) as z:
    jpgs = sorted(n for n in z.namelist() if n.lower().endswith('.jpg'))
    for f in jpgs:
        img0 = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)
        H, W = img0.shape[:2]
        img = letterbox(img0, 640, stride=stride)[0][:, :, ::-1].transpose(2, 0, 1)
        t = torch.from_numpy(np.ascontiguousarray(img)).to(dev)
        t = (t.half() if half else t.float())[None] / 255.0
        with torch.no_grad():
            det = non_max_suppression(m(t)[0], 0.10, 0.45)[0]
        if len(det):
            det[:, :4] = scale_coords(t.shape[2:], det[:, :4], img0.shape).round()
        out['images'][os.path.basename(f)] = {'w': W, 'h': H, 'boxes': det.float().cpu().numpy().round(3).tolist()}

p = f'{SAVE_ROOT}/ext_pred_test.json'
json.dump(out, open(p, 'w'))
print(f'{len(out["images"])} 張；已存到 {p}')
try:
    from google.colab import files; files.download(p)
except Exception:
    pass
