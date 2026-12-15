"""
crop_dataset.py — 把偵測資料集的每個標註框裁成單顆齒輪，做成「瑕疵分類」資料集（兩段式檢測第 2 段用）

不用重新標註：13、14 的框 → good（正常），no 的框 → defect（瑕疵）。
train / valid / test 各自裁到 train / val / test，互不混用。
train 裡的 defect 數量太少，會用旋轉、翻轉、裁切位置微調、亮度微調多做幾份補到 --defect-ratio。

用法：
    python crop_dataset.py --data max_good-1/data.yaml --out gear_cls
常用參數：
    --defect-names no        哪些類別算瑕疵（可多個，空白分開）；不給就自動找 no / ng / defect
    --margin 0.15            框外多留的比例（每邊）
    --defect-ratio 0.6       train 裡 defect 補到 good 數量的幾倍
輸出：
    gear_cls/train/good, gear_cls/train/defect
    gear_cls/val/good,   gear_cls/val/defect
    gear_cls/test/good,  gear_cls/test/defect
    gear_cls/crop_summary.txt
"""
import argparse
import os
import random
import shutil
import sys

import cv2
import numpy as np
import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = [("train", "train"), ("val", "val"), ("test", "test")]   # (data.yaml 的鍵, 輸出資料夾)


# ---- 這個函式和 aoi_app.py 裡的 crop_gear() 必須一模一樣，訓練和檢測時裁法才會一致 ----
CROP_SIZE = 224   # 裁下來的齒輪統一縮成 224x224（和 train_defect.py 的 --imgsz 一樣）


def crop_gear(img, x1, y1, x2, y2, margin=0.15, shift=(0.0, 0.0), size=CROP_SIZE):
    """裁出框（每邊多留 margin 比例），再縮成 size x size 正方形。
    資料集影像是拉伸成 512x512 的，齒輪是扁的；縮成正方形剛好把它拉回接近圓形。
    超出影像的部分補灰色。"""
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2 + shift[0] * bw
    cy = (y1 + y2) / 2 + shift[1] * bh
    hw, hh = bw * (0.5 + margin), bh * (0.5 + margin)
    sx1, sy1 = int(round(cx - hw)), int(round(cy - hh))
    sx2, sy2 = max(int(round(cx + hw)), sx1 + 2), max(int(round(cy + hh)), sy1 + 2)
    pad = max(0, -sx1, -sy1, sx2 - w, sy2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        sx1, sy1, sx2, sy2 = sx1 + pad, sy1 + pad, sx2 + pad, sy2 + pad
    return cv2.resize(img[sy1:sy2, sx1:sx2], (size, size), interpolation=cv2.INTER_LINEAR)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="max_good-1/data.yaml")
    p.add_argument("--out", default="gear_cls")
    p.add_argument("--defect-names", nargs="*", default=None)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--defect-ratio", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_cfg(data_yaml):
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v) for k, v in names.items()}
    base = os.path.dirname(os.path.abspath(data_yaml))
    return cfg, names, base


def find_split_dir(cfg, base, key):
    """Roboflow 的 data.yaml 路徑常寫成 ../train/images，實際資料夾卻在 data.yaml 旁邊，兩種都找"""
    keys = [key] + (["valid"] if key == "val" else [])
    for k in keys:
        rel = cfg.get(k)
        if not rel:
            continue
        rel = rel[0] if isinstance(rel, list) else rel
        root = cfg.get("path") or ""
        cands = [os.path.join(base, root, rel), os.path.join(base, rel),
                 os.path.join(base, rel.replace("../", "").replace("..\\", ""))]
        for c in cands:
            c = os.path.normpath(c)
            if os.path.isdir(c):
                return c
    for k in keys:   # data.yaml 沒寫也試試預設位置
        c = os.path.join(base, "valid" if k == "val" else k, "images")
        if os.path.isdir(c):
            return c
    return None


def read_boxes(lbl_path, w, h):
    """讀 YOLO 標註（偵測框或多邊形都可），回傳 [(cls, x1, y1, x2, y2)] 像素座標"""
    boxes = []
    if not os.path.exists(lbl_path):
        return boxes
    with open(lbl_path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            v = [float(x) for x in p[1:]]
            if len(v) == 4:
                cx, cy, bw, bh = v
                x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            else:
                xs, ys = v[0::2], v[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            boxes.append((c, x1 * w, y1 * h, x2 * w, y2 * h))
    return boxes


def augment(img, x1, y1, x2, y2, k, margin, rng):
    """補 defect 用：裁切位置／大小微調 + 旋轉 90/180/270 度或翻轉（8 種）+ 亮度微調"""
    m = margin * rng.uniform(0.6, 1.4)
    shift = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
    crop = crop_gear(img, x1, y1, x2, y2, m, shift)
    geo = k % 8
    if geo & 4:
        crop = cv2.flip(crop, 1)
    for _ in range(geo % 4):
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    alpha, beta = rng.uniform(0.85, 1.15), rng.uniform(-15, 15)
    return cv2.convertScaleAbs(crop, alpha=alpha, beta=beta)


def main():
    a = parse_args()
    rng = random.Random(a.seed)
    cfg, names, base = load_cfg(a.data)
    if a.defect_names:
        defect_ids = {i for i, n in names.items() if n in a.defect_names}
    else:
        defect_ids = {i for i, n in names.items()
                      if n.lower() in ("no", "ng", "bad") or "defect" in n.lower() or n.lower().startswith("ng")}
    if not defect_ids:
        sys.exit(f"[停止] 找不到瑕疵類別，類別有：{names}。請用 --defect-names 指定")
    print("類別：", names)
    print("瑕疵類別 → defect：", [names[i] for i in defect_ids],
          "；其他 → good：", [n for i, n in names.items() if i not in defect_ids])

    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    lines = []
    for key, out_split in SPLITS:
        img_dir = find_split_dir(cfg, base, key)
        if not img_dir:
            print(f"[略過] 找不到 {key} 影像資料夾")
            continue
        lbl_dir = os.path.join(os.path.dirname(img_dir), "labels")
        for c in ("good", "defect"):
            os.makedirs(os.path.join(a.out, out_split, c), exist_ok=True)
        files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
        n_good = n_def = 0
        defect_src = []   # 只在 train 補資料用
        for fn in files:
            img = cv2.imdecode(np.fromfile(os.path.join(img_dir, fn), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[略過] 無法讀取 {fn}")
                continue
            h, w = img.shape[:2]
            stem = os.path.splitext(fn)[0]
            for j, (c, x1, y1, x2, y2) in enumerate(read_boxes(os.path.join(lbl_dir, stem + ".txt"), w, h)):
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                is_def = c in defect_ids
                cls_dir = "defect" if is_def else "good"
                crop = crop_gear(img, x1, y1, x2, y2, a.margin)
                cv2.imencode(".png", crop)[1].tofile(
                    os.path.join(a.out, out_split, cls_dir, f"{stem}_{j}_{names.get(c, c)}.png"))
                if is_def:
                    n_def += 1
                    defect_src.append((fn, img_dir, stem, j, x1, y1, x2, y2))
                else:
                    n_good += 1
        n_aug = 0
        if out_split == "train" and n_def:
            target = int(n_good * a.defect_ratio)
            need = max(0, target - n_def)
            cache = {}
            for k in range(need):
                fn, d, stem, j, x1, y1, x2, y2 = defect_src[k % len(defect_src)]
                if fn not in cache:
                    cache.clear()
                    cache[fn] = cv2.imdecode(np.fromfile(os.path.join(d, fn), np.uint8), cv2.IMREAD_COLOR)
                crop = augment(cache[fn], x1, y1, x2, y2, k // len(defect_src) + 1, a.margin, rng)
                cv2.imencode(".png", crop)[1].tofile(
                    os.path.join(a.out, out_split, "defect", f"{stem}_{j}_aug{k}.png"))
                n_aug += 1
        msg = f"{out_split:<5}  影像 {len(files):>4} 張  good {n_good:>4}  defect {n_def:>3}" + \
              (f"（另補 {n_aug} 張，共 {n_def + n_aug}）" if n_aug else "")
        print(msg)
        lines.append(msg)

    with open(os.path.join(a.out, "crop_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"來源：{os.path.abspath(a.data)}\nmargin：{a.margin}\n" + "\n".join(lines) + "\n")
    print(f"\n完成，輸出在 {os.path.abspath(a.out)}")
    vdef = os.path.join(a.out, "val", "defect")
    if not os.path.isdir(vdef) or not os.listdir(vdef):
        print("[注意] val 沒有任何 defect，訓練時看不出瑕疵召回率")


if __name__ == "__main__":
    main()
