"""
train.py — YOLO 訓練＋驗證＋計數正確率（F01–F05 報告數據）

用法（在 data.yaml 所在資料夾的上一層或任意位置皆可）：
    python train.py --data yolo_dataset/data.yaml
常用參數：
    --model yolo11n.pt   預訓練權重（n/s/m 越大越準越慢）
    --epochs 100 --imgsz 1024 --batch 8
    --device 0           GPU 編號；沒有 GPU 用 --device cpu
    --eval-only runs/gear/train/weights/best.pt   只做驗證與計數，不訓練

輸出（runs/<name>/ 底下）：
    train/            Ultralytics 訓練結果：results.png（loss、mAP 曲線）、confusion_matrix.png、best.pt
    val/、test/       各切分的驗證圖表
    metrics_val.csv / metrics_test.csv   各類別 Precision、Recall、mAP50、mAP50-95（F01、F02）
    counts_test.csv   每張影像實際 vs 偵測數量（F04、F05）
    summary.txt       整理好的數據，可直接抄進報告
"""
import argparse
import csv
import os
import sys
import tempfile
from collections import Counter

import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="yolo_dataset/data.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    p.add_argument("--patience", type=int, default=30, help="多少 epoch 沒進步就提早停止")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="gear")
    p.add_argument("--conf", type=float, default=0.5, help="計數用的信心門檻")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU 門檻")
    p.add_argument("--eval-only", default=None, help="直接用此權重做驗證，不訓練")
    return p.parse_args()


def resolve_data_yaml(data_path):
    """把 data.yaml 的相對路徑改成絕對路徑，避免 Ultralytics 去預設 datasets 資料夾找"""
    data_path = os.path.abspath(data_path)
    with open(data_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = cfg.get("path", ".")
    if not os.path.isabs(base):
        base = os.path.normpath(os.path.join(os.path.dirname(data_path), base))
    cfg["path"] = base
    tmp = os.path.join(tempfile.gettempdir(), "data_abs.yaml")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    return tmp, cfg


def check_labels(cfg):
    """檢查每個切分的影像與標註數量，標註是空的就停下來"""
    print("\n=== 資料檢查 ===")
    ok = True
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        img_dir = os.path.join(cfg["path"], cfg[split])
        lbl_dir = img_dir.replace("images", "labels")
        imgs = [x for x in os.listdir(img_dir) if x.lower().endswith(IMG_EXT)] if os.path.isdir(img_dir) else []
        lbls = [x for x in os.listdir(lbl_dir) if x.endswith(".txt")] if os.path.isdir(lbl_dir) else []
        objs = Counter()
        for x in lbls:
            with open(os.path.join(lbl_dir, x)) as f:
                for line in f:
                    if line.strip():
                        objs[int(line.split()[0])] += 1
        names = cfg["names"]
        obj_str = "、".join(f"{names[k]}:{v}" for k, v in sorted(objs.items()))
        print(f"{split:5s} 影像 {len(imgs):4d} 張｜標註檔 {len(lbls):4d} 個｜物件 {obj_str or '無'}")
        if split in ("train", "val") and (not imgs or not lbls):
            ok = False
    if not ok:
        sys.exit("\n[停止] train 或 val 沒有影像或標註檔，請先完成標註（labels 資料夾內要有 YOLO 格式 .txt）")
    return


def save_metrics(metrics, names, path):
    """各類別 P、R、mAP50、mAP50-95"""
    box = metrics.box
    rows = [["類別", "Precision", "Recall", "mAP50", "mAP50-95"],
            ["全部", f"{box.mp:.4f}", f"{box.mr:.4f}", f"{box.map50:.4f}", f"{box.map:.4f}"]]
    for i, c in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        rows.append([names[int(c)], f"{p:.4f}", f"{r:.4f}", f"{ap50:.4f}", f"{ap:.4f}"])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    return rows


def count_accuracy(model, cfg, split, conf, iou, device, out_csv):
    """F04 計數正確率、F05 分類計數正確率：與標註檔的實際數量比較"""
    img_dir = os.path.join(cfg["path"], cfg[split])
    lbl_dir = img_dir.replace("images", "labels")
    names = cfg["names"]
    files = sorted(x for x in os.listdir(img_dir) if x.lower().endswith(IMG_EXT))
    total_ok, cls_ok = 0, Counter()
    rows = []
    for fn in files:
        gt = Counter()
        lp = os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt")
        if os.path.exists(lp):
            with open(lp) as f:
                for line in f:
                    if line.strip():
                        gt[int(line.split()[0])] += 1
        r = model.predict(os.path.join(img_dir, fn), conf=conf, iou=iou, device=device, verbose=False)[0]
        pred = Counter(int(c) for c in r.boxes.cls.tolist())
        all_ok = sum(gt.values()) == sum(pred.values())
        total_ok += all_ok
        row = [fn, sum(gt.values()), sum(pred.values()), "O" if all_ok else "X"]
        for k in names:
            same = gt[k] == pred[k]
            cls_ok[k] += same
            row += [gt[k], pred[k]]
        rows.append(row)
    header = ["檔名", "實際總數", "偵測總數", "總數正確"]
    for k in names:
        header += [f"{names[k]}_實際", f"{names[k]}_偵測"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    n = len(files)
    return n, total_ok, {names[k]: cls_ok[k] for k in names}


def main():
    a = parse_args()
    from ultralytics import YOLO

    data_yaml, cfg = resolve_data_yaml(a.data)
    names = cfg["names"]
    if isinstance(names, list):
        names = cfg["names"] = dict(enumerate(names))
    check_labels(cfg)
    out_dir = os.path.abspath(os.path.join(a.project, a.name))
    os.makedirs(out_dir, exist_ok=True)

    # ---------- 訓練 ----------
    if a.eval_only:
        best = a.eval_only
    else:
        model = YOLO(a.model)
        model.train(data=data_yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    device=a.device, workers=a.workers, patience=a.patience,
                    project=out_dir, name="train", exist_ok=True, plots=True)
        best = os.path.join(out_dir, "train", "weights", "best.pt")
    print(f"\n使用權重：{best}")
    model = YOLO(best)

    # ---------- 驗證（F01、F02） ----------
    lines = [f"權重：{best}", f"信心門檻：{a.conf}　IoU 門檻：{a.iou}", ""]
    for split in ("val", "test"):
        if split not in cfg or not os.path.isdir(os.path.join(cfg["path"], cfg[split])):
            continue
        m = model.val(data=data_yaml, split=split, imgsz=a.imgsz, batch=a.batch, device=a.device,
                      workers=a.workers, project=out_dir, name=split, exist_ok=True, plots=True)
        rows = save_metrics(m, names, os.path.join(out_dir, f"metrics_{split}.csv"))
        lines.append(f"[{split}] 偵測指標")
        for r in rows:
            lines.append("  " + "\t".join(map(str, r)))
        lines.append("")

    # ---------- 計數正確率（F04、F05） ----------
    split = "test" if "test" in cfg else "val"
    n, ok, cls_ok = count_accuracy(model, cfg, split, a.conf, a.iou, a.device,
                                   os.path.join(out_dir, f"counts_{split}.csv"))
    lines.append(f"[{split}] 計數正確率（{n} 張）")
    lines.append(f"  總數：{ok}/{n} = {ok / max(n, 1):.2%}")
    for k, v in cls_ok.items():
        lines.append(f"  {k}：{v}/{n} = {v / max(n, 1):.2%}")

    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"\n全部結果在：{out_dir}")


if __name__ == "__main__":  # Windows 多程序需要這行
    main()
