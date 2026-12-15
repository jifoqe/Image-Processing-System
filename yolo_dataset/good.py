"""
train_defect.py — 訓練「單顆齒輪 正常/瑕疵」分類模型（兩段式檢測第 2 段），並算出報告用數據

先跑 crop_dataset.py 產生 gear_cls/，再跑：
    python train_defect.py --data gear_cls
常用參數：
    --model yolo11s-cls.pt   預訓練分類權重（n 較快、s 較準）
    --epochs 60 --imgsz 224 --batch 32
    --device 0               沒有 GPU 用 --device cpu
    --eval-only runs/defect_cls/train/weights/best.pt   只做評估，不訓練

輸出（runs/defect_cls/ 底下）：
    train/weights/best.pt   ← QT 介面「載入瑕疵分類權重」選這個
    train/results.png、confusion_matrix.png
    summary_defect.txt      val / test 的瑕疵召回率、誤判率、各門檻比較，可直接抄進報告
    wrong_test/             test 判錯的齒輪小圖，方便檢查
"""
import argparse
import os
import shutil
import sys

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="gear_cls")
    p.add_argument("--model", default="yolo11s-cls.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="defect_cls")
    p.add_argument("--eval-only", default=None)
    return p.parse_args()


def list_images(split_dir):
    out = []
    for cls in ("good", "defect"):
        d = os.path.join(split_dir, cls)
        if os.path.isdir(d):
            out += [(os.path.join(d, f), cls) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]
    return out


def defect_probs(model, items, batch=64):
    """回傳每張小圖的瑕疵機率"""
    names = model.names
    di = [k for k, v in names.items() if v == "defect"][0]
    probs = []
    for i in range(0, len(items), batch):
        rs = model.predict([p for p, _ in items[i:i + batch]], verbose=False)
        probs += [float(r.probs.data[di]) for r in rs]
    return probs


def report(split, items, probs, thr_list=(0.3, 0.4, 0.5, 0.6, 0.7)):
    lines = [f"--- {split}（good {sum(c == 'good' for _, c in items)}、defect {sum(c == 'defect' for _, c in items)}）---",
             "門檻   瑕疵召回率(抓到/全部)   正常誤判為瑕疵   整體正確率"]
    n_def = sum(c == "defect" for _, c in items)
    n_good = len(items) - n_def
    for t in thr_list:
        tp = sum(1 for (_, c), p in zip(items, probs) if c == "defect" and p >= t)
        fp = sum(1 for (_, c), p in zip(items, probs) if c == "good" and p >= t)
        acc = (tp + n_good - fp) / max(len(items), 1)
        rec = f"{tp / n_def:.1%} ({tp}/{n_def})" if n_def else "—"
        far = f"{fp / n_good:.1%} ({fp}/{n_good})" if n_good else "—"
        lines.append(f"{t:.1f}    {rec:<22}  {far:<15}  {acc:.1%}")
    return lines


def main():
    a = parse_args()
    from ultralytics import YOLO
    data = os.path.abspath(a.data)
    for s in ("train", "val"):
        if not os.path.isdir(os.path.join(data, s)):
            sys.exit(f"[停止] 找不到 {os.path.join(data, s)}，請先跑 crop_dataset.py")

    if a.eval_only:
        weights = a.eval_only
    else:
        model = YOLO(a.model)
        model.train(
            data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=a.workers, patience=a.patience, project=os.path.abspath(a.project),
            name=os.path.join(a.name, "train"), exist_ok=True,
            # 瑕疵只是缺一小塊齒：不要隨機擦除、不要裁掉太多，免得把瑕疵處裁掉或把正常齒輪弄成像缺齒
            erasing=0.0, scale=0.1, fliplr=0.5, flipud=0.5,
        )
        weights = os.path.join(a.project, a.name, "train", "weights", "best.pt")

    model = YOLO(weights)
    if "defect" not in model.names.values():
        sys.exit(f"[停止] 權重的類別是 {model.names}，不是 good/defect 分類模型")
    out_dir = os.path.join(a.project, a.name)
    os.makedirs(out_dir, exist_ok=True)
    lines = [f"權重：{os.path.abspath(weights)}", f"類別：{model.names}", ""]
    for split in ("val", "test"):
        items = list_images(os.path.join(data, split))
        if not items:
            continue
        probs = defect_probs(model, items)
        lines += report(split, items, probs) + [""]
        if split == "test":
            wd = os.path.join(out_dir, "wrong_test")
            shutil.rmtree(wd, ignore_errors=True)
            os.makedirs(wd)
            n = 0
            for (p, c), pr in zip(items, probs):
                if (c == "defect") != (pr >= 0.5):
                    shutil.copy(p, os.path.join(wd, f"{c}_p{pr:.2f}_{os.path.basename(p)}"))
                    n += 1
            lines.append(f"test 在門檻 0.5 判錯 {n} 顆，小圖在 {wd}")
    lines += ["", "怎麼選門檻：瑕疵召回率要高（漏判少），同時「正常誤判為瑕疵」不要太高。",
              "選好的門檻填到 QT 介面的「瑕疵門檻」。"]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary_defect.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"\n★ QT 介面「載入瑕疵分類權重」請選：{os.path.abspath(weights)}")


if __name__ == "__main__":
    main()
