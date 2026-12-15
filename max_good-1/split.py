import os, random, shutil, sys

root = sys.argv[1] if len(sys.argv) > 1 else "max_good-1"
random.seed(42)
img_dir = os.path.join(root, "train", "images")
imgs = sorted(f for f in os.listdir(img_dir)
              if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
random.shuffle(imgs)
n = len(imgs)
nv, nt = int(n * 0.15), int(n * 0.10)

for split, part in (("valid", imgs[:nv]), ("test", imgs[nv:nv + nt])):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(root, split, sub), exist_ok=True)
    for f in part:
        stem = os.path.splitext(f)[0]
        shutil.move(os.path.join(root, "train", "images", f),
                    os.path.join(root, split, "images", f))
        lbl = os.path.join(root, "train", "labels", stem + ".txt")
        if os.path.exists(lbl):
            shutil.move(lbl, os.path.join(root, split, "labels", stem + ".txt"))
    print(f"{split}: {len(part)} 張")
print(f"train: {n - nv - nt} 張")