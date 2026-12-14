"""
inspector.py — 偵測與規則判定核心（不依賴 GUI，可單獨用於批次檢測）
對應功能：F01–F05 偵測/分類/定位/計數，F07–F10、F13–F14 規則判定
"""
import json
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np


# ---------------- 判定規則（F18：可由介面修改並存成 JSON） ----------------
@dataclass
class Rules:
    # 每類規定數量；None/缺項表示不檢查該類數量。例：{"Gear13": 1, "Gear14": 1}
    expected_counts: dict = field(default_factory=dict)
    # 允許出現的類別；空清單表示全部允許（F09 錯件）
    allowed_classes: list = field(default_factory=list)
    # 視為瑕疵的類別（F13），例：["NGGear"]
    defect_classes: list = field(default_factory=list)
    # ROI（F10）：[x1, y1, x2, y2]，以影像寬高比例 0~1 表示；None 表示不檢查
    roi: list | None = None
    enable_missing: bool = True    # F07
    enable_extra: bool = True      # F08
    enable_wrong: bool = True      # F09
    enable_roi: bool = False       # F10
    enable_defect: bool = True     # F13

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass
class Result:
    filename: str
    detections: list
    counts: dict
    verdict: str          # "OK" / "NG"
    reasons: list         # 異常原因
    anomaly_types: list   # 異常類型代碼，供統計（F21）
    annotated: np.ndarray | None = None


class Inspector:
    def __init__(self):
        self.model = None
        self.names = {}
        self.conf = 0.5
        self.iou = 0.5
        self.rules = Rules()

    # ---------- 模型 ----------
    def load_model(self, weights_path):
        from ultralytics import YOLO  # 延後匯入，未裝套件時介面仍可開啟
        self.model = YOLO(weights_path)
        self.names = dict(self.model.names)
        return self.names

    # ---------- 偵測（F01–F03） ----------
    def detect(self, img_bgr):
        if self.model is None:
            raise RuntimeError("尚未載入模型權重")
        r = self.model.predict(img_bgr, conf=self.conf, iou=self.iou, verbose=False)[0]
        dets = []
        for box in r.boxes:
            cid = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            dets.append(Detection(cid, self.names.get(cid, str(cid)),
                                  float(box.conf[0]), x1, y1, x2, y2))
        return dets

    # ---------- 規則判定（F07–F10, F13, F14） ----------
    def judge(self, dets, img_shape):
        rules = self.rules
        counts = {name: 0 for name in self.names.values()}
        for d in dets:
            counts[d.cls_name] = counts.get(d.cls_name, 0) + 1

        reasons, types = [], []
        for name, exp in rules.expected_counts.items():
            if exp is None:
                continue
            got = counts.get(name, 0)
            if rules.enable_missing and got < exp:
                reasons.append(f"缺件：{name} 規定 {exp} 個，偵測到 {got} 個")
                types.append("F07缺件")
            if rules.enable_extra and got > exp:
                reasons.append(f"多件：{name} 規定 {exp} 個，偵測到 {got} 個")
                types.append("F08多件")

        if rules.enable_wrong and rules.allowed_classes:
            wrong = sorted({d.cls_name for d in dets
                            if d.cls_name not in rules.allowed_classes
                            and d.cls_name not in rules.defect_classes})
            for w in wrong:
                reasons.append(f"錯件：出現不允許的類別 {w}")
                types.append("F09錯件")

        if rules.enable_roi and rules.roi:
            h, w = img_shape[:2]
            rx1, ry1, rx2, ry2 = rules.roi
            rx1, rx2, ry1, ry2 = rx1 * w, rx2 * w, ry1 * h, ry2 * h
            for d in dets:
                cx, cy = d.center
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    reasons.append(f"位置異常：{d.cls_name} 中心點 ({cx:.0f},{cy:.0f}) 在 ROI 外")
                    types.append("F10位置")

        if rules.enable_defect:
            n_def = sum(1 for d in dets if d.cls_name in rules.defect_classes)
            if n_def:
                reasons.append(f"外觀瑕疵：偵測到 {n_def} 個瑕疵零件")
                types.append("F13瑕疵")

        # TODO F11 方向異常：可在此加入方向判定（例：分類別訓練或 OpenCV 找方向特徵）

        verdict = "NG" if reasons else "OK"
        return counts, verdict, reasons, types

    # ---------- 視覺化（F06） ----------
    def draw(self, img_bgr, dets, counts, verdict):
        out = img_bgr.copy()
        h, w = out.shape[:2]
        s = max(1.0, w / 1280)  # 依解析度放大字與線
        palette = [(0, 200, 0), (255, 128, 0), (0, 0, 255), (200, 0, 200), (0, 200, 200)]
        for d in dets:
            color = (0, 0, 255) if d.cls_name in self.rules.defect_classes else palette[d.cls_id % len(palette)]
            cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, int(2 * s))
            cv2.putText(out, f"{d.cls_name} {d.conf:.2f}", (d.x1, max(0, d.y1 - int(8 * s))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, color, int(2 * s))
        if self.rules.enable_roi and self.rules.roi:
            rx1, ry1, rx2, ry2 = self.rules.roi
            cv2.rectangle(out, (int(rx1 * w), int(ry1 * h)), (int(rx2 * w), int(ry2 * h)),
                          (255, 255, 0), int(2 * s))
        y = int(40 * s)
        vcolor = (0, 180, 0) if verdict == "OK" else (0, 0, 255)
        cv2.putText(out, f"{verdict}  Total: {len(dets)}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, vcolor, int(3 * s))
        for name, n in counts.items():
            y += int(35 * s)
            cv2.putText(out, f"{name}: {n}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (255, 255, 255), int(2 * s))
        return out

    # ---------- 一張影像完整流程 ----------
    def inspect(self, img_bgr, filename=""):
        dets = self.detect(img_bgr)
        counts, verdict, reasons, types = self.judge(dets, img_bgr.shape)
        annotated = self.draw(img_bgr, dets, counts, verdict)
        return Result(filename, dets, counts, verdict, reasons, types, annotated)


def imread_unicode(path):
    """支援中文路徑的讀圖"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ext = "." + path.rsplit(".", 1)[-1]
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok
