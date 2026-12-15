"""
aoi_app.py — 工業零件智慧檢測系統（單一檔案版：偵測＋規則判定＋PyQt5 介面）
安裝：pip install ultralytics opencv-python PyQt5 numpy
執行：python aoi_app.py
功能：F01–F06 偵測/計數/視覺化，F07–F10、F13–F14 規則判定，
      F15 批次、F16 攝影機、F17 介面、F18 條件設定、F19 警示、F20 CSV 輸出、F21 統計
兩段式檢測（F13）：第 1 段 best.pt 找出每顆齒輪並分 13/14，
      第 2 段把每顆齒輪裁下來給瑕疵分類模型（train_defect.py 訓練）先判有沒有瑕疵，
      有瑕疵就判 no（NG），沒有才採用第 1 段的 13 或 14。沒載入分類模型時照舊只用 best.pt。
"""
# Windows：torch 必須比 PyQt5 先載入，否則載入權重時會出現 WinError 1114（c10.dll）
import torch  # noqa: F401
import os
import sys

# Windows：路徑含中文時 Qt 找不到 platform plugin，先手動指定位置
if sys.platform == "win32":
    import PyQt5
    _qt_dir = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(_qt_dir, "plugins", "platforms")
    os.environ.pop("QT_PLUGIN_PATH", None)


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


# ---- 這個函式和 crop_dataset.py 裡的 crop_gear() 必須一模一樣，訓練和檢測時裁法才會一致 ----
CROP_SIZE = 224
CROP_MARGIN = 0.15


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


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int
    is_defect: bool = False            # 第 2 段判為瑕疵
    defect_prob: float | None = None   # 第 2 段的瑕疵機率；沒載入分類模型時是 None
    det_name: str = ""                 # 第 1 段（best.pt）原本判的類別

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
    STRETCH_SIZE = 512   # 和 Roboflow 匯出時的 Resize 設定一樣；沒有拉伸就設 None
    IMGSZ = 1024         # 和 train.py 的 --imgsz 一樣
    AGNOSTIC_NMS = True  # 同一顆齒輪只留一個框（不會同時出現 14 和 no 兩個框）

    def __init__(self):
        self.model = None
        self.names = {}
        self.conf = 0.5
        self.iou = 0.5
        self.rules = Rules()
        # 第 2 段：瑕疵分類模型
        self.cls_model = None
        self.cls_defect_idx = None
        self.defect_thr = 0.5      # 瑕疵機率 ≥ 這個值就判瑕疵
        self.use_cls = True        # 介面可以暫時關掉第 2 段做比較

    # ---------- 模型 ----------
    def load_model(self, weights_path):
        from ultralytics import YOLO  # 延後匯入，未裝套件時介面仍可開啟
        self.model = YOLO(weights_path)
        self.names = dict(self.model.names)
        return self.names

    def load_classifier(self, weights_path):
        """載入 train_defect.py 訓練出的 good/defect 分類權重"""
        from ultralytics import YOLO
        m = YOLO(weights_path)
        names = dict(m.names)
        if getattr(m, "task", "classify") != "classify" or "defect" not in names.values():
            raise ValueError(f"這不是瑕疵分類權重（類別：{list(names.values())}），"
                             "請選 runs/defect_cls/train/weights/best.pt")
        self.cls_model = m
        self.cls_defect_idx = [k for k, v in names.items() if v == "defect"][0]
        return names

    def unload_classifier(self):
        self.cls_model = None
        self.cls_defect_idx = None

    @property
    def defect_name(self):
        """第 2 段判為瑕疵時要顯示的類別名稱：用 best.pt 裡的瑕疵類別（例如 no）"""
        for n in self.rules.defect_classes:
            if n in self.names.values():
                return n
        for n in self.names.values():
            low = n.lower()
            if low in ("no", "bad") or "ng" in low or "defect" in low:
                return n
        return "NG"

    def classify_defects(self, img, boxes):
        """第 2 段：boxes 是 img 上的 (x1, y1, x2, y2)，回傳每顆的瑕疵機率"""
        if not boxes:
            return []
        crops = [crop_gear(img, *b, margin=CROP_MARGIN) for b in boxes]
        rs = self.cls_model.predict(crops, verbose=False)
        return [float(r.probs.data[self.cls_defect_idx]) for r in rs]

    # ---------- 偵測（F01–F03） ----------
    def detect(self, img_bgr):
        if self.model is None:
            raise RuntimeError("尚未載入模型權重")
        # 訓練資料是 Roboflow「Resize to 512x512 (Stretch)」壓成正方形的，
        # 原圖 3840x2160 直接丟進去齒輪形狀會和訓練時不同，所以先做同樣的拉伸，
        # 偵測完再把框座標換算回原圖。重新匯出不拉伸的資料集訓練後，把 STRETCH_SIZE 改成 None。
        h, w = img_bgr.shape[:2]
        src = img_bgr
        sx = sy = 1.0
        if self.STRETCH_SIZE:
            src = cv2.resize(img_bgr, (self.STRETCH_SIZE, self.STRETCH_SIZE), interpolation=cv2.INTER_AREA)
            sx, sy = w / self.STRETCH_SIZE, h / self.STRETCH_SIZE
        r = self.model.predict(src, conf=self.conf, iou=self.iou, imgsz=self.IMGSZ,
                               agnostic_nms=self.AGNOSTIC_NMS, verbose=False)[0]
        dets, boxes = [], []
        for box in r.boxes:
            cid = int(box.cls[0])
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            boxes.append((bx1, by1, bx2, by2))   # 在 src（拉伸後）上的座標，第 2 段裁圖用
            x1, y1, x2, y2 = int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy)
            name = self.names.get(cid, str(cid))
            dets.append(Detection(cid, name, float(box.conf[0]), x1, y1, x2, y2, det_name=name))

        # 第 2 段：先判瑕疵，再決定 13/14。裁圖用拉伸後的 src，和訓練資料（512x512 拉伸）一致
        if self.cls_model is not None and self.use_cls and dets:
            dname = self.defect_name
            did = next((k for k, v in self.names.items() if v == dname), -1)
            for d, p in zip(dets, self.classify_defects(src, boxes)):
                d.defect_prob = p
                if p >= self.defect_thr:
                    d.is_defect = True
                    d.cls_name, d.cls_id = dname, did
                elif d.cls_name in self.rules.defect_classes:
                    # 第 1 段說是瑕疵、第 2 段說正常：齒數無從得知，保守起見仍算瑕疵
                    d.is_defect = True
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
                            and d.cls_name not in rules.defect_classes and not d.is_defect})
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
            n_def = sum(1 for d in dets if d.is_defect or d.cls_name in rules.defect_classes)
            if n_def:
                via = [f"{d.det_name or d.cls_name}→瑕疵 {d.defect_prob:.2f}" for d in dets
                       if d.is_defect and d.defect_prob is not None]
                reasons.append(f"外觀瑕疵：偵測到 {n_def} 個瑕疵零件" +
                               (f"（第 2 段：{'、'.join(via)}）" if via else ""))
                types.append("F13瑕疵")

        # TODO F11 方向異常：可在此加入方向判定（例：分類別訓練或 OpenCV 找方向特徵）

        verdict = "NG" if reasons else "OK"
        return counts, verdict, reasons, types

    # ---------- 視覺化（F06） ----------
    # 文字一律用深色字＋淺色底塊，黑色背景的照片也看得清楚
    TEXT_DARK = (20, 20, 20)        # 深灰黑色字（BGR）
    LABEL_BG = (220, 245, 255)      # 淺米黃底塊

    @staticmethod
    def _label(img, text, org, scale, thick, fg, bg):
        """在 org（文字左下角）畫一個實心底塊再寫字，回傳底塊高度"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, scale, thick)
        x, y = org
        pad = max(3, thick * 2)
        y = max(y, th + 2 * pad)  # 不要超出影像上緣
        cv2.rectangle(img, (x, y - th - pad), (x + tw + 2 * pad, y + base + pad), bg, -1)
        cv2.putText(img, text, (x + pad, y), font, scale, fg, thick, cv2.LINE_AA)
        return th + base + 2 * pad

    def draw(self, img_bgr, dets, counts, verdict):
        out = img_bgr.copy()
        h, w = out.shape[:2]
        s = max(1.0, w / 1280)  # 依解析度放大字與線
        # 框線用較深的顏色（BGR）：深綠、深藍、深紫、深青、深橘
        palette = [(0, 130, 0), (160, 70, 0), (130, 0, 130), (110, 110, 0), (0, 90, 170)]
        for d in dets:
            bad = d.is_defect or d.cls_name in self.rules.defect_classes
            color = (0, 0, 200) if bad else palette[d.cls_id % len(palette)]
            cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, int(3 * s))
            if d.is_defect and d.defect_prob is not None and d.defect_prob >= self.defect_thr:
                text = f"{d.cls_name} D{d.defect_prob:.2f} (was {d.det_name})"
            else:
                text = f"{d.cls_name} {d.conf:.2f}"
            self._label(out, text, (d.x1, d.y1 - int(6 * s)), 0.7 * s, int(2 * s), color, self.LABEL_BG)
        if self.rules.enable_roi and self.rules.roi:
            rx1, ry1, rx2, ry2 = self.rules.roi
            cv2.rectangle(out, (int(rx1 * w), int(ry1 * h)), (int(rx2 * w), int(ry2 * h)),
                          (0, 140, 200), int(2 * s))
        x, y = int(10 * s), int(45 * s)
        vcolor = (0, 120, 0) if verdict == "OK" else (0, 0, 200)
        y += self._label(out, f"{verdict}  Total: {len(dets)}", (x, y), 1.2 * s, int(3 * s), vcolor, self.LABEL_BG)
        for name, n in counts.items():
            y += self._label(out, f"{name}: {n}", (x, y + int(4 * s)), 0.9 * s, int(2 * s),
                             self.TEXT_DARK, self.LABEL_BG)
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


# ======================= 介面 =======================

import csv
import os
import sys
import time
from collections import Counter
from datetime import datetime

import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ======================= 背景工作執行緒 =======================
class BatchWorker(QThread):
    """F15：逐張檢測資料夾內影像"""
    one_done = pyqtSignal(object)
    progress = pyqtSignal(int, int)
    error = pyqtSignal(str)

    def __init__(self, inspector, files):
        super().__init__()
        self.inspector, self.files, self._stop = inspector, files, False

    def stop(self):
        self._stop = True

    def run(self):
        for i, f in enumerate(self.files, 1):
            if self._stop:
                break
            img = imread_unicode(f)
            if img is None:
                self.error.emit(f"無法讀取：{f}")
                continue
            try:
                self.one_done.emit(self.inspector.inspect(img, os.path.basename(f)))
            except Exception as e:
                self.error.emit(str(e))
                break
            self.progress.emit(i, len(self.files))


class CameraWorker(QThread):
    """F16：攝影機即時檢測"""
    frame_done = pyqtSignal(object, float)
    error = pyqtSignal(str)

    def __init__(self, inspector, cam_index):
        super().__init__()
        self.inspector, self.cam_index, self._stop = inspector, cam_index, False

    def stop(self):
        self._stop = True

    def run(self):
        cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            self.error.emit(f"無法開啟攝影機 {self.cam_index}")
            return
        t_prev = time.time()
        while not self._stop:
            ok, frame = cap.read()
            if not ok:
                break
            try:
                res = self.inspector.inspect(frame, f"camera_{datetime.now():%H%M%S_%f}")
            except Exception as e:
                self.error.emit(str(e))
                break
            now = time.time()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            self.frame_done.emit(res, fps)
        cap.release()


# ======================= 主視窗 =======================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("工業零件智慧檢測系統")
        self.resize(1500, 900)
        self.inspector = Inspector()
        self.results = []          # 所有檢測紀錄（F20/F21）
        self.worker = None
        self.out_dir = os.path.abspath("results")

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([330, 800, 400])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("請先載入模型權重（.pt）")

    # ---------------- 左側：控制面板 ----------------
    def _build_left_panel(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        # 1. 模型設定（F01–F03, F06 門檻）
        g = QGroupBox("1. 模型設定")
        f = QFormLayout(g)
        self.btn_model = QPushButton("載入權重 (.pt)")
        self.btn_model.clicked.connect(self.load_model)
        self.lbl_model = QLabel("未載入")
        self.lbl_model.setWordWrap(True)
        self.sld_conf, self.lbl_conf = self._slider(50, self._on_conf)
        self.sld_iou, self.lbl_iou = self._slider(50, self._on_iou)
        f.addRow(self.btn_model)
        f.addRow("模型：", self.lbl_model)
        f.addRow(self._hbox(QLabel("信心門檻"), self.sld_conf, self.lbl_conf))
        f.addRow(self._hbox(QLabel("IoU 門檻"), self.sld_iou, self.lbl_iou))
        lay.addWidget(g)

        # 1b. 兩段式瑕疵判定（F13）：先判瑕疵，再判 13/14
        g = QGroupBox("1b. 瑕疵分類（第 2 段，選用）")
        f = QFormLayout(g)
        self.btn_cls = QPushButton("載入瑕疵分類權重 (.pt)")
        self.btn_cls.clicked.connect(self.load_classifier)
        self.btn_cls_off = QPushButton("卸載")
        self.btn_cls_off.clicked.connect(self.unload_classifier)
        self.lbl_cls = QLabel("未載入（只用第 1 段判定）")
        self.lbl_cls.setWordWrap(True)
        self.chk_cls = QCheckBox("啟用：先判瑕疵，再判 13/14")
        self.chk_cls.setChecked(True)
        self.chk_cls.toggled.connect(lambda on: setattr(self.inspector, "use_cls", on))
        self.sld_dthr, self.lbl_dthr = self._slider(50, self._on_defect_thr)
        f.addRow(self._hbox(self.btn_cls, self.btn_cls_off))
        f.addRow("分類模型：", self.lbl_cls)
        f.addRow(self.chk_cls)
        f.addRow(self._hbox(QLabel("瑕疵門檻"), self.sld_dthr, self.lbl_dthr))
        lay.addWidget(g)

        # 2. 檢測來源（F15, F16）
        g = QGroupBox("2. 檢測來源")
        v = QVBoxLayout(g)
        b1 = QPushButton("開啟單張影像")
        b1.clicked.connect(self.open_image)
        b2 = QPushButton("開啟資料夾（批次檢測）")
        b2.clicked.connect(self.open_folder)
        self.spn_cam = QSpinBox()
        self.spn_cam.setRange(0, 9)
        self.btn_cam = QPushButton("開啟攝影機")
        self.btn_cam.clicked.connect(self.toggle_camera)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.clicked.connect(self.stop_worker)
        self.lbl_progress = QLabel("")
        v.addWidget(b1)
        v.addWidget(b2)
        v.addLayout(self._hbox(QLabel("攝影機編號"), self.spn_cam, self.btn_cam))
        v.addWidget(self.btn_stop)
        v.addWidget(self.lbl_progress)
        lay.addWidget(g)

        # 3. 輸出設定（F19, F20）
        g = QGroupBox("3. 輸出與警示")
        f = QFormLayout(g)
        self.edt_out = QLineEdit(self.out_dir)
        bo = QPushButton("…")
        bo.setFixedWidth(30)
        bo.clicked.connect(self.choose_out_dir)
        self.chk_save_img = QCheckBox("自動儲存標示後影像")
        self.chk_save_img.setChecked(True)
        self.chk_sound = QCheckBox("NG 時聲音警示")
        self.chk_sound.setChecked(True)
        be = QPushButton("匯出 CSV 紀錄")
        be.clicked.connect(self.export_csv)
        bc = QPushButton("清除紀錄")
        bc.clicked.connect(self.clear_records)
        f.addRow("輸出資料夾", self._hbox(self.edt_out, bo))
        f.addRow(self.chk_save_img)
        f.addRow(self.chk_sound)
        f.addRow(self._hbox(be, bc))
        lay.addWidget(g)

        lay.addStretch()
        return w

    # ---------------- 中央：影像與判定燈號 ----------------
    def _build_center(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.lbl_verdict = QLabel("—")
        self.lbl_verdict.setAlignment(Qt.AlignCenter)
        self.lbl_verdict.setFixedHeight(70)
        self._set_verdict_style(None)
        self.lbl_image = QLabel("影像顯示區")
        self.lbl_image.setAlignment(Qt.AlignCenter)
        self.lbl_image.setMinimumSize(640, 480)
        self.lbl_image.setStyleSheet("background:#222;color:#aaa;")
        self.txt_reason = QTextEdit()
        self.txt_reason.setReadOnly(True)
        self.txt_reason.setFixedHeight(110)
        self.txt_reason.setPlaceholderText("異常原因")
        self.lbl_fps = QLabel("")
        v.addWidget(self.lbl_verdict)
        v.addWidget(self.lbl_image, 1)
        v.addWidget(self.lbl_fps)
        v.addWidget(self.txt_reason)
        return w

    # ---------------- 右側：分頁 ----------------
    def _build_right_panel(self):
        tabs = QTabWidget()

        # 偵測明細（F02, F03, F04, F05）
        w = QWidget()
        v = QVBoxLayout(w)
        self.lbl_counts = QLabel("總數：0")
        self.lbl_counts.setWordWrap(True)
        self.tbl_det = self._table(["類別", "信心", "瑕疵機率", "原判", "x1", "y1", "x2", "y2"])
        v.addWidget(self.lbl_counts)
        v.addWidget(self.tbl_det)
        tabs.addTab(w, "偵測明細")

        # 判定條件（F07–F10, F13, F18）
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel("各類別規則（載入模型後自動列出類別）"))
        self.tbl_rule = self._table(["類別", "規定數量", "允許出現", "瑕疵類別"])
        v.addWidget(self.tbl_rule)
        self.chk_missing = QCheckBox("F07 缺件檢測")
        self.chk_extra = QCheckBox("F08 多件檢測")
        self.chk_wrong = QCheckBox("F09 錯件檢測")
        self.chk_defect = QCheckBox("F13 外觀瑕疵檢測")
        self.chk_roi = QCheckBox("F10 位置異常（ROI，影像比例 0~1）")
        for c in (self.chk_missing, self.chk_extra, self.chk_wrong, self.chk_defect):
            c.setChecked(True)
            v.addWidget(c)
        v.addWidget(self.chk_roi)
        self.roi_spins = []
        for val in (0.1, 0.1, 0.9, 0.9):
            s = QDoubleSpinBox()
            s.setRange(0, 1)
            s.setSingleStep(0.05)
            s.setValue(val)
            self.roi_spins.append(s)
        v.addLayout(self._hbox(QLabel("x1"), self.roi_spins[0], QLabel("y1"), self.roi_spins[1],
                               QLabel("x2"), self.roi_spins[2], QLabel("y2"), self.roi_spins[3]))
        ba = QPushButton("套用條件")
        ba.clicked.connect(self.apply_rules)
        bs = QPushButton("儲存條件…")
        bs.clicked.connect(self.save_rules)
        bl = QPushButton("載入條件…")
        bl.clicked.connect(self.load_rules)
        v.addLayout(self._hbox(ba, bs, bl))
        tabs.addTab(w, "判定條件")

        # 檢測紀錄（F15, F20）
        w = QWidget()
        v = QVBoxLayout(w)
        self.tbl_log = self._table(["檔名", "總數", "各類數量", "判定", "異常原因"])
        self.tbl_log.cellClicked.connect(self.show_record)
        v.addWidget(self.tbl_log)
        tabs.addTab(w, "檢測紀錄")

        # 統計（F21）
        w = QWidget()
        v = QVBoxLayout(w)
        self.lbl_stats = QLabel("尚無資料")
        self.lbl_stats.setStyleSheet("font-size:14px;")
        self.tbl_stats = self._table(["異常類型", "數量"])
        v.addWidget(self.lbl_stats)
        v.addWidget(self.tbl_stats)
        tabs.addTab(w, "統計")
        return tabs

    # ---------------- 小工具 ----------------
    @staticmethod
    def _hbox(*widgets):
        h = QHBoxLayout()
        for x in widgets:
            h.addWidget(x)
        return h

    @staticmethod
    def _table(headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        return t

    def _slider(self, init, slot):
        s = QSlider(Qt.Horizontal)
        s.setRange(1, 99)
        s.setValue(init)
        lbl = QLabel(f"{init / 100:.2f}")
        s.valueChanged.connect(lambda v: (lbl.setText(f"{v / 100:.2f}"), slot(v / 100)))
        return s, lbl

    def _on_conf(self, v):
        self.inspector.conf = v

    def _on_iou(self, v):
        self.inspector.iou = v

    def _on_defect_thr(self, v):
        self.inspector.defect_thr = v

    def _set_verdict_style(self, verdict):
        color = {"OK": "#1a9e3a", "NG": "#d22"}.get(verdict, "#666")
        self.lbl_verdict.setText(verdict or "—")
        self.lbl_verdict.setStyleSheet(
            f"background:{color};color:white;font-size:36px;font-weight:bold;border-radius:8px;")

    def _need_model(self):
        if self.inspector.model is None:
            QMessageBox.warning(self, "提示", "請先載入模型權重")
            return False
        return True

    # ---------------- 模型 ----------------
    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇權重", "", "YOLO 權重 (*.pt *.onnx)")
        if not path:
            return
        try:
            names = self.inspector.load_model(path)
        except Exception as e:
            QMessageBox.critical(self, "載入失敗", str(e))
            return
        self.lbl_model.setText(f"{os.path.basename(path)}\n類別：{', '.join(names.values())}")
        self._fill_rule_table(names)
        self.statusBar().showMessage("模型已載入")

    def load_classifier(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇瑕疵分類權重", "", "分類權重 (*.pt *.onnx)")
        if not path:
            return
        try:
            names = self.inspector.load_classifier(path)
        except Exception as e:
            QMessageBox.critical(self, "載入失敗", str(e))
            return
        self.lbl_cls.setText(f"{os.path.basename(path)}\n類別：{', '.join(names.values())}")
        self.statusBar().showMessage("瑕疵分類模型已載入：每顆齒輪會先判瑕疵，再判 13/14")

    def unload_classifier(self):
        self.inspector.unload_classifier()
        self.lbl_cls.setText("未載入（只用第 1 段判定）")
        self.statusBar().showMessage("已卸載瑕疵分類模型")

    def _fill_rule_table(self, names):
        self.tbl_rule.setRowCount(0)
        self.tbl_rule.setEditTriggers(QTableWidget.NoEditTriggers)
        for name in names.values():
            r = self.tbl_rule.rowCount()
            self.tbl_rule.insertRow(r)
            self.tbl_rule.setItem(r, 0, QTableWidgetItem(name))
            spn = QSpinBox()
            spn.setRange(-1, 99)
            spn.setValue(-1)
            spn.setSpecialValueText("不檢查")
            self.tbl_rule.setCellWidget(r, 1, spn)
            ca, cd = QCheckBox(), QCheckBox()
            ca.setChecked(True)
            # 名稱含 NG/defect 的類別預設勾為瑕疵類別
            low = name.lower()
            if low in ("no", "bad") or "ng" in low or "defect" in low:
                cd.setChecked(True)
                ca.setChecked(False)
            self.tbl_rule.setCellWidget(r, 2, ca)
            self.tbl_rule.setCellWidget(r, 3, cd)
        self.apply_rules()

    # ---------------- 條件設定（F18） ----------------
    def apply_rules(self):
        rules = Rules()
        for r in range(self.tbl_rule.rowCount()):
            name = self.tbl_rule.item(r, 0).text()
            n = self.tbl_rule.cellWidget(r, 1).value()
            if n >= 0:
                rules.expected_counts[name] = n
            if self.tbl_rule.cellWidget(r, 2).isChecked():
                rules.allowed_classes.append(name)
            if self.tbl_rule.cellWidget(r, 3).isChecked():
                rules.defect_classes.append(name)
        rules.enable_missing = self.chk_missing.isChecked()
        rules.enable_extra = self.chk_extra.isChecked()
        rules.enable_wrong = self.chk_wrong.isChecked()
        rules.enable_defect = self.chk_defect.isChecked()
        rules.enable_roi = self.chk_roi.isChecked()
        rules.roi = [s.value() for s in self.roi_spins]
        self.inspector.rules = rules
        self.statusBar().showMessage("判定條件已套用")

    def save_rules(self):
        self.apply_rules()
        path, _ = QFileDialog.getSaveFileName(self, "儲存條件", "rules.json", "JSON (*.json)")
        if path:
            self.inspector.rules.save(path)

    def load_rules(self):
        path, _ = QFileDialog.getOpenFileName(self, "載入條件", "", "JSON (*.json)")
        if not path:
            return
        rules = Rules.load(path)
        for r in range(self.tbl_rule.rowCount()):
            name = self.tbl_rule.item(r, 0).text()
            self.tbl_rule.cellWidget(r, 1).setValue(rules.expected_counts.get(name, -1))
            self.tbl_rule.cellWidget(r, 2).setChecked(name in rules.allowed_classes)
            self.tbl_rule.cellWidget(r, 3).setChecked(name in rules.defect_classes)
        self.chk_missing.setChecked(rules.enable_missing)
        self.chk_extra.setChecked(rules.enable_extra)
        self.chk_wrong.setChecked(rules.enable_wrong)
        self.chk_defect.setChecked(rules.enable_defect)
        self.chk_roi.setChecked(rules.enable_roi)
        if rules.roi:
            for s, v in zip(self.roi_spins, rules.roi):
                s.setValue(v)
        self.apply_rules()

    # ---------------- 檢測來源 ----------------
    def open_image(self):
        if not self._need_model():
            return
        path, _ = QFileDialog.getOpenFileName(self, "選擇影像", "", "影像 (*.jpg *.jpeg *.png *.bmp *.tif)")
        if not path:
            return
        self.apply_rules()
        img = imread_unicode(path)
        if img is None:
            QMessageBox.warning(self, "錯誤", "無法讀取影像")
            return
        self.on_result(self.inspector.inspect(img, os.path.basename(path)))

    def open_folder(self):
        if not self._need_model() or self.worker:
            return
        d = QFileDialog.getExistingDirectory(self, "選擇影像資料夾")
        if not d:
            return
        files = sorted(os.path.join(d, x) for x in os.listdir(d) if x.lower().endswith(IMG_EXT))
        if not files:
            QMessageBox.information(self, "提示", "資料夾內沒有影像")
            return
        self.apply_rules()
        self.worker = BatchWorker(self.inspector, files)
        self.worker.one_done.connect(self.on_result)
        self.worker.progress.connect(lambda i, n: self.lbl_progress.setText(f"批次進度：{i}/{n}"))
        self.worker.error.connect(lambda m: self.statusBar().showMessage(m))
        self.worker.finished.connect(self._worker_finished)
        self.worker.start()

    def toggle_camera(self):
        if isinstance(self.worker, CameraWorker):
            self.stop_worker()
            return
        if not self._need_model() or self.worker:
            return
        self.apply_rules()
        self.worker = CameraWorker(self.inspector, self.spn_cam.value())
        self.worker.frame_done.connect(self.on_camera_frame)
        self.worker.error.connect(lambda m: QMessageBox.warning(self, "攝影機", m))
        self.worker.finished.connect(self._worker_finished)
        self.worker.start()
        self.btn_cam.setText("關閉攝影機")

    def stop_worker(self):
        if self.worker:
            self.worker.stop()

    def _worker_finished(self):
        self.worker = None
        self.btn_cam.setText("開啟攝影機")
        self.statusBar().showMessage("完成")
        self.refresh_stats()

    def choose_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "選擇輸出資料夾")
        if d:
            self.edt_out.setText(d)

    # ---------------- 結果處理 ----------------
    def on_camera_frame(self, res, fps):
        self.lbl_fps.setText(f"FPS：{fps:.1f}")
        self.show_result(res)  # 攝影機畫面只顯示，不逐幀寫入紀錄
        if res.verdict == "NG" and self.chk_sound.isChecked():
            QApplication.beep()

    def on_result(self, res):
        self.results.append(res)
        self.show_result(res)
        self._append_log(res)
        if self.chk_save_img.isChecked():
            out = self.edt_out.text()
            os.makedirs(out, exist_ok=True)
            imwrite_unicode(os.path.join(out, f"result_{res.filename or 'image.jpg'}"), res.annotated)
        if res.verdict == "NG" and self.chk_sound.isChecked():
            QApplication.beep()
        if not self.worker:
            self.refresh_stats()

    def show_result(self, res):
        rgb = cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.lbl_image.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.lbl_image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._set_verdict_style(res.verdict)
        self.txt_reason.setPlainText("\n".join(res.reasons) if res.reasons else "無異常")
        self.lbl_counts.setText(f"總數：{len(res.detections)}　｜　" +
                                "　".join(f"{k}：{v}" for k, v in res.counts.items()))
        self.tbl_det.setRowCount(0)
        for d in res.detections:
            r = self.tbl_det.rowCount()
            self.tbl_det.insertRow(r)
            dp = "—" if d.defect_prob is None else f"{d.defect_prob:.2f}"
            for c, val in enumerate([d.cls_name, f"{d.conf:.2f}", dp, d.det_name or d.cls_name,
                                     d.x1, d.y1, d.x2, d.y2]):
                item = QTableWidgetItem(str(val))
                if d.is_defect:
                    item.setForeground(Qt.red)
                self.tbl_det.setItem(r, c, item)

    def show_record(self, row, _col):
        if 0 <= row < len(self.results):
            self.show_result(self.results[row])

    def _append_log(self, res):
        r = self.tbl_log.rowCount()
        self.tbl_log.insertRow(r)
        vals = [res.filename, len(res.detections),
                ", ".join(f"{k}:{v}" for k, v in res.counts.items()),
                res.verdict, "；".join(res.reasons)]
        for c, v in enumerate(vals):
            item = QTableWidgetItem(str(v))
            if c == 3 and res.verdict == "NG":
                item.setForeground(Qt.red)
            self.tbl_log.setItem(r, c, item)

    # ---------------- 輸出與統計（F20, F21） ----------------
    def export_csv(self):
        if not self.results:
            QMessageBox.information(self, "提示", "尚無檢測紀錄")
            return
        default = os.path.join(self.edt_out.text(), f"inspection_{datetime.now():%Y%m%d_%H%M%S}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "匯出 CSV", default, "CSV (*.csv)")
        if not path:
            return
        class_names = list(self.inspector.names.values())
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig 讓 Excel 正確顯示中文
            w = csv.writer(f)
            w.writerow(["檔名", "總數"] + class_names + ["判定結果", "異常原因"])
            for r in self.results:
                w.writerow([r.filename, len(r.detections)] +
                           [r.counts.get(n, 0) for n in class_names] +
                           [r.verdict, "；".join(r.reasons)])
        self.statusBar().showMessage(f"已匯出：{path}")

    def refresh_stats(self):
        n = len(self.results)
        if not n:
            self.lbl_stats.setText("尚無資料")
            self.tbl_stats.setRowCount(0)
            return
        ng = sum(r.verdict == "NG" for r in self.results)
        self.lbl_stats.setText(f"檢測總數：{n}\n合格（OK）：{n - ng}\n不合格（NG）：{ng}\n"
                               f"合格率：{(n - ng) / n:.1%}")
        cnt = Counter(t for r in self.results for t in set(r.anomaly_types))
        self.tbl_stats.setRowCount(0)
        for k, v in sorted(cnt.items()):
            r = self.tbl_stats.rowCount()
            self.tbl_stats.insertRow(r)
            self.tbl_stats.setItem(r, 0, QTableWidgetItem(k))
            self.tbl_stats.setItem(r, 1, QTableWidgetItem(str(v)))

    def clear_records(self):
        self.results.clear()
        self.tbl_log.setRowCount(0)
        self.refresh_stats()

    def closeEvent(self, e):
        self.stop_worker()
        if self.worker:
            self.worker.wait(2000)
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
