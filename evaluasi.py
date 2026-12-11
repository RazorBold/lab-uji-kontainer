"""Ukur akurasi model di foto yang TIDAK dipakai saat training, dan buat gambar
perbandingan label asli (kiri) vs tebakan model (kanan).

    python evaluasi.py
Hasil: runs/evaluasi/
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "container-damage-v2" / "weights" / "best.pt"
DS = ROOT / "dataset_gabungan"
OUT = ROOT / "runs" / "evaluasi"
CONF = 0.3
COLORS = {0: (255, 0, 255), 1: (0, 200, 255)}  # deformation ungu, rust oranye (BGR)


def draw(img, boxes, title):
    img = img.copy()
    for c, x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[int(c)], 3)
    cv2.rectangle(img, (0, 0), (img.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(img, title, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    return img


def side_by_side(model):
    out = OUT / "banding"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((DS / "test" / "images").glob("own_*")):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        gt = []
        lbl = DS / "test" / "labels" / (p.stem + ".txt")
        for line in lbl.read_text().split("\n"):
            if line.strip():
                c, x, y, w, h = map(float, line.split())
                gt.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        r = model.predict(str(p), imgsz=1024, conf=CONF, verbose=False)[0]
        pred = [(c, *b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
        cnt = lambda bs, k: sum(1 for b in bs if int(b[0]) == k)
        left = draw(img, gt, f"LABEL ASLI  penyok:{cnt(gt, 0)}  karat:{cnt(gt, 1)}")
        right = draw(img, pred, f"MODEL  penyok:{cnt(pred, 0)}  karat:{cnt(pred, 1)}")
        both = np.vstack([left, right])
        cv2.imencode(".jpg", both)[1].tofile(str(out / (p.stem[:60] + ".jpg")))
    return out


def main():
    model = YOLO(WEIGHTS)
    sets = [
        ("Foto aiscanner (6 foto, kamera target)", DS / "data_test_own.yaml", "val", "aiscanner"),
        ("Semua test (62 foto)", DS / "data.yaml", "test", "semua"),
    ]
    rows = []
    for title, data, split, name in sets:
        r = model.val(data=str(data), split=split, imgsz=1024, batch=4, workers=0,
                      conf=0.001, project=str(OUT), name=name, exist_ok=True, verbose=False)
        for i, n in r.names.items():
            p, rc, a50, a = r.box.class_result(i)
            rows.append((title, n, p, rc, a50))
    print("\n================ HASIL ================")
    for title, n, p, rc, a50 in rows:
        print(f"{title:40s} {n:12s} precision={p:.2f}  recall={rc:.2f}  mAP50={a50:.2f}")
    print("\nGambar banding (atas = label asli, bawah = model):", side_by_side(model))


if __name__ == "__main__":
    main()
