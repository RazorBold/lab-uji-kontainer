"""Latih ulang (fine-tune) model container-damage dengan dataset_gabungan/,
lalu bandingkan model lama vs baru di foto aiscanner saja (test_own).
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_gabungan" / "data.yaml"
DATA_TEST_OWN = ROOT / "dataset_gabungan" / "data_test_own.yaml"
OLD = ROOT / "runs" / "container-damage" / "weights" / "best.pt"
NAME = "container-damage-v2"


def main():
    model = YOLO(OLD)  # lanjut dari model lama, bukan dari nol
    model.train(
        data=str(DATA),
        epochs=80,
        imgsz=1024,        # foto panorama lebar: resolusi lebih tinggi supaya penyok kecil terlihat
        batch=4,           # aman untuk GPU 4 GB
        patience=20,
        project=str(ROOT / "runs"),
        name=NAME,
        exist_ok=True,
        workers=2,
    )

    new = ROOT / "runs" / NAME / "weights" / "best.pt"
    print("\n=== Perbandingan di foto aiscanner (test_own) ===")
    for label, w in [("model lama", OLD), ("model baru", new)]:
        m = YOLO(w).val(data=str(DATA_TEST_OWN), imgsz=1024, batch=4, plots=False, verbose=False)
        per = {n: round(float(m.box.maps[i]), 3) for i, n in m.names.items()}
        print(f"{label}: mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f} | mAP50-95 per kelas={per}")


if __name__ == "__main__":
    main()
