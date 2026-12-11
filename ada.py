"""Training YOLO11 untuk deteksi kerusakan kontainer (deformation, rust).

Dataset: Roboflow Universe - containernumbers/container-damage-wkmvj v2 (CC BY 4.0)
"""
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"


def make_data_yaml() -> Path:
    """data.yaml dari Roboflow memakai path '../train/images' yang salah arah
    untuk Ultralytics, jadi tulis ulang dengan path absolut."""
    src = yaml.safe_load((DATASET / "data.yaml").read_text())
    fixed = {
        "path": str(DATASET),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": src["nc"],
        "names": src["names"],
    }
    out = DATASET / "data_local.yaml"
    out.write_text(yaml.safe_dump(fixed, sort_keys=False))
    return out


def main():
    data = make_data_yaml()

    model = YOLO("yolo11s.pt")  # pretrained COCO; ganti ke yolo11n.pt kalau VRAM kecil
    model.train(
        data=str(data),
        epochs=100,
        imgsz=640,
        batch=16,          # turunkan ke 8 kalau out-of-memory
        patience=25,       # stop otomatis kalau val tidak membaik
        project=str(ROOT / "runs"),
        name="container-damage",
        workers=2,         # aman untuk Windows
    )

    # Evaluasi model terbaik di test set
    best = YOLO(ROOT / "runs" / "container-damage" / "weights" / "best.pt")
    metrics = best.val(data=str(data), split="test")
    print(f"Test mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":  # wajib di Windows karena dataloader multiprocessing
    main()
