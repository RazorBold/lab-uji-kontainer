"""Latih ulang model kerusakan dengan label hasil perbaikan di tab "Perbaiki label".

    python latih_ulang.py            susun dataset baru lalu latih
    python latih_ulang.py --siapkan  susun dataset saja (untuk dicek dulu)

Data yang dipakai:
  - dataset/ (Roboflow Universe), sama seperti sebelumnya
  - foto aiscanner/foto_bagus: label perbaikan kalau ada, kalau tidak label Roboflow lama.
    Foto yang belum pernah berlabel ikut masuk kalau sudah kamu benahi (masuk ke training).
Pembagian train/val/test foto lama tidak berubah, jadi perbandingan model lama vs baru adil.
Model baru dilatih lanjut dari model terbaru, hasilnya runs/container-damage-vN.
"""
import re
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

import label_store

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "dataset"
OUT = ROOT / "dataset_v3"
CLASSES = ["deformation", "rust"]
REPEAT_OWN_TRAIN = 3


def build_dataset():
    if OUT.exists():
        shutil.rmtree(OUT)
    count = {"fix": 0, "lama": 0, "baru": 0, "dilewati": 0}
    for split, base_split in [("train", "train"), ("val", "valid"), ("test", "test")]:
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
        for f in (BASE / base_split / "images").iterdir():
            shutil.copy2(f, OUT / split / "images" / ("rf_" + f.name))
            shutil.copy2(BASE / base_split / "labels" / (f.stem + ".txt"), OUT / split / "labels" / ("rf_" + f.stem + ".txt"))

    for d in label_store.photos():
        fix = label_store.FIX / f"{d['key']}.txt"
        if fix.exists():
            lbl = fix
            count["fix"] += 1
            if d["split"] is None:
                count["baru"] += 1
        elif d["old"]:
            lbl = d["old"]
            count["lama"] += 1
        else:
            count["dilewati"] += 1
            continue
        split = d["split"] or "train"
        stem = "own_" + d["key"]
        shutil.copy2(d["path"], OUT / split / "images" / (stem + d["path"].suffix))
        shutil.copy2(lbl, OUT / split / "labels" / (stem + ".txt"))

    for split in ("train", "val", "test"):
        imgs = sorted((OUT / split / "images").iterdir())
        if split == "train":
            imgs += [p for p in imgs if p.name.startswith("own_")] * (REPEAT_OWN_TRAIN - 1)
        (OUT / f"{split}.txt").write_text("\n".join(str(p) for p in imgs))
    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "train.txt", "val": "val.txt", "test": "test.txt",
        "nc": len(CLASSES), "names": CLASSES}, sort_keys=False))
    (OUT / "test_own.txt").write_text("\n".join(
        str(p) for p in sorted((OUT / "test" / "images").iterdir()) if p.name.startswith("own_")))
    (OUT / "data_test_own.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "train.txt", "val": "test_own.txt",
        "nc": len(CLASSES), "names": CLASSES}, sort_keys=False))

    print(f"Foto aiscanner: {count['fix']} pakai label perbaikan ({count['baru']} di antaranya foto baru), "
          f"{count['lama']} pakai label lama, {count['dilewati']} belum berlabel (dilewati).")
    return count


def latest_model():
    ms = [p for p in (ROOT / "runs").glob("container-damage*/weights/best.pt")]
    return max(ms, key=lambda p: p.stat().st_mtime)


def next_name():
    nums = [int(m.group(1)) for p in (ROOT / "runs").glob("container-damage-v*")
            if (m := re.fullmatch(r"container-damage-v(\d+)", p.name))]
    return f"container-damage-v{max(nums + [2]) + 1}"


def main():
    count = build_dataset()
    if "--siapkan" in sys.argv:
        print("Dataset siap di", OUT)
        return
    if count["fix"] == 0:
        print("Belum ada label yang dibenahi. Benahi dulu di tab 'Perbaiki label' (python app.py).")
        return

    old, name = latest_model(), next_name()
    print(f"Melatih {name} dari {old.relative_to(ROOT)}")
    YOLO(old).train(data=str(OUT / "data.yaml"), epochs=80, imgsz=1024, batch=4, patience=20,
                    project=str(ROOT / "runs"), name=name, exist_ok=True, workers=0)

    new = ROOT / "runs" / name / "weights" / "best.pt"
    print("\n=== Perbandingan di foto test aiscanner (label sudah termasuk perbaikan) ===")
    for label, w in [("model lama", old), ("model baru", new)]:
        m = YOLO(w).val(data=str(OUT / "data_test_own.yaml"), imgsz=1024, batch=4, plots=False,
                        verbose=False, workers=0)
        per = {n: round(float(m.box.maps[i]), 3) for i, n in m.names.items()}
        print(f"{label}: mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f} | per kelas={per}")
    print(f"\nModel baru: runs/{name}/weights/best.pt (otomatis paling atas di app.py)")


if __name__ == "__main__":
    main()
