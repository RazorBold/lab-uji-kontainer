"""Latih model pencari kontainer (1 kelas: container).

    python train_locator.py "container_locator-....coco.zip"                         # label sendiri saja
    python train_locator.py "container_locator-....coco.zip" "Shipping Containers.v1i.yolov11.zip"

Zip pertama: export COCO label sendiri (kelas 'container').
Zip berikutnya (opsional): dataset YOLO dari Roboflow Universe. Kelas yang berarti dinding samping
(lihat SIDE_CLASSES) jadi 'container'; kelas lain (pintu depan/belakang) dibuang sehingga area itu
dipelajari sebagai "bukan dinding samping".

Model: runs/<NAME>/weights/best.pt
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dataset_locator"
NAME = "container-locator-v2"
SIDE_CLASSES = {"container", "container_side", "containers", "shipping container", "shipping-container"}
REPEAT_OWN_TRAIN = 3   # foto sendiri diulang supaya tidak tenggelam di dataset luar
SPLITS = [("train", "train"), ("val", "valid"), ("test", "test")]


def add_own_coco(zip_path, raw):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw)
    for split, src in SPLITS:
        d = json.loads((raw / src / "_annotations.coco.json").read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        anns = {}
        for a in d["annotations"]:
            if cats[a["category_id"]] == "container":
                anns.setdefault(a["image_id"], []).append(a["bbox"])
        for im in d["images"]:
            W, H = im["width"], im["height"]
            stem = "own_" + Path(im["file_name"]).stem
            shutil.copy2(raw / src / im["file_name"], OUT / split / "images" / (stem + Path(im["file_name"]).suffix))
            lines = [f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"
                     for x, y, w, h in anns.get(im["id"], [])]
            (OUT / split / "labels" / (stem + ".txt")).write_text("\n".join(lines))
        print(f"  sendiri {split}: {len(d['images'])} foto")


def add_extra_yolo(zip_path, raw, tag):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw)
    names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
    keep = {i for i, n in enumerate(names) if n.lower() in SIDE_CLASSES}
    print(f"  {Path(zip_path).name}: kelas dipakai {[names[i] for i in keep]}, dibuang {[n for i, n in enumerate(names) if i not in keep]}")
    for split, src in SPLITS:
        imgdir = raw / src / "images"
        if not imgdir.exists():
            continue
        n_img = n_box = 0
        for img in imgdir.iterdir():
            lbl = raw / src / "labels" / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if parts and int(parts[0]) in keep and len(parts) == 5:
                        lines.append("0 " + " ".join(parts[1:]))
            stem = f"{tag}_{img.stem}"
            shutil.copy2(img, OUT / split / "images" / (stem + img.suffix))
            (OUT / split / "labels" / (stem + ".txt")).write_text("\n".join(lines))
            n_img += 1
            n_box += len(lines)
        print(f"  {tag} {split}: {n_img} foto, {n_box} kotak dinding samping")


def build(own_zip, extra_zips):
    if OUT.exists():
        shutil.rmtree(OUT)
    for split, _ in SPLITS:
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
    add_own_coco(own_zip, OUT / "_raw_own")
    for i, z in enumerate(extra_zips):
        add_extra_yolo(z, OUT / f"_raw_ext{i}", f"ext{i}")
    for p in OUT.glob("_raw_*"):
        shutil.rmtree(p)

    train = sorted((OUT / "train" / "images").iterdir())
    train += [p for p in train if p.name.startswith("own_")] * (REPEAT_OWN_TRAIN - 1)
    (OUT / "train.txt").write_text("\n".join(str(p) for p in train))
    for name, prefix in [("test_own", "own_"), ("test_ext", "ext")]:
        files = [p for p in sorted((OUT / "test" / "images").iterdir()) if p.name.startswith(prefix)]
        (OUT / f"{name}.txt").write_text("\n".join(str(p) for p in files))
    base = {"path": str(OUT), "nc": 1, "names": ["container"]}
    data = OUT / "data.yaml"
    data.write_text(yaml.safe_dump({**base, "train": "train.txt", "val": "val/images", "test": "test/images"}, sort_keys=False))
    for name in ("test_own", "test_ext"):
        (OUT / f"data_{name}.yaml").write_text(yaml.safe_dump({**base, "train": "train.txt", "val": f"{name}.txt"}, sort_keys=False))
    return data


def main(own_zip, *extra_zips):
    data = build(own_zip, extra_zips)
    YOLO("yolo11n.pt").train(
        data=str(data), epochs=80, imgsz=640, batch=8, patience=20,
        project=str(ROOT / "runs"), name=NAME, exist_ok=True, workers=2,
    )
    print("\n=== Perbandingan (mAP50 / mAP50-95) ===")
    models = [("v1 (panorama saja)", ROOT / "runs" / "container-locator" / "weights" / "best.pt"),
              ("v2 (gabungan)", ROOT / "runs" / NAME / "weights" / "best.pt")]
    for test in ("test_own", "test_ext"):
        if not (OUT / f"{test}.txt").read_text().strip():
            continue
        for label, w in models:
            if w.exists():
                m = YOLO(w).val(data=str(OUT / f"data_{test}.yaml"), imgsz=640, batch=8, workers=0, plots=False, verbose=False)
                print(f"{test:9s} {label:20s} mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
