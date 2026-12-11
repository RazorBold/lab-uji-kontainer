"""Gabungkan dataset Roboflow Universe (dataset/) dengan label buatan sendiri
(export COCO dari Roboflow) jadi satu dataset YOLO di dataset_gabungan/.

Kelas akhir: 0 deformation, 1 rust. Kelas lain (mis. hole) dibuang karena
contohnya terlalu sedikit untuk dilatih.

Pakai:
    python gabung_dataset.py "proyek-container-....coco (1).zip"
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "dataset"                 # Roboflow Universe container-damage v2
OUT = ROOT / "dataset_gabungan"
CLASSES = ["deformation", "rust"]
REPEAT_OWN_TRAIN = 3                    # foto sendiri diulang di train supaya bobotnya lebih besar


def coco_to_yolo(split_dir: Path, img_out: Path, lbl_out: Path) -> dict:
    d = json.loads((split_dir / "_annotations.coco.json").read_text())
    cats = {c["id"]: c["name"] for c in d["categories"]}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    stats = {"img": 0, "skipped": {}}
    for im in d["images"]:
        W, H = im["width"], im["height"]
        lines = []
        for a in anns.get(im["id"], []):
            name = cats[a["category_id"]]
            if name not in CLASSES:
                stats["skipped"][name] = stats["skipped"].get(name, 0) + 1
                continue
            x, y, w, h = a["bbox"]
            lines.append(f"{CLASSES.index(name)} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        stem = "own_" + Path(im["file_name"]).stem
        shutil.copy2(split_dir / im["file_name"], img_out / (stem + Path(im["file_name"]).suffix))
        (lbl_out / (stem + ".txt")).write_text("\n".join(lines))
        stats["img"] += 1
    return stats


def main(zip_path: str):
    base_names = yaml.safe_load((BASE / "data.yaml").read_text())["names"]
    assert base_names == CLASSES, f"urutan kelas dataset dasar beda: {base_names}"

    if OUT.exists():
        shutil.rmtree(OUT)
    tmp = OUT / "_own_raw"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)

    lists = {}
    for split, base_split in [("train", "train"), ("val", "valid"), ("test", "test")]:
        img_out, lbl_out = OUT / split / "images", OUT / split / "labels"
        img_out.mkdir(parents=True)
        lbl_out.mkdir(parents=True)
        # dataset Roboflow Universe
        for f in (BASE / base_split / "images").iterdir():
            shutil.copy2(f, img_out / ("rf_" + f.name))
            shutil.copy2(BASE / base_split / "labels" / (f.stem + ".txt"), lbl_out / ("rf_" + f.stem + ".txt"))
        # label sendiri
        st = coco_to_yolo(tmp / base_split, img_out, lbl_out)
        print(f"{split}: +{st['img']} foto sendiri, kelas dibuang: {st['skipped'] or '-'}")
        imgs = sorted(img_out.iterdir())
        if split == "train":
            own = [p for p in imgs if p.name.startswith("own_")]
            imgs = imgs + own * (REPEAT_OWN_TRAIN - 1)
        lists[split] = OUT / f"{split}.txt"
        lists[split].write_text("\n".join(str(p) for p in imgs))
    shutil.rmtree(tmp)

    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "train.txt", "val": "val.txt", "test": "test.txt",
        "nc": len(CLASSES), "names": CLASSES,
    }, sort_keys=False))
    # set uji khusus foto aiscanner saja, untuk membandingkan model lama vs baru secara adil
    (OUT / "test_own.txt").write_text("\n".join(
        str(p) for p in sorted((OUT / "test" / "images").iterdir()) if p.name.startswith("own_")))
    (OUT / "data_test_own.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "train.txt", "val": "test_own.txt",
        "nc": len(CLASSES), "names": CLASSES,
    }, sort_keys=False))
    print("selesai:", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
