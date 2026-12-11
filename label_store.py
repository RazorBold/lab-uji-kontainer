"""Tempat simpan label hasil perbaikan manual (tab "Perbaiki label" di app.py).

Setiap foto aiscanner/foto_bagus punya satu kunci (nama file, titik diganti strip,
sama seperti nama dari Roboflow). Label dicari dengan urutan:
    1. label_perbaikan/labels/<kunci>.txt   hasil perbaikan manual
    2. dataset_gabungan/<split>/labels/own_<kunci>_png.rf.*.txt   label lama dari Roboflow
Format YOLO: "kelas cx cy w h" (0..1). File kosong = foto ini memang tidak ada kerusakan.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOTO_BAGUS = ROOT / "aiscanner" / "foto_bagus"
DS = ROOT / "dataset_gabungan"
FIX = ROOT / "label_perbaikan" / "labels"
SPLITS = ("train", "val", "test")


def key_of(name) -> str:
    name = Path(str(name)).name
    m = re.match(r"own_(.*)_png\.rf\.", name)
    stem = m.group(1) if m else Path(name).stem
    return stem.replace(".", "-")


def _old_labels():
    out = {}
    for split in SPLITS:
        for p in (DS / split / "labels").glob("own_*.txt"):
            out[key_of(p.name)] = (split, p)
    return out


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def photos():
    """Semua foto yang bisa dilabeli: list dict(key, path, split, old, fixed)."""
    old = _old_labels()
    items = []
    for p in FOTO_BAGUS.glob("*.png"):
        k = key_of(p.name)
        split, lbl = old.get(k, (None, None))
        items.append({"key": k, "path": p, "split": split, "old": lbl, "fixed": (FIX / f"{k}.txt").exists()})
    order = {"test": 0, "val": 1, "train": 2, None: 3}
    return sorted(items, key=lambda d: (order[d["split"]], _natural(d["key"])))


def find_label(img_path):
    """Label terbaik untuk foto ini (perbaikan dulu, lalu label lama), atau None."""
    k = key_of(img_path)
    if (FIX / f"{k}.txt").exists():
        return FIX / f"{k}.txt"
    return _old_labels().get(k, (None, None))[1]


def read_yolo(lbl, W, H):
    boxes = []
    for line in Path(lbl).read_text().split("\n"):
        if line.strip():
            c, x, y, w, h = map(float, line.split()[:5])
            boxes.append((int(c), ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
    return boxes


def save_fix(key, boxes, W, H):
    """boxes: [(kelas, (x1, y1, x2, y2))] dalam piksel."""
    FIX.mkdir(parents=True, exist_ok=True)
    lines = []
    for c, (x1, y1, x2, y2) in boxes:
        x1, x2 = sorted((max(0, min(W, x1)), max(0, min(W, x2))))
        y1, y2 = sorted((max(0, min(H, y1)), max(0, min(H, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    (FIX / f"{key}.txt").write_text("\n".join(lines))
    return len(lines)


def reset_fix(key):
    (FIX / f"{key}.txt").unlink(missing_ok=True)
