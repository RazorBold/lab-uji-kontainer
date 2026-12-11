"""Lab uji model kerusakan kontainer.

    python app.py      lalu buka http://127.0.0.1:7860

Atur parameter, lihat hasilnya langsung, bandingkan dengan label asli,
lalu simpan sebagai preset di configs/. Preset bisa dipakai di predict.py:
    python predict.py foto.jpg --preset nama_preset
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from ultralytics import YOLO

import label_store

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
CONFIGS.mkdir(exist_ok=True)
DS = ROOT / "dataset_gabungan"
TEST_OWN = DS / "test" / "images"
FOTO_BAGUS = ROOT / "aiscanner" / "foto_bagus"

CLASS_ID = {"deformation": 0, "rust": 1}
CLASS_LABEL = {0: "penyok", 1: "karat"}
# warna sama dengan web: penyok oranye, karat cyan (RGB)
CLASS_RGB = {0: (242, 140, 40), 1: (34, 184, 207)}
MATCH_IOU = 0.3  # kotak model dianggap "kena" kalau tumpang tindih >= 30% dengan label asli
# model pencari kontainer (train_locator.py): pakai v2 kalau ada, kalau tidak v1
LOCATOR = next((r for r in ("runs/container-locator-v2/weights/best.pt", "runs/container-locator/weights/best.pt")
                if (ROOT / r).exists()), "runs/container-locator/weights/best.pt")
CONTAINER_RGB = (242, 194, 48)

DEFAULTS = {
    "model": "",
    "imgsz": 1024,
    "conf_deformation": 0.30,
    "conf_rust": 0.30,
    "iou": 0.50,
    "min_area": 0.0,
    "max_area": 25.0,
    "max_det": 300,
    "agnostic": False,
    "tta": False,
    "show_classes": ["penyok", "karat"],
    "line_width": 3,
    "show_conf": True,
    "use_locator": False,
    "locator_conf": 0.60,
    "crop_pad": 3.0,
    "show_container": True,
}


# ---------- model & inferensi ----------
def list_models():
    ms = sorted((ROOT / "runs").glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.relative_to(ROOT).as_posix() for p in ms if not p.parent.parent.name.startswith("container-locator")]


@lru_cache(maxsize=4)
def load_model(rel):
    return YOLO(ROOT / rel)


@lru_cache(maxsize=256)
def raw_detect(model_rel, img_path, imgsz, iou, agnostic, tta, max_det, crop=None):
    """Jalankan model sekali dengan confidence sangat rendah; filter dilakukan belakangan.
    crop=(x1, y1, x2, y2): proses potongan itu saja, lalu kembalikan kotak ke koordinat foto asli."""
    src, ox, oy = img_path, 0, 0
    if crop:
        bgr = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        x1, y1, x2, y2 = crop
        src, ox, oy = bgr[y1:y2, x1:x2], x1, y1
    r = load_model(model_rel).predict(src, imgsz=int(imgsz), conf=0.01, iou=float(iou),
                                      agnostic_nms=bool(agnostic), augment=bool(tta),
                                      max_det=int(max_det), verbose=False)[0]
    return tuple((int(c), float(s), (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy)) for c, s, b in
                 zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()))


def locator_ready():
    return (ROOT / LOCATOR).exists()


@lru_cache(maxsize=256)
def locate(img_path):
    """Kotak kontainer paling yakin: (conf, (x1, y1, x2, y2)) atau None."""
    r = load_model(LOCATOR).predict(img_path, imgsz=640, conf=0.01, verbose=False)[0]
    if not len(r.boxes):
        return None
    i = int(r.boxes.conf.argmax())
    return float(r.boxes.conf[i]), tuple(r.boxes.xyxy[i].tolist())


def detect(img_path, cfg, W, H):
    """Alur lengkap. Hasil: (kotak kerusakan terfilter, kotak kontainer atau None, catatan)."""
    args = (cfg["model"], str(img_path), int(cfg["imgsz"]), float(cfg["iou"]),
            bool(cfg["agnostic"]), bool(cfg["tta"]), int(cfg["max_det"]))
    if not cfg.get("use_locator"):
        return filter_dets(raw_detect(*args), W, H, cfg), None, ""
    if not locator_ready():
        return filter_dets(raw_detect(*args), W, H, cfg), None, "Model pencari kontainer belum ada, jadi seluruh foto diproses."
    found = locate(str(img_path))
    if not found or found[0] < cfg["locator_conf"]:
        best = f" (paling yakin {found[0]:.2f})" if found else ""
        return filter_dets(raw_detect(*args), W, H, cfg), None, f"Kontainer tidak ditemukan{best}, jadi seluruh foto diproses."
    conf, (x1, y1, x2, y2) = found
    px, py = (x2 - x1) * cfg["crop_pad"] / 100, (y2 - y1) * cfg["crop_pad"] / 100
    crop = (max(0, int(x1 - px)), max(0, int(y1 - py)), min(W, int(x2 + px)), min(H, int(y2 + py)))
    dets = raw_detect(*args, crop=crop)
    inside = [d for d in dets if x1 <= (d[2][0] + d[2][2]) / 2 <= x2 and y1 <= (d[2][1] + d[2][3]) / 2 <= y2]
    note = f"Kontainer ditemukan (keyakinan {conf:.2f}). Hanya area di dalam kotak kuning yang diproses."
    return filter_dets(inside, W, H, cfg), (x1, y1, x2, y2), note


def read_image(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def filter_dets(dets, W, H, cfg):
    conf_min = {0: cfg["conf_deformation"], 1: cfg["conf_rust"]}
    shown = {CLASS_ID["deformation"] if s == "penyok" else CLASS_ID["rust"] for s in cfg["show_classes"]}
    out = []
    for c, s, (x1, y1, x2, y2) in dets:
        area = (x2 - x1) * (y2 - y1) / (W * H) * 100
        if c in shown and s >= conf_min[c] and cfg["min_area"] <= area <= cfg["max_area"]:
            out.append((c, s, (x1, y1, x2, y2), area))
    return out


# ---------- label asli ----------
def find_gt(img_path):
    """Label asli: hasil perbaikan manual kalau ada, kalau tidak label lama dari Roboflow."""
    return label_store.find_label(img_path)


def gt_split(img_path):
    return next((d["split"] for d in label_store.photos() if d["key"] == label_store.key_of(img_path)),
                Path(img_path).parent.parent.name)


def read_gt(lbl, W, H):
    return label_store.read_yolo(lbl, W, H)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def match(preds, gts):
    """Hitung per kelas: benar (TP), salah tebak (FP), terlewat (FN)."""
    res = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASS_LABEL}
    for c in CLASS_LABEL:
        P = sorted([p for p in preds if p[0] == c], key=lambda p: -p[1])
        G = [g[1] for g in gts if g[0] == c]
        used = set()
        for p in P:
            best, bi = 0, -1
            for i, g in enumerate(G):
                if i not in used and (v := iou(p[2], g)) > best:
                    best, bi = v, i
            if best >= MATCH_IOU:
                used.add(bi)
                res[c]["tp"] += 1
            else:
                res[c]["fp"] += 1
        res[c]["fn"] = len(G) - len(used)
    return res


# ---------- gambar ----------
def draw(img, boxes, lw, show_conf):
    img = img.copy()
    scale = max(img.shape[1] / 1600, 0.6)
    for b in boxes:
        c, (x1, y1, x2, y2) = b[0], b[2] if len(b) > 2 else b[1]
        conf = b[1] if len(b) > 2 else None
        color = CLASS_RGB[c]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, int(lw))
        if show_conf and conf is not None:
            txt = f"{conf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
            ty = max(int(y1), th + 4)
            cv2.rectangle(img, (int(x1), ty - th - 4), (int(x1) + tw + 4, ty), color, -1)
            cv2.putText(img, txt, (int(x1) + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (20, 28, 32), 1, cv2.LINE_AA)
    return img


def draw_container(img, box, conf, solid, lw):
    """Kotak kuning kontainer + label keyakinan. Putus-putus kalau di bawah ambang."""
    img = img.copy()
    x1, y1, x2, y2 = map(int, box)
    t = int(lw) + 1
    if solid:
        cv2.rectangle(img, (x1, y1), (x2, y2), CONTAINER_RGB, t)
    else:
        dash = max(12, (x2 - x1) // 60)
        for x in range(x1, x2, dash * 2):
            cv2.line(img, (x, y1), (min(x + dash, x2), y1), CONTAINER_RGB, t)
            cv2.line(img, (x, y2), (min(x + dash, x2), y2), CONTAINER_RGB, t)
        for y in range(y1, y2, dash * 2):
            cv2.line(img, (x1, y), (x1, min(y + dash, y2)), CONTAINER_RGB, t)
            cv2.line(img, (x2, y), (x2, min(y + dash, y2)), CONTAINER_RGB, t)
    scale = max(img.shape[1] / 1400, 0.6)
    txt = f"kontainer {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 2)
    ty = y1 + th + 8 if y1 < th + 8 else y1
    cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty), CONTAINER_RGB, -1)
    cv2.putText(img, txt, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (20, 28, 32), 2, cv2.LINE_AA)
    return img


# ---------- konfigurasi ----------
def cfg_from(*vals):
    return dict(zip(DEFAULTS.keys(), vals))


def list_presets():
    return sorted(p.stem for p in CONFIGS.glob("*.json"))


def save_preset(name, *vals):
    name = "".join(ch for ch in (name or "").strip() if ch.isalnum() or ch in "-_ ").strip().replace(" ", "_")
    if not name:
        return gr.update(), "Isi nama preset dulu, misalnya `penyok_ketat`."
    cfg = cfg_from(*vals)
    (CONFIGS / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    return gr.update(choices=list_presets(), value=name), f"Preset **{name}** disimpan di `configs/{name}.json`."


def load_preset(name):
    if not name or not (CONFIGS / f"{name}.json").exists():
        return [gr.update()] * len(DEFAULTS) + ["Pilih preset yang mau dimuat."]
    cfg = {**DEFAULTS, **json.loads((CONFIGS / f"{name}.json").read_text())}
    models = list_models()
    if cfg["model"] not in models:
        cfg["model"] = models[0] if models else ""
    return [cfg[k] for k in DEFAULTS] + [f"Preset **{name}** dimuat."]


# ---------- aksi utama ----------
def run(img_path, *vals):
    if not img_path:
        return None, None, pd.DataFrame(), "Pilih foto contoh di kiri, atau unggah foto kontainer."
    cfg = cfg_from(*vals)
    if not cfg["model"]:
        return None, None, pd.DataFrame(), "Belum ada model. Latih dulu dengan `python ada.py`."
    img = read_image(img_path)
    H, W = img.shape[:2]
    kept, cbox, note = detect(img_path, cfg, W, H)
    out = draw(img, kept, cfg["line_width"], cfg["show_conf"])
    cnote = ""
    if cfg.get("show_container") and locator_ready():
        found = locate(str(img_path))
        if found:
            cconf, box = found
            passed = cconf >= cfg["locator_conf"]
            out = draw_container(out, box, cconf, passed, cfg["line_width"])
            cnote = (f"Kotak kontainer: keyakinan **{cconf:.2f}**"
                     + ("." if passed else f", di bawah ambang {cfg['locator_conf']:.2f} (garis putus-putus = tidak dipakai)."))
        else:
            cnote = "Model pencari tidak menemukan kontainer di foto ini."

    df = pd.DataFrame([{"jenis": CLASS_LABEL[c], "keyakinan": round(s, 2), "luas (% foto)": round(a, 2),
                        "x1": int(b[0]), "y1": int(b[1]), "x2": int(b[2]), "y2": int(b[3])}
                       for c, s, b, a in sorted(kept, key=lambda k: -k[1])])
    n = {c: sum(1 for k in kept if k[0] == c) for c in CLASS_LABEL}
    lines = [f"Model menemukan **{n[0]} penyok** dan **{n[1]} karat**."] + ([f"\n{note}"] if note else []) + ([f"\n{cnote}"] if cnote else [])

    gt_img = None
    lbl = find_gt(img_path)
    if lbl:
        gts = read_gt(lbl, W, H)
        gt_img = draw(img, gts, cfg["line_width"], False)
        m = match(kept, gts)
        lines.append("")
        lines.append("| | Benar | Salah tebak | Terlewat |")
        lines.append("|---|---|---|---|")
        for c in CLASS_LABEL:
            lines.append(f"| {CLASS_LABEL[c]} | {m[c]['tp']} | {m[c]['fp']} | {m[c]['fn']} |")
        src = "hasil perbaikan manual" if lbl.parent == label_store.FIX else "label Roboflow"
        split = gt_split(img_path)
        lines.append(f"\nDibandingkan dengan {src} (foto {split or 'baru'}).")
        if split == "train":
            lines.append("\nFoto ini ikut dipakai saat training, jadi hasilnya terlihat lebih bagus dari kenyataan. "
                         "Untuk menilai akurasi, pakai foto berlabel **Test**.")
    else:
        lines.append("\nFoto ini tidak punya label asli, jadi hanya hasil model yang ditampilkan.")
    return (img, out), gt_img, df, "\n".join(lines)


def run_batch(*vals):
    cfg = cfg_from(*vals)
    files = sorted(TEST_OWN.glob("own_*"))
    if not files:
        return "Folder test aiscanner kosong. Jalankan `python gabung_dataset.py <zip>` dulu."
    tot = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASS_LABEL}
    for f in files:
        img = read_image(f)
        H, W = img.shape[:2]
        m = match(detect(f, cfg, W, H)[0], read_gt(find_gt(f), W, H))
        for c in CLASS_LABEL:
            for k in tot[c]:
                tot[c][k] += m[c][k]
    rows = ["| | Benar | Salah tebak | Terlewat | Precision | Recall |", "|---|---|---|---|---|---|"]
    for c in CLASS_LABEL:
        t = tot[c]
        p = t["tp"] / (t["tp"] + t["fp"]) if t["tp"] + t["fp"] else 0
        r = t["tp"] / (t["tp"] + t["fn"]) if t["tp"] + t["fn"] else 0
        rows.append(f"| {CLASS_LABEL[c]} | {t['tp']} | {t['fp']} | {t['fn']} | {p:.0%} | {r:.0%} |")
    return (f"Hasil di **{len(files)} foto test aiscanner** dengan pengaturan sekarang:\n\n" + "\n".join(rows) +
            "\n\nPrecision: dari kotak yang dibuat model, berapa yang benar. "
            "Recall: dari kerusakan yang ada, berapa yang ketemu.")


def sample_choices():
    items = [(f"Test · {p.stem.replace('own_', '').split('_png')[0]}", str(p)) for p in sorted(TEST_OWN.glob("own_*"))]
    items += [(f"Foto bagus · {p.stem}", str(p)) for p in sorted(FOTO_BAGUS.glob("*.png"))]
    return items


# ---------- perbaiki label ----------
LABELS = ["penyok", "karat"]
FILTERS = ["Belum dibenahi", "Sudah dibenahi", "Belum berlabel", "Foto test", "Semua foto"]
SPLIT_TXT = {"test": "test", "val": "validasi", "train": "training", None: "belum berlabel"}


def fix_items(flt):
    items = label_store.photos()
    keep = {"Belum dibenahi": lambda d: not d["fixed"], "Sudah dibenahi": lambda d: d["fixed"],
            "Belum berlabel": lambda d: d["split"] is None, "Foto test": lambda d: d["split"] == "test"}
    return [d for d in items if keep.get(flt, lambda d: True)(d)]


def fix_choices(flt):
    return [(f"{'✓' if d['fixed'] else '·'}  {d['key']}  ({SPLIT_TXT[d['split']]})", d["key"]) for d in fix_items(flt)]


def fix_progress():
    items = label_store.photos()
    done = sum(d["fixed"] for d in items)
    return (f"**{done} dari {len(items)} foto** sudah dibenahi. "
            f"Kalau sudah cukup banyak, latih ulang model dengan `python latih_ulang.py`.")


def model_guess(path, conf):
    models = list_models()
    if not models:
        return []
    return [(c, b) for c, s, b in raw_detect(models[0], str(path), 1024, 0.5, False, False, 300) if s >= conf]


def to_annot(img, boxes):
    return {"image": img, "boxes": [
        {"xmin": int(b[0]), "ymin": int(b[1]), "xmax": int(b[2]), "ymax": int(b[3]),
         "label": LABELS[c], "color": CLASS_RGB[c]} for c, b in boxes]}


def from_annot(val):
    """Kotak dari editor -> [(kelas, (x1, y1, x2, y2))], plus jumlah kotak tanpa jenis."""
    boxes, nolabel = [], 0
    for b in (val or {}).get("boxes") or []:
        if b.get("label") in LABELS:
            boxes.append((LABELS.index(b["label"]), (b["xmin"], b["ymin"], b["xmax"], b["ymax"])))
        else:
            nolabel += 1
    return boxes, nolabel


def fix_load(key, conf):
    """Buka foto di editor. Hasil: editor, state, keterangan, sembunyikan=False."""
    d = next((d for d in label_store.photos() if d["key"] == key), None)
    if not d:
        return None, None, "Pilih foto di kiri.", False
    img = read_image(d["path"])
    H, W = img.shape[:2]
    if d["fixed"]:
        boxes, src = label_store.read_yolo(label_store.FIX / f"{key}.txt", W, H), "hasil perbaikanmu sebelumnya"
    elif d["old"]:
        boxes, src = label_store.read_yolo(d["old"], W, H), "label Roboflow lama"
    elif d["split"] != "test":
        boxes, src = model_guess(d["path"], conf), f"tebakan model (keyakinan ≥ {conf:.2f}), belum dicek"
    else:
        boxes, src = [], "kosong"
    n = {c: sum(1 for b in boxes if b[0] == c) for c in CLASS_LABEL}
    info = (f"**{key}**, foto {SPLIT_TXT[d['split']]}. Kotak awal dari {src}: "
            f"{n[0]} penyok, {n[1]} karat.")
    if d["split"] == "test":
        info += ("\n\n**Ini foto test.** Benahi dengan teliti dan cukup sekali. Tombol tebakan model dimatikan "
                 "di sini supaya angka akurasi tetap jujur.")
    state = {"key": key, "W": W, "H": H, "img": img, "test": d["split"] == "test", "hidden": []}
    return to_annot(img, boxes), state, info, False


def fix_toggle_hide(hide, val, state):
    """Sembunyikan kotak untuk melihat foto polos. Kotak disimpan sementara, tidak hilang."""
    if not state:
        return gr.update(), state
    boxes, _ = from_annot(val)
    if hide:
        state["hidden"] = state["hidden"] + boxes
        return to_annot(state["img"], []), state
    all_boxes, state["hidden"] = state["hidden"] + boxes, []
    return to_annot(state["img"], all_boxes), state


def fix_add_guess(val, state, conf):
    if not state:
        return gr.update(), "Pilih foto dulu."
    if state["test"]:
        return gr.update(), "Foto test: tebakan model sengaja tidak ditampilkan."
    boxes, _ = from_annot(val)
    have = boxes + state["hidden"]
    path = next(d["path"] for d in label_store.photos() if d["key"] == state["key"])
    new = [g for g in model_guess(path, conf)
           if all(not (g[0] == h[0] and iou(g[1], h[1]) >= MATCH_IOU) for h in have)]
    return (to_annot(state["img"], boxes + new),
            f"Ditambah **{len(new)}** kotak tebakan model yang belum ada. Hapus yang salah sebelum menyimpan.")


def fix_save(val, state, flt, go_next):
    """Simpan label, lalu (kalau go_next) buka foto berikutnya di daftar."""
    if not state:
        return gr.update(), "Pilih foto dulu.", fix_progress()
    boxes, nolabel = from_annot(val)
    boxes += state["hidden"]
    if nolabel:
        return (gr.update(), f"Ada **{nolabel} kotak tanpa jenis**. Klik dua kali kotaknya lalu pilih penyok atau karat.",
                fix_progress())
    order = [d["key"] for d in fix_items(flt)]
    n = label_store.save_fix(state["key"], boxes, state["W"], state["H"])
    msg = f"Tersimpan: **{state['key']}**, {n} kotak" + (" (foto tanpa kerusakan)." if n == 0 else ".")
    choices = fix_choices(flt)
    nxt = state["key"]
    if go_next:
        i = order.index(state["key"]) if state["key"] in order else -1
        rest = [k for k in order[i + 1:] if k in {c[1] for c in choices}]
        nxt = rest[0] if rest else (choices[0][1] if choices else None)
        if nxt is None or nxt == state["key"]:
            msg += " Semua foto di daftar ini sudah selesai."
            nxt = state["key"] if state["key"] in {c[1] for c in choices} else None
    return gr.update(choices=choices, value=nxt), msg, fix_progress()


def fix_reset(state, conf):
    if not state:
        return None, None, "Pilih foto dulu.", False, fix_progress()
    label_store.reset_fix(state["key"])
    out = fix_load(state["key"], conf)
    return (*out[:2], "Perbaikan foto ini dihapus, kembali ke label awal.\n\n" + out[2], out[3], fix_progress())


def build_fix_tab():
    from gradio_image_annotation import image_annotator
    first = fix_choices(FILTERS[0])
    with gr.Row(equal_height=False):
        with gr.Column(scale=0, min_width=330, elem_id="panel-1"):
            gr.HTML('<div class="phead">Pilih foto</div>')
            with gr.Column(elem_id="pbody-1"):
                flt = gr.Dropdown(FILTERS, value=FILTERS[0], label="Tampilkan")
                pick = gr.Dropdown(first, value=None, label="Foto (✓ = sudah dibenahi)")
                progress = gr.Markdown(fix_progress(), elem_classes="sub")

                hide = gr.Checkbox(False, label="Sembunyikan kotak",
                                   info="Lihat foto polos dulu untuk mencari yang terlewat. Kotak tidak hilang.")
                conf = gr.Slider(0.05, 0.9, 0.30, step=0.01, label="Keyakinan tebakan model",
                                 info="Lebih rendah = lebih banyak usulan.")
                guess_btn = gr.Button("Tambah usulan model", variant="secondary")

                with gr.Accordion("Cara pakai", open=True):
                    gr.Markdown(
                        "- `C` gambar kotak baru, lalu pilih jenisnya\n"
                        "- `D` geser atau ubah ukuran kotak\n"
                        "- Klik dua kali kotak untuk ganti jenis\n"
                        "- Klik kotak, lalu `Delete` untuk hapus\n"
                        "- Scroll untuk zoom, `Spasi` untuk kembali", elem_classes="howto")
                with gr.Accordion("Apa yang dilabeli", open=False):
                    gr.Markdown(
                        "**Dilabeli:** penyok (cekungan atau bengkok) dan karat (bercak cokelat atau oranye yang jelas).\n\n"
                        "**Jangan:** bekas cat, tambalan warna, bayangan, stiker, tulisan, kotoran.\n\n"
                        "Pastikan **semua** kerusakan di foto dikotaki.", elem_classes="howto")
                reset_btn = gr.Button("Batalkan perbaikan foto ini", variant="stop", size="sm")

        with gr.Column(scale=1, min_width=560, elem_id="stagecol-1"):
            info = gr.Markdown("Pilih foto di kiri.", elem_classes="result")
            with gr.Column(elem_id="stage-1"):
                gr.HTML('<div class="legend"><span class="d"><b>Penyok</b></span><span class="r"><b>Karat</b></span></div>')
                editor = image_annotator(label_list=LABELS, label_colors=[CLASS_RGB[0], CLASS_RGB[1]],
                                         image_type="filepath", sources=[], show_label=False, height=620,
                                         box_thickness=3, handle_size=6, boxes_alpha=0.15,
                                         show_clear_button=False, show_remove_button=True,
                                         show_download_button=False, interactive=True)
            with gr.Row(elem_classes="bar"):
                msg = gr.Markdown(elem_classes="sub")
                save_btn = gr.Button("Simpan", variant="secondary", scale=0, min_width=120)
                next_btn = gr.Button("Simpan & foto berikutnya", variant="primary", scale=0, min_width=240)

    state = gr.State(None)
    pick.change(fix_load, [pick, conf], [editor, state, info, hide])
    flt.change(lambda f: gr.update(choices=fix_choices(f), value=None), flt, pick)
    hide.input(fix_toggle_hide, [hide, editor, state], [editor, state])
    guess_btn.click(fix_add_guess, [editor, state, conf], [editor, msg])
    save_btn.click(lambda v, s, f: fix_save(v, s, f, False), [editor, state, flt], [pick, msg, progress])
    next_btn.click(lambda v, s, f: fix_save(v, s, f, True), [editor, state, flt], [pick, msg, progress])
    reset_btn.click(fix_reset, [state, conf], [editor, state, info, hide, progress])
    return pick


# ---------- tampilan ----------
CSS = """
:root, .dark {
  --steel: #E6EBEC; --panel: #FFFFFF; --ink: #1A2428; --muted: #52636A; --hull: #1E4D5C;
  --hull-soft: #D7E3E6; --stage: #16242A; --marker: #F2C230; --dent: #F28C28; --rust: #22B8CF;
}
html, body, gradio-app { background: var(--steel) !important; }
.gradio-container { background: var(--steel) !important; color: var(--ink);
  width: 100% !important; max-width: none !important; margin: 0 !important; padding: 0 16px !important; }
footer { display: none !important; }

/* judul */
#title { padding: 0.4rem 0 0.1rem; }
.titlebar { display: flex; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.gradio-container .main { padding: 8px 0 16px !important; }
.gradio-container .main, .gradio-container main.contain, .gradio-container .wrap.svelte-zxu34v { max-width: none !important; width: 100% !important; }
#title h1 { font-family: 'Saira Stencil One', 'Barlow', sans-serif; font-weight: 400; font-size: 2rem;
  letter-spacing: 0.05em; color: var(--hull); margin: 0; line-height: 1; }
#title p { color: var(--muted); margin: 0; font-size: 0.95rem; }

/* tab utama */
#mainTabs { background: transparent !important; border: none !important; }
#mainTabs > .tab-wrapper { border-bottom: 2px solid var(--hull-soft); margin-bottom: 12px; }
#mainTabs > .tab-wrapper button { font-size: 1rem; font-weight: 600; color: var(--muted); padding: 0.55rem 1rem; }
#mainTabs > .tab-wrapper button.selected { color: var(--hull); }

/* panel pengaturan: lebar tetap, ringkas */
[id^="panel-"] { background: var(--panel) !important; border-radius: 6px; padding: 0 !important; gap: 0 !important;
  border: 1px solid #D3DCDE; overflow: hidden; }
[id^="panel-"] .phead { background: var(--hull); color: #fff; padding: 0.6rem 0.9rem; font-weight: 600; font-size: 0.98rem; }
[id^="panel-"] [id^="pbody-"] { padding: 0.7rem 0.8rem 0.9rem !important; gap: 0.55rem !important; }
[id^="panel-"] .block { border: none !important; box-shadow: none !important; padding: 0 !important; background: transparent !important; }
[id^="panel-"] .html-container { padding: 0 !important; }
[id^="panel-"] .form, [id^="panel-"] .block, [id^="panel-"] fieldset { background: transparent !important; border: none !important; }
[id^="panel-"] .block-title, [id^="panel-"] label > span:first-child { font-size: 0.9rem; }
[id^="panel-"] .label-wrap { font-weight: 600 !important; color: var(--hull) !important; font-size: 0.95rem !important;
  border-top: 1px solid #DCE3E5; padding: 0.6rem 0 0.4rem !important; }
[id^="panel-"] .label-wrap span { color: var(--hull) !important; }
.sub { font-size: 0.86rem; color: var(--muted); margin: -0.2rem 0 0.1rem; }

/* meja lampu: foto di latar gelap */
[id^="stagecol-"] { gap: 12px !important; }
[id^="stage-"] { background: var(--stage) !important; border-radius: 6px; padding: 10px !important; gap: 8px !important; }
[id^="stage-"] .tab-wrapper { border-bottom: 1px solid #2E4249; }
[id^="stage-"] .tab-wrapper button { color: #9FB3B9 !important; font-weight: 500; }
[id^="stage-"] .tab-wrapper button.selected { color: var(--marker) !important; }
[id^="stage-"] .tab-wrapper button.selected::after { background: var(--marker) !important; }
[id^="stage-"] .tabitem, [id^="stage-"] .tabs { background: transparent !important; border: none !important; padding: 0 !important; }
[id^="stage-"] .block, [id^="stage-"] .image-container, [id^="stage-"] .image-frame, [id^="stage-"] .wrap { background: transparent !important; border: none !important; }
[id^="stage-"] .legend { color: #DCE6E8; }
[id^="stage-"] .legend b { color: #DCE6E8; }
[id^="stage-"] .hint, [id^="stage-"] .hint p { color: #9FB3B9 !important; font-size: 0.88rem; margin: 0; }
[id^="stage-"] .icon-button, [id^="stage-"] button.icon { color: #DCE6E8 !important; }
[id^="stage-"] img.preview { background: transparent !important; }
[id^="stage-"] .icon-wrap { background: var(--marker) !important; color: var(--ink) !important; }
[id^="stage-"] .inner, [id^="stage-"] .icon.center { background: var(--marker) !important; }
[id^="stage-"] .icon-button-wrapper { background: rgba(22,36,42,0.85) !important; }
[id^="stage-"] .icon-button-wrapper button { background: transparent !important; color: #DCE6E8 !important; }

.legend { display: flex; gap: 1.1rem; font-size: 0.92rem; padding: 2px 4px; flex-wrap: wrap; }
.legend span::before { content: ""; display: inline-block; width: 0.85rem; height: 0.85rem;
  border: 3px solid currentColor; margin-right: 0.4rem; vertical-align: -2px; }
.legend .d { color: var(--dent); } .legend .r { color: var(--rust); } .legend .c { color: var(--marker); }
.legend b { font-weight: 500; }

/* bar atas & hasil */
.bar { background: var(--panel); border: 1px solid #D3DCDE; border-radius: 6px; padding: 8px 10px !important;
  align-items: end !important; gap: 8px !important; }
.bar .block { border: none !important; box-shadow: none !important; padding: 0 !important; }
.block.result { background: var(--panel) !important; border: 1px solid #D3DCDE !important; border-radius: 6px; padding: 10px 14px !important; }
.prose.result { border: none !important; padding: 0 !important; }
.result table { font-size: 0.92rem; margin-top: 0.4rem; border-collapse: collapse; }
.result th, .result td { padding: 0.3rem 0.9rem !important; border: 1px solid #D3DCDE !important; }
.result th { background: var(--hull-soft); color: var(--hull); font-weight: 600; }
.result p { margin: 0.25rem 0; }
.howto { font-size: 0.9rem; color: #33434A; }
.howto ul { padding-left: 1.1rem; margin: 0.2rem 0; }

button.primary { background: var(--marker) !important; color: var(--ink) !important; border: none !important; font-weight: 600 !important; }
button.primary:hover { background: #E0B11F !important; }
button.secondary { background: var(--hull-soft) !important; color: var(--hull) !important; border: none !important; font-weight: 600 !important; }
button.secondary:hover { background: #C7D7DB !important; }
@media (min-width: 1024px) {
  [id^="panel-"] { position: sticky; top: 12px; max-height: calc(100vh - 24px); overflow-y: auto; }
}
@media (max-width: 1023px) { [id^="panel-"] { flex: 1 1 100% !important; max-width: none !important; } }
button:focus-visible, input:focus-visible { outline: 3px solid var(--marker) !important; outline-offset: 2px; }
"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Saira+Stencil+One&display=swap" rel="stylesheet">')

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Barlow"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    slider_color="#1E4D5C",
    checkbox_background_color_selected="#1E4D5C",
    block_label_text_color="#1E4D5C",
    block_info_text_color="#4F5F65",
    body_text_color_subdued="#4F5F65",
)


def build():
    models = list_models()
    d = {**DEFAULTS, "model": models[0] if models else ""}
    with gr.Blocks(title="Lab uji model kontainer") as demo:
        with gr.Column(elem_id="title"):
            gr.HTML("<div class='titlebar'><h1>LAB UJI KONTAINER</h1><p>Uji dan perbaiki model deteksi penyok dan karat.</p></div>")
        with gr.Tabs(elem_id="mainTabs"):
            with gr.Tab("Uji model"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=0, min_width=330, elem_id="panel-2"):
                        gr.HTML('<div class="phead">Pengaturan</div>')
                        with gr.Column(elem_id="pbody-2"):
                            sample = gr.Dropdown(sample_choices(), label="Foto contoh", value=None)
                            gr.Markdown("Foto *Test* tidak dipakai saat training, jadi paling jujur untuk diuji.", elem_classes="sub")
                            image = gr.Image(type="filepath", label="Atau unggah foto", sources=["upload"], height=130)

                            conf_d = gr.Slider(0.05, 0.95, d["conf_deformation"], step=0.01, label="Keyakinan penyok minimal")
                            conf_r = gr.Slider(0.05, 0.95, d["conf_rust"], step=0.01, label="Keyakinan karat minimal")
                            gr.Markdown("Naikkan kalau banyak tebakan palsu, turunkan kalau banyak yang terlewat.", elem_classes="sub")

                            with gr.Accordion("Model", open=False):
                                model = gr.Dropdown(models, value=d["model"], label="Model (paling atas = terbaru)")
                                imgsz = gr.Radio([640, 1024, 1280], value=d["imgsz"], label="Resolusi proses (px)",
                                                 info="Lebih besar = penyok kecil lebih terlihat, tapi lebih lambat.")
                                tta = gr.Checkbox(d["tta"], label="Variasi gambar (TTA), 3x lebih lambat")

                            with gr.Accordion("Cari kontainer dulu", open=False):
                                use_locator = gr.Checkbox(d["use_locator"], label="Proses area kontainer saja",
                                                          info="Langit, crane, pohon, dan lantai tidak dikotaki. Pakai untuk foto adegan utuh."
                                                          + ("" if locator_ready() else " Model pencarinya belum ada."))
                                locator_conf = gr.Slider(0.05, 0.95, d["locator_conf"], step=0.01, label="Keyakinan kontainer minimal")
                                crop_pad = gr.Slider(0, 15, d["crop_pad"], step=0.5, label="Margin potongan (%)")

                            with gr.Accordion("Penyaringan kotak", open=False):
                                iou_ = gr.Slider(0.1, 0.9, d["iou"], step=0.05, label="Batas tumpang tindih (IoU)",
                                                 info="Lebih kecil = kotak yang menumpuk lebih banyak digabung.")
                                min_area = gr.Slider(0, 2, d["min_area"], step=0.01, label="Luas kotak minimal (% foto)")
                                max_area = gr.Slider(0.5, 100, d["max_area"], step=0.5, label="Luas kotak maksimal (% foto)")
                                max_det = gr.Slider(10, 300, d["max_det"], step=10, label="Jumlah kotak maksimal")
                                agnostic = gr.Checkbox(d["agnostic"], label="Satu tempat satu jenis")

                            with gr.Accordion("Tampilan", open=False):
                                show_classes = gr.CheckboxGroup(["penyok", "karat"], value=d["show_classes"], label="Tampilkan")
                                line_width = gr.Slider(1, 8, d["line_width"], step=1, label="Tebal garis")
                                show_conf = gr.Checkbox(d["show_conf"], label="Angka keyakinan")
                                show_container = gr.Checkbox(d["show_container"], label="Kotak kontainer",
                                                             info="Putus-putus = di bawah ambang, tidak dipakai.")

                    with gr.Column(scale=1, min_width=560, elem_id="stagecol-2"):
                        with gr.Row(elem_classes="bar"):
                            preset = gr.Dropdown(list_presets(), label="Preset tersimpan", scale=3, min_width=160)
                            load_btn = gr.Button("Muat", variant="secondary", scale=1, min_width=80)
                            preset_name = gr.Textbox(label="Simpan pengaturan ini sebagai", placeholder="misalnya penyok_ketat",
                                                     scale=3, min_width=160)
                            save_btn = gr.Button("Simpan preset", variant="primary", scale=1, min_width=120)
                        preset_msg = gr.Markdown(elem_classes="sub")
                        with gr.Column(elem_id="stage-2"):
                            gr.HTML('<div class="legend"><span class="d"><b>Penyok</b></span><span class="r"><b>Karat</b></span>'
                                    '<span class="c"><b>Area kontainer</b></span></div>')
                            with gr.Tabs():
                                with gr.Tab("Foto ↔ hasil model"):
                                    gr.Markdown("Geser garis: kiri foto asli, kanan hasil model.", elem_classes="hint")
                                    out_img = gr.ImageSlider(show_label=False, interactive=False, height=640, max_height=640,
                                                             format="jpeg", buttons=["download", "fullscreen"])
                                with gr.Tab("Label asli"):
                                    gt_img = gr.Image(show_label=False, interactive=False, height=640)
                        summary = gr.Markdown("Pilih foto contoh di kiri, atau unggah foto kontainer.", elem_classes="result")
                        with gr.Accordion("Daftar deteksi", open=False):
                            table = gr.Dataframe(show_label=False, interactive=False, wrap=True, max_height=360)
                        with gr.Row(elem_classes="bar"):
                            batch_btn = gr.Button("Uji ke semua foto test", variant="secondary", scale=0, min_width=220)
                            batch_out = gr.Markdown()

            with gr.Tab("Perbaiki label"):
                build_fix_tab()

        params = [model, imgsz, conf_d, conf_r, iou_, min_area, max_area, max_det,
                  agnostic, tta, show_classes, line_width, show_conf, use_locator, locator_conf, crop_pad, show_container]
        outputs = [out_img, gt_img, table, summary]

        sample.change(lambda p: p, sample, image)
        image.change(run, [image] + params, outputs)
        for p in params:
            (p.release if isinstance(p, gr.Slider) else p.change)(run, [image] + params, outputs)
        batch_btn.click(run_batch, params, batch_out)
        save_btn.click(save_preset, [preset_name] + params, [preset, preset_msg])
        load_btn.click(load_preset, preset, params + [preset_msg]).then(run, [image] + params, outputs)
    return demo


if __name__ == "__main__":
    if list_models():
        print("Memuat model...")
        load_model(list_models()[0]).predict(np.zeros((640, 640, 3), np.uint8), imgsz=1024, verbose=False)
    # Di Docker: HOST=0.0.0.0 supaya bisa diakses dari luar container. Port tetap 7860.
    in_docker = os.getenv("IN_DOCKER") == "1"
    build().launch(css=CSS, head=HEAD, theme=THEME, inbrowser=not in_docker,
                   server_name=os.getenv("HOST", "0.0.0.0" if in_docker else "127.0.0.1"),
                   server_port=int(os.getenv("PORT", "7860")))
