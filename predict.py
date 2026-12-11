"""Coba model container-damage ke gambar/video/folder/webcam.

Contoh:
    python predict.py foto.jpg
    python predict.py folder_foto/
    python predict.py video.mp4
    python predict.py 0                        # webcam
    python predict.py foto.jpg --conf 0.4
    python predict.py folder/ --preset penyok_ketat   # pakai preset dari app.py (configs/)
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "container-damage-v2" / "weights" / "best.pt"  # model lama: runs/container-damage


def load_preset(name):
    path = ROOT / "configs" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"Preset '{name}' tidak ada di configs/. Simpan dulu lewat app.py.")
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", nargs="?", default=str(ROOT / "dataset" / "test" / "images"),
                   help="gambar, folder, video, atau 0 untuk webcam (default: test set)")
    p.add_argument("--conf", type=float, default=0.25, help="ambang confidence (diabaikan kalau pakai --preset)")
    p.add_argument("--preset", help="nama preset di configs/ yang dibuat lewat app.py")
    p.add_argument("--show", action="store_true", help="tampilkan jendela hasil langsung")
    p.add_argument("--name", default="predict", help="nama folder hasil di runs/")
    args = p.parse_args()

    cfg = load_preset(args.preset) if args.preset else None
    weights = ROOT / cfg["model"] if cfg and cfg.get("model") else WEIGHTS
    model = YOLO(weights)
    names = model.names

    if cfg:
        conf_min = {"deformation": cfg["conf_deformation"], "rust": cfg["conf_rust"]}
        shown = {"deformation" if s == "penyok" else "rust" for s in cfg["show_classes"]}
        kwargs = dict(conf=min(conf_min.values()), imgsz=int(cfg["imgsz"]), iou=cfg["iou"],
                      agnostic_nms=cfg["agnostic"], augment=cfg["tta"], max_det=int(cfg["max_det"]),
                      line_width=int(cfg["line_width"]))
        print(f"Pakai preset '{args.preset}' dengan model {weights.relative_to(ROOT)}")
    else:
        kwargs = dict(conf=args.conf, imgsz=1024)

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    source = 0 if args.source == "0" else args.source
    if not cfg:  # tanpa preset: simpan ala Ultralytics (mendukung video & webcam)
        kwargs.update(save=True, show=args.show, project=str(ROOT / "runs"), name=args.name, exist_ok=True)
    results = model.predict(source=source, stream=True, verbose=False, **kwargs)

    locator = None
    if cfg and cfg.get("use_locator"):
        lp = next((ROOT / "runs" / n / "weights" / "best.pt" for n in ("container-locator-v2", "container-locator")
                   if (ROOT / "runs" / n / "weights" / "best.pt").exists()), ROOT / "runs" / "container-locator" / "weights" / "best.pt")
        if lp.exists():
            locator = YOLO(lp)
        else:
            print("Model pencari kontainer belum ada (jalankan train_locator.py); seluruh foto diproses.")

    for r in results:
        if cfg:
            H, W = r.orig_shape
            cbox = None
            if locator is not None:
                lr = locator.predict(r.orig_img, imgsz=640, conf=cfg["locator_conf"], verbose=False)[0]
                if len(lr.boxes):
                    cbox = lr.boxes.xyxy[int(lr.boxes.conf.argmax())].tolist()
            keep = []
            for i, (c, s, b) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())):
                n = names[int(c)]
                area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H) * 100
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                in_box = cbox is None or (cbox[0] <= cx <= cbox[2] and cbox[1] <= cy <= cbox[3])
                if n in shown and s >= conf_min[n] and cfg["min_area"] <= area <= cfg["max_area"] and in_box:
                    keep.append(i)
            r = r[keep]
            r.save(filename=str(out_dir / (Path(r.path).stem + ".jpg")),
                   conf=cfg["show_conf"], line_width=int(cfg["line_width"]))
        counts = {}
        for c in r.boxes.cls.tolist():
            counts[names[int(c)]] = counts.get(names[int(c)], 0) + 1
        summary = ", ".join(f"{n}: {k}" for n, k in counts.items()) or "tidak ada kerusakan terdeteksi"
        print(f"{Path(r.path).name} -> {summary}")

    print(f"\nGambar hasil (dengan kotak) tersimpan di: {out_dir}")


if __name__ == "__main__":
    main()
