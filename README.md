# Lab Uji Kontainer

Aplikasi web untuk menguji dan memperbaiki model deteksi kerusakan dinding kontainer (penyok dan karat), berbasis YOLO11 dan Gradio.

- **Uji model**: pilih atau unggah foto, geser ambang keyakinan dan filter, lalu bandingkan foto asli dengan hasil model dengan garis geser. Pengaturan bisa disimpan sebagai preset.
- **Cari kontainer dulu** (opsional): model kedua mencari kontainer dulu, jadi langit, crane, pohon, dan lantai tidak ikut dikotaki.
- **Perbaiki label**: benahi kotak penyok/karat langsung di browser (tambah, geser, hapus), lalu latih ulang model dengan `latih_ulang.py`.

## Jalankan dengan Docker

```bash
git clone https://github.com/RazorBold/lab-uji-kontainer.git
cd lab-uji-kontainer
docker compose up -d --build
```

Buka `http://<ip-vm>:7860`. Aplikasi berjalan di CPU. Satu foto butuh beberapa detik, dan foto pertama lebih lama karena model baru dimuat.

Perintah lain:

```bash
docker compose logs -f        # lihat log
docker compose down           # hentikan
git pull && docker compose up -d --build   # perbarui
```

### Folder yang dipasang ke container

| Folder di VM | Isi | Wajib? |
|---|---|---|
| `runs/` | Model (`*/weights/best.pt`). Model terbaru otomatis paling atas di aplikasi. | Ya, sudah ada di repo |
| `configs/` | Preset pengaturan | Ya, sudah ada di repo |
| `label_perbaikan/` | Label hasil tab "Perbaiki label" | Ya, terisi saat dipakai |
| `aiscanner/foto_bagus/` | Foto untuk tab "Perbaiki label" dan daftar foto contoh | Opsional, salin sendiri |
| `dataset_gabungan/` | Label lama dan foto test, untuk tab "Label asli" dan "Uji ke semua foto test" | Opsional, salin sendiri |

Foto dan dataset tidak ada di repo ini. Tanpa folder opsional, aplikasi tetap jalan: foto bisa diunggah langsung dari browser.

Port bisa diubah di `docker-compose.yml` (bagian `ports`). Port di dalam container tetap 7860.

## Jalankan tanpa Docker

Python 3.11:

```bash
pip install torch torchvision          # atau versi CUDA kalau ada GPU NVIDIA
pip install -r requirements.txt
python app.py
```

## Skrip lain

| Skrip | Fungsi |
|---|---|
| `predict.py` | Deteksi dari baris perintah, bisa memakai preset: `python predict.py foto.jpg --preset pas` |
| `latih_ulang.py` | Latih ulang model dengan label hasil perbaikan (butuh GPU dan dataset) |
| `ada.py`, `gabung_dataset.py`, `train_gabungan.py`, `train_locator.py`, `evaluasi.py` | Riwayat training: model awal, gabung dataset, model v2, model pencari kontainer, evaluasi |

## Model

- `runs/container-damage-v2/weights/best.pt`: deteksi penyok (`deformation`) dan karat (`rust`), YOLO11s, imgsz 1024.
- `runs/container-locator-v2/weights/best.pt`: mencari kontainer di foto, YOLO11n, imgsz 640.

## Sumber data

- Model kerusakan dilatih dari dataset [container-damage](https://universe.roboflow.com/containernumbers/container-damage-wkmvj/dataset/2) (containernumbers, Roboflow Universe, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) dan foto kontainer yang dilabeli sendiri.
- Model pencari kontainer juga dilatih dengan dataset *Shipping Containers* oleh Alex Wong di Roboflow Universe, lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
