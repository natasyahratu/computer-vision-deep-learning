import hashlib
import random
import shutil
from pathlib import Path

import kagglehub
from PIL import Image

JUMLAH_PER_KELAS = 400
RASIO = {"train": 0.70, "val": 0.15, "test": 0.15}
KELAS = {"car": "Cars", "motorcycle": "Motorcycles"}
TUJUAN = Path(__file__).resolve().parent / "dataset"

sumber = Path(kagglehub.dataset_download("mohamedmaher5/vehicle-classification"))

if TUJUAN.exists():
    shutil.rmtree(TUJUAN)

random.seed(42)
sudah_ada = set()

for kelas, nama_folder in KELAS.items():
    folder = next(p for p in sumber.rglob(nama_folder) if p.is_dir())

    valid = []
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        sidik = hashlib.md5(file.read_bytes()).hexdigest()
        if sidik in sudah_ada:
            continue
        try:
            with Image.open(file) as gambar:
                gambar.convert("RGB").load()
        except Exception:
            continue
        sudah_ada.add(sidik)
        valid.append(file)

    if len(valid) < JUMLAH_PER_KELAS:
        raise SystemExit(f"Gambar {kelas} hanya {len(valid)}")

    dipilih = random.sample(valid, JUMLAH_PER_KELAS)
    n_train = round(JUMLAH_PER_KELAS * RASIO["train"])
    n_val = round(JUMLAH_PER_KELAS * RASIO["val"])
    bagian = {
        "train": dipilih[:n_train],
        "val": dipilih[n_train:n_train + n_val],
        "test": dipilih[n_train + n_val:],
    }

    for nama, daftar in bagian.items():
        keluar = TUJUAN / nama / kelas
        keluar.mkdir(parents=True, exist_ok=True)
        for i, file in enumerate(daftar, 1):
            shutil.copy(file, keluar / f"{kelas}_{nama}_{i:03d}{file.suffix.lower()}")
        print(f"{nama:5s} {kelas:10s} {len(daftar)}")

print("Selesai:", TUJUAN)
