"""Memeriksa kualitas anotasi format YOLO dan menggambar kotaknya untuk dicek visual.

Struktur folder yang diharapkan:
    dataset_yolo/
    ├── classes.txt          # satu nama kelas per baris, urutan = class_id
    ├── images/  *.jpg / *.png
    └── labels/  *.txt       # nama sama dengan gambar

Pemakaian : python scripts/01_cek_anotasi.py [folder_dataset] [--maks-visual 30]
Hasil     : laporan di layar + folder cek_visual/ berisi gambar dengan kotak
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2

MIN_SISI_PX = 8
WARNA = [(0, 200, 0), (0, 140, 255), (255, 80, 0), (200, 0, 200), (0, 200, 200)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", default="dataset_yolo", help="folder dataset YOLO")
    p.add_argument(
        "--maks-visual",
        type=int,
        default=30,
        help="jumlah maksimum gambar yang disimpan di cek_visual/ (0 = simpan semua, default 30)",
    )
    args = p.parse_args()

    root = Path(args.folder)
    if not (root / "classes.txt").exists():
        raise SystemExit(
            f"Folder '{root}' atau file '{root / 'classes.txt'}' belum ada.\n"
            "Jalankan dulu 00_ambil_subset_coco.py atau 04_siapkan_dataset_projek.py."
        )

    kelas = [k.strip() for k in (root / "classes.txt").read_text(encoding="utf-8").splitlines() if k.strip()]
    gambar = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    out_dir = root / "cek_visual"
    out_dir.mkdir(exist_ok=True)
    hitung, masalah = Counter(), []
    tanpa_label, kosong, tersimpan = 0, 0, 0

    for img_path in gambar:
        img = cv2.imread(str(img_path))
        if img is None:
            masalah.append(f"{img_path.name}: gagal dibaca oleh OpenCV")
            continue
        h, w = img.shape[:2]
        lbl = root / "labels" / f"{img_path.stem}.txt"
        if not lbl.exists():
            tanpa_label += 1
            masalah.append(f"{img_path.name}: tidak ada file label")
            continue

        baris = [b for b in lbl.read_text(encoding="utf-8").splitlines() if b.strip()]
        if not baris:
            kosong += 1

        for i, b in enumerate(baris, 1):
            v = b.split()
            if len(v) != 5:
                masalah.append(f"{lbl.name} baris {i}: harus 5 angka, ada {len(v)}")
                continue
            cid, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
            if not 0 <= cid < len(kelas):
                masalah.append(f"{lbl.name} baris {i}: class_id {cid} tidak ada di classes.txt")
                continue
            if not all(0 <= t <= 1 for t in (cx, cy, bw, bh)):
                masalah.append(f"{lbl.name} baris {i}: nilai di luar 0-1 (belum dinormalisasi?)")
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            if bw * w < MIN_SISI_PX or bh * h < MIN_SISI_PX:
                masalah.append(f"{lbl.name} baris {i}: kotak sangat kecil ({bw * w:.0f}x{bh * h:.0f} px)")
            hitung[kelas[cid]] += 1
            warna = WARNA[cid % len(WARNA)]
            cv2.rectangle(img, (x1, y1), (x2, y2), warna, 2)
            cv2.putText(img, kelas[cid], (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)

        if args.maks_visual == 0 or tersimpan < args.maks_visual:
            cv2.imwrite(str(out_dir / img_path.name), img)
            tersimpan += 1

    print(f"Gambar          : {len(gambar)}")
    print(f"Tanpa file label: {tanpa_label}")
    print(f"Label kosong    : {kosong} (gambar latar tanpa objek)")
    print("Jumlah kotak per kelas:")
    for k in kelas:
        print(f"  {k:12s}: {hitung[k]}")
    print(f"\n{len(masalah)} masalah/peringatan ditemukan" + (":" if masalah else "."))
    for m in masalah[:20]:
        print("  [!]", m)
    print(f"\n{tersimpan} gambar contoh dengan kotak tersimpan di {out_dir}/ untuk dicek visual.")


if __name__ == "__main__":
    main()
