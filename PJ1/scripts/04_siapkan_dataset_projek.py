"""Menyiapkan dataset deteksi YOLO untuk PJ1 dari dataset gambar TransferLearning (car & motorcycle).

Dataset di ../TransferLearning/dataset/ berisi 800 gambar klasifikasi (400 car, 400 motorcycle)
yang sudah terdeduplikasi. Script ini:
  1. Mengumpulkan seluruh gambar car & motorcycle dari train/val/test lalu memastikan bebas duplikat (MD5).
  2. Membuat anotasi bounding box awal format YOLO menggunakan model pretrained COCO (yolo26n.pt)
     untuk kelas COCO 2 (car -> class_id 0) dan COCO 3 (motorcycle -> class_id 1).
     Berbeda dengan versi sebelumnya yang hanya melabeli 1 kelas sesuai nama folder, script ini
     menyimpan SEMUA deteksi car dan motorcycle pada tiap gambar agar kendaraan lain di latar tidak
     menjadi false-positive saat evaluasi.
  3. Menyimpan hasil di Pj1_projek/dataset_yolo/ (images/, labels/, classes.txt, CATATAN_LABEL.txt).

Pemakaian:
  python scripts/04_siapkan_dataset_projek.py --sumber ../TransferLearning/dataset --out Pj1_projek/dataset_yolo
"""
import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

COCO_KE_YOLO = {
    2: 0,  # COCO 'car' -> 0: car
    3: 1,  # COCO 'motorcycle' -> 1: motorcycle
}
KELAS = ["car", "motorcycle"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sumber", default="../TransferLearning/dataset", help="folder dataset TransferLearning")
    p.add_argument("--out", default="Pj1_projek/dataset_yolo", help="folder keluaran dataset YOLO")
    p.add_argument("--model", default="yolo26n.pt", help="model pretrained COCO untuk pelabelan awal")
    p.add_argument("--conf", type=float, default=0.25, help="ambang confidence minimum (default 0.25)")
    p.add_argument("--device", default=None, help="0 untuk GPU, cpu untuk CPU (default otomatis)")
    args = p.parse_args()

    sumber = Path(args.sumber)
    if not sumber.exists():
        raise SystemExit(f"Folder sumber '{sumber}' tidak ditemukan.")

    kandidat = []
    sudah_ada = set()
    for path in sorted(sumber.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            sidik = hashlib.md5(path.read_bytes()).hexdigest()
            if sidik in sudah_ada:
                continue
            sudah_ada.add(sidik)
            kandidat.append(path)

    print(f"Total gambar unik ditemukan di {sumber}: {len(kandidat)}")
    out_dir = Path(args.out)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    (out_dir / "classes.txt").write_text("\n".join(KELAS) + "\n", encoding="utf-8")

    model = YOLO(args.model)
    berlabel, tanpa_kotak = 0, 0
    hitung_kotak = Counter()

    for idx, img_path in enumerate(kandidat, 1):
        pred_kwargs = dict(
            source=str(img_path),
            conf=args.conf,
            classes=list(COCO_KE_YOLO.keys()),
            verbose=False,
        )
        if args.device is not None:
            pred_kwargs["device"] = args.device
        hasil = model.predict(**pred_kwargs)[0]

        baris = []
        if hasil.boxes is not None and len(hasil.boxes) > 0:
            cls_ids = hasil.boxes.cls.tolist()
            xywhn = hasil.boxes.xywhn.tolist()
            for c_coco, (cx, cy, bw, bh) in zip(cls_ids, xywhn):
                c_coco_int = int(c_coco)
                if c_coco_int not in COCO_KE_YOLO:
                    continue
                cid = COCO_KE_YOLO[c_coco_int]
                baris.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                hitung_kotak[KELAS[cid]] += 1

        if not baris:
            tanpa_kotak += 1
            continue

        berlabel += 1
        kelas_asal = img_path.parent.name.lower()
        nama_baru = f"{kelas_asal}_{berlabel:04d}{img_path.suffix.lower()}"
        shutil.copy(img_path, out_dir / "images" / nama_baru)
        (out_dir / "labels" / f"{Path(nama_baru).stem}.txt").write_text(
            "\n".join(baris) + "\n", encoding="utf-8"
        )

        if idx % 100 == 0 or idx == len(kandidat):
            print(f"  Diproses {idx}/{len(kandidat)} | berlabel={berlabel} | dilewati={tanpa_kotak}")

    catatan = [
        f"Sumber gambar             : {sumber.as_posix()} ({len(kandidat)} gambar unik)",
        f"Gambar berlabel otomatis  : {berlabel} (model {args.model}/COCO, conf {args.conf})",
        f"Gambar tanpa kotak        : {tanpa_kotak} (dilewati)",
        f"Jumlah kotak              : car={hitung_kotak['car']}, motorcycle={hitung_kotak['motorcycle']}",
        "Mode pelabelan            : multi-kelas (semua car & motorcycle dalam 1 gambar diberi label).",
        "Periksa kualitas anotasi dengan: python scripts/01_cek_anotasi.py " + out_dir.as_posix(),
    ]
    (out_dir / "CATATAN_LABEL.txt").write_text("\n".join(catatan) + "\n", encoding="utf-8")
    print("\n" + "\n".join(catatan))


if __name__ == "__main__":
    main()
