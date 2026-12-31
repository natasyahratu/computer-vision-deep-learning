"""Membagi dataset YOLO menjadi train/val/test dan membuat data.yaml untuk Ultralytics.

Masukan  : dataset_yolo/ (classes.txt, images/, labels/) hasil anotasi
Keluaran : dataset_v1/ atau dataset_pj1/
           ├── data.yaml
           ├── images/{train,val,test}/
           └── labels/{train,val,test}/

Pemakaian : python scripts/05_split_dataset_yolo.py [folder_masukan] [folder_keluaran]
Jalankan SETELAH 01_cek_anotasi.py diperiksa.
"""
import random
import shutil
import sys
from pathlib import Path

PROPORSI = {"train": 0.7, "val": 0.2, "test": 0.1}


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset_yolo")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "dataset_v1")
    random.seed(42)

    kelas = [k.strip() for k in (src / "classes.txt").read_text(encoding="utf-8").splitlines() if k.strip()]
    gambar = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gambar = [g for g in gambar if (src / "labels" / f"{g.stem}.txt").exists()]
    random.shuffle(gambar)

    if dst.exists():
        shutil.rmtree(dst)

    n = len(gambar)
    n_train = int(n * PROPORSI["train"])
    n_val = int(n * PROPORSI["val"])
    bagian = {
        "train": gambar[:n_train],
        "val": gambar[n_train:n_train + n_val],
        "test": gambar[n_train + n_val:],
    }

    for nama, daftar in bagian.items():
        (dst / "images" / nama).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / nama).mkdir(parents=True, exist_ok=True)
        for g in daftar:
            shutil.copy(g, dst / "images" / nama / g.name)
            shutil.copy(src / "labels" / f"{g.stem}.txt", dst / "labels" / nama / f"{g.stem}.txt")
        print(f"{nama:5s}: {len(daftar)} gambar")

    yaml_lines = [
        f"path: {dst.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ] + [f"  {i}: {k}" for i, k in enumerate(kelas)]
    (dst / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"\ndata.yaml dibuat di {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
