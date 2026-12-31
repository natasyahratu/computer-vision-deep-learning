"""Praktik terpadu minggu 4-7, tahap 3-5: melatih, tuning, memilih, dan menguji model YOLO.

Eksperimen yang dijalankan (pengaturan lain SAMA untuk semua):
  E1 pretrained : model pretrained COCO (transfer learning)      -> baseline
  E2 scratch    : arsitektur sama, bobot acak (tanpa transfer)   -> pembanding
  E3 tuning     : E1 + SATU perubahan (default imgsz=640)        -> eksperimen tuning
Model terbaik dipilih dengan mAP50-95 pada data VAL, lalu diuji SEKALI pada data TEST.

Pemakaian:
  python scripts/06_latih_bandingkan.py --nim 4222401005 --nama "Natasyahratu Zulharni" --data Pj1_projek/dataset_pj1/data.yaml --out-dir Pj1_projek --device 0
  python scripts/06_latih_bandingkan.py --nim 4222401005 --nama "Natasyahratu Zulharni" --data P3_P4_coco/dataset_v1/data.yaml --out-dir P3_P4_coco --device 0
"""
import argparse
import csv
import getpass
import hashlib
import platform
import time
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


def sidik_jari_dataset(root: Path) -> str:
    """Hash isi semua file label: dataset sama -> kode sama."""
    h = hashlib.sha256()
    for f in sorted((root / "labels").rglob("*.txt")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12].upper()


def parse_nilai(teks: str):
    try:
        return int(teks)
    except ValueError:
        try:
            return float(teks)
        except ValueError:
            return teks


def ringkas_per_kelas(metrics, judul: str) -> list[str]:
    baris = [f"  {judul}:", f"  {'Kelas':15s}{'P':>8s}{'R':>8s}{'mAP50':>9s}{'mAP50-95':>10s}"]
    names = metrics.names
    for idx, cid in enumerate(metrics.box.ap_class_index):
        p_c, r_c, ap50_c, ap_c = metrics.box.class_result(idx)
        baris.append(f"  {names[int(cid)]:15s}{p_c:8.3f}{r_c:8.3f}{ap50_c:9.3f}{ap_c:10.3f}")
    return baris


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nim", required=True)
    p.add_argument("--nama", required=True)
    p.add_argument("--data", default="dataset_v1/data.yaml")
    p.add_argument("--out-dir", default=".", help="folder penyimpanan hasil_praktik/ dan laporan .txt/.csv")
    p.add_argument("--model", default="yolo26n", help="nama model tanpa ekstensi, misal yolo26n atau yolov8n")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0 untuk GPU pertama, cpu untuk CPU (default: otomatis)")
    p.add_argument("--ubah", default="imgsz=640", help="SATU perubahan untuk E3, format kunci=nilai")
    args = p.parse_args()

    kunci, nilai_str = args.ubah.split("=", 1)
    nilai = parse_nilai(nilai_str)

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise SystemExit(f"{data_yaml} tidak ditemukan. Jalankan dulu 05_split_dataset_yolo.py.")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    project_dir = out_dir / "hasil_praktik"

    def latih(nama: str, model_file: str, pretrained: bool, **ubah):
        cfg = dict(
            data=str(data_yaml.resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=0,
            deterministic=True,
            project=str(project_dir),
            name=nama,
            exist_ok=True,
            pretrained=pretrained,
            plots=True,
            verbose=False,
        )
        if args.device is not None:
            cfg["device"] = args.device
        cfg.update(ubah)

        print(f"\n=== {nama}: {model_file} | pretrained={pretrained} | {ubah or 'pengaturan dasar'} ===")
        model = YOLO(model_file)
        t0 = time.time()
        model.train(**cfg)
        menit = (time.time() - t0) / 60
        best = Path(model.trainer.save_dir) / "weights" / "best.pt"
        m = YOLO(str(best)).val(
            data=str(data_yaml.resolve()),
            split="val",
            imgsz=cfg["imgsz"],
            batch=args.batch,
            device=args.device,
            plots=False,
            verbose=False,
        )
        return (
            {
                "eksperimen": nama,
                "perubahan": ", ".join(f"{k}={v}" for k, v in ubah.items()) or "-",
                "pretrained": pretrained,
                "mAP50": round(float(m.box.map50), 4),
                "mAP50-95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4),
                "inferensi_ms": round(float(m.speed["inference"]), 2),
                "waktu_latih_menit": round(menit, 2),
                "imgsz": cfg["imgsz"],
                "bobot": str(best),
            },
            m,
        )

    eksperimen = [
        latih("E1_pretrained", f"{args.model}.pt", True),
        latih("E2_scratch", f"{args.model}.yaml", False),
        latih("E3_tuning", f"{args.model}.pt", True, **{kunci: nilai}),
    ]
    hasil = [r for r, _ in eksperimen]
    metrik_val = {r["eksperimen"]: m for r, m in eksperimen}

    terbaik = max(hasil, key=lambda r: r["mAP50-95"])
    uji = YOLO(terbaik["bobot"]).val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=terbaik["imgsz"],
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(project_dir),
        name="TEST_terbaik",
        exist_ok=True,
        verbose=False,
    )

    garis = "=" * 78
    baris = [
        garis,
        "  PRAKTIK TERPADU MINGGU 4-7 - RET503",
        garis,
        f"  NIM / Nama    : {args.nim} / {args.nama}",
        f"  Waktu         : {datetime.now():%d-%m-%Y %H:%M:%S}",
        f"  Komputer/user : {platform.node()} / {getpass.getuser()}",
        f"  Dataset       : {data_yaml.parent.name}  (sidik jari label: {sidik_jari_dataset(data_yaml.parent)})",
        f"  Pengaturan    : model {args.model}, epochs {args.epochs}, imgsz {args.imgsz}, batch {args.batch}",
        garis,
        f"  {'Eksperimen':15s}{'Perubahan':14s}{'mAP50':>8s}{'mAP50-95':>10s}{'P':>7s}{'R':>7s}{'ms':>7s}{'menit':>8s}",
    ]
    for r in hasil:
        baris.append(
            f"  {r['eksperimen']:15s}{r['perubahan']:14s}{r['mAP50']:8.3f}{r['mAP50-95']:10.3f}"
            f"{r['precision']:7.3f}{r['recall']:7.3f}{r['inferensi_ms']:7.1f}{r['waktu_latih_menit']:8.1f}"
        )
    baris += [
        garis,
        f"  Model terpilih (mAP50-95 val tertinggi): {terbaik['eksperimen']}",
        f"  Hasil di data TEST (sekali saja)       : mAP50 {uji.box.map50:.3f} | mAP50-95 {uji.box.map:.3f} | P {uji.box.mp:.3f} | R {uji.box.mr:.3f}",
        garis,
    ]
    baris += ringkas_per_kelas(metrik_val[terbaik["eksperimen"]], f"Per kelas VAL ({terbaik['eksperimen']})")
    baris.append(garis)
    baris += ringkas_per_kelas(uji, f"Per kelas TEST ({terbaik['eksperimen']})")
    baris.append(garis)

    laporan = "\n".join(baris)
    print("\n" + laporan)

    txt_path = out_dir / f"hasil_praktik_{args.nim}.txt"
    csv_path = out_dir / f"hasil_praktik_{args.nim}.csv"
    txt_path.write_text(laporan + "\n", encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hasil[0].keys()))
        w.writeheader()
        w.writerows(hasil)
    print(f"Tersimpan: {txt_path.name} dan {csv_path.name} | grafik tiap eksperimen di {project_dir}/")


if __name__ == "__main__":
    main()
