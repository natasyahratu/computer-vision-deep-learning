"""Mengubah dataset format YOLO menjadi satu file COCO JSON.

YOLO : class_id cx cy w h  (dinormalisasi 0-1, titik tengah)
COCO : bbox = [x_kiri, y_atas, lebar, tinggi]  (piksel, pojok kiri atas)

Pemakaian : python scripts/02_yolo_ke_coco.py [folder_dataset] [file_keluaran]
"""
import json
import sys
from pathlib import Path

import cv2


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset_yolo")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else root / "annotations_coco.json")
    kelas = [k.strip() for k in (root / "classes.txt").read_text(encoding="utf-8").splitlines() if k.strip()]

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(kelas)],
    }
    ann_id = 1
    gambar = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    for img_id, img_path in enumerate(gambar, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        lbl = root / "labels" / f"{img_path.stem}.txt"
        if not lbl.exists():
            continue
        for b in lbl.read_text(encoding="utf-8").splitlines():
            if not b.strip():
                continue
            bagian = b.split()
            cid, cx, cy, bw, bh = int(bagian[0]), *map(float, bagian[1:])
            lebar, tinggi = bw * w, bh * h
            x_kiri, y_atas = cx * w - lebar / 2, cy * h - tinggi / 2
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cid + 1,
                "bbox": [round(x_kiri, 2), round(y_atas, 2), round(lebar, 2), round(tinggi, 2)],
                "area": round(lebar * tinggi, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"{len(coco['images'])} gambar, {len(coco['annotations'])} kotak, {len(kelas)} kategori -> {out}")


if __name__ == "__main__":
    main()
