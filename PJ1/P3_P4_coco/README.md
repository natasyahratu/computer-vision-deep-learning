# P3 & P4 — Subset COCO 3 Kelas (`car`, `motorcycle`, `stop sign`)

**Natasyahratu Zulharni** | NIM: `4222401005` | RET503 Computer Vision and Deep Learning

Folder ini menyimpan bukti **Tahap 1–2 (P3)** dan **Tahap 3 (P4)** menggunakan subset COCO `val2017` dengan 3 kelas (`car`, `motorcycle`, `stop sign`).

## Checklist Keluaran (Diisi Otomatis oleh `PJ1_YOLO26_Colab.ipynb`)

- [ ] `dataset_yolo/` (gambar, label YOLO, `annotations_coco.json`, `cek_visual/`)
- [ ] `dataset_v1/` (`train/val/test` 70/20/10 + `data.yaml`)
- [ ] `hasil_praktik/E1_pretrained/results.png` & `confusion_matrix.png`
- [ ] `hasil_praktik/E2_scratch/results.png`
- [ ] `hasil_praktik/E3_tuning/results.png` & `confusion_matrix.png`
- [ ] `hasil_praktik_4222401005.txt` dan `hasil_praktik_4222401005.csv`

## Hasil Eksperimen Validasi & Test

| Eksperimen | Perubahan | mAP50 | mAP50-95 | Precision | Recall | ms/gambar | Waktu Latih |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1_pretrained` | `-` (`imgsz=416`) | `-` | `-` | `-` | `-` | `-` | `-` |
| `E2_scratch` | bobot acak | `-` | `-` | `-` | `-` | `-` | `-` |
| `E3_tuning` | `imgsz=640` | `-` | `-` | `-` | `-` | `-` | `-` |

- **Model terpilih (mAP50-95 val tertinggi)**: `[ISI]`
- **Hasil data TEST (sekali saja)**: `mAP50 = [ISI]` | `mAP50-95 = [ISI]`

### Grafik Pelatihan (`results.png`)

| E1 Pretrained | E3 Tuning (`imgsz=640`) |
| :---: | :---: |
| ![P4 E1 results](hasil_praktik/E1_pretrained/results.png) | ![P4 E3 results](hasil_praktik/E3_tuning/results.png) |

## Cara Menjalankan Ulang

```bash
cd PJ1
python scripts/00_ambil_subset_coco.py --kelas car motorcycle "stop sign" --jumlah 200 --out P3_P4_coco/dataset_yolo
python scripts/01_cek_anotasi.py P3_P4_coco/dataset_yolo
python scripts/02_yolo_ke_coco.py P3_P4_coco/dataset_yolo P3_P4_coco/dataset_yolo/annotations_coco.json
python scripts/03_coco_ke_yolo.py P3_P4_coco/dataset_yolo/annotations_coco.json hasil_balik/coco
python scripts/05_split_dataset_yolo.py P3_P4_coco/dataset_yolo P3_P4_coco/dataset_v1
python scripts/06_latih_bandingkan.py --nim 4222401005 --nama "Natasyahratu Zulharni" --data P3_P4_coco/dataset_v1/data.yaml --out-dir P3_P4_coco --device 0
```
