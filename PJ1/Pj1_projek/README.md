# PJ1 — Data Projek Security Patrol Robot (`car` & `motorcycle`)

**Natasyahratu Zulharni** | NIM: `4222401005` | RET503 Computer Vision and Deep Learning

Folder ini menyimpan seluruh bukti **Tahap 1–6 untuk PJ1 (CLO-4)** menggunakan 800 gambar `car` dan `motorcycle` dari [`../TransferLearning/dataset/`](../../TransferLearning/dataset).

## Checklist Keluaran (Diisi Otomatis oleh `PJ1_YOLO26_Colab.ipynb`)

- [ ] `dataset_yolo/` (gambar, label YOLO multi-kelas, `CATATAN_LABEL.txt`, `annotations_coco.json`, `cek_visual/`)
- [ ] `dataset_pj1/` (`train/val/test` 70/20/10 + `data.yaml`)
- [ ] `hasil_praktik/E1_pretrained/results.png` & `confusion_matrix.png`
- [ ] `hasil_praktik/E2_scratch/results.png`
- [ ] `hasil_praktik/E3_tuning/results.png` & `confusion_matrix.png`
- [ ] `hasil_praktik/TEST_terbaik/confusion_matrix.png`
- [ ] `hasil_praktik_4222401005.txt` dan `hasil_praktik_4222401005.csv`

## Hasil Eksperimen Validasi & Test

| Eksperimen | Perubahan | mAP50 | mAP50-95 | Precision | Recall | ms/gambar | Waktu Latih |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1_pretrained` | `-` (`imgsz=416`) | `-` | `-` | `-` | `-` | `-` | `-` |
| `E2_scratch` | bobot acak | `-` | `-` | `-` | `-` | `-` | `-` |
| `E3_tuning` | `imgsz=640` | `-` | `-` | `-` | `-` | `-` | `-` |

- **Sidik jari label dataset**: `[ISI]`
- **Model terpilih (mAP50-95 val tertinggi)**: `[ISI]`
- **Hasil data TEST (sekali saja)**: `mAP50 = [ISI]` | `mAP50-95 = [ISI]` | `Precision = [ISI]` | `Recall = [ISI]`

### Hasil Per Kelas (Model Terpilih)

| Split | Kelas | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Val | `car` | `-` | `-` | `-` | `-` |
| Val | `motorcycle` | `-` | `-` | `-` | `-` |
| Test | `car` | `-` | `-` | `-` | `-` |
| Test | `motorcycle` | `-` | `-` | `-` | `-` |

### Grafik Pelatihan (`results.png`) & Confusion Matrix

| E1 Pretrained (`results.png`) | E3 Tuning `imgsz=640` (`results.png`) |
| :---: | :---: |
| ![PJ1 E1 results](hasil_praktik/E1_pretrained/results.png) | ![PJ1 E3 results](hasil_praktik/E3_tuning/results.png) |

| E2 Scratch (`results.png`) | Evaluasi Data Test (`confusion_matrix.png`) |
| :---: | :---: |
| ![PJ1 E2 results](hasil_praktik/E2_scratch/results.png) | ![PJ1 Test Confusion Matrix](hasil_praktik/TEST_terbaik/confusion_matrix.png) |

## Cara Menjalankan Ulang

```bash
cd PJ1
python scripts/04_siapkan_dataset_projek.py --sumber ../TransferLearning/dataset --out Pj1_projek/dataset_yolo --device 0
python scripts/01_cek_anotasi.py Pj1_projek/dataset_yolo
python scripts/02_yolo_ke_coco.py Pj1_projek/dataset_yolo Pj1_projek/dataset_yolo/annotations_coco.json
python scripts/03_coco_ke_yolo.py Pj1_projek/dataset_yolo/annotations_coco.json hasil_balik/projek
python scripts/05_split_dataset_yolo.py Pj1_projek/dataset_yolo Pj1_projek/dataset_pj1
python scripts/06_latih_bandingkan.py --nim 4222401005 --nama "Natasyahratu Zulharni" --data Pj1_projek/dataset_pj1/data.yaml --out-dir Pj1_projek --device 0
```
