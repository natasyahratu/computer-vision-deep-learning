# P3 & P4 — Subset COCO 3 Kelas (`car`, `motorcycle`, `stop sign`)

**Natasyahratu Zulharni** | NIM: `4222401005` | RET503 Computer Vision and Deep Learning

Folder ini menyimpan bukti **Tahap 1–2 (P3 / CLO-3)** dan **Tahap 3 (P4 / CLO-4)** menggunakan subset COCO `val2017` dengan 3 kelas: `car`, `motorcycle`, dan `stop sign`.

---

## 1. Ringkasan Dataset (`dataset_v1/`)

- **Sumber**: COCO `val2017` via [`../scripts/00_ambil_subset_coco.py`](../scripts/00_ambil_subset_coco.py) (200 gambar berobjek + 20 gambar latar tanpa objek = **220 gambar**).
- **Validasi & Konversi**: sudah lolos pemeriksaan `01_cek_anotasi.py`, konversi YOLO → COCO JSON (`02_yolo_ke_coco.py`), dan konversi balik COCO → YOLO (`03_coco_ke_yolo.py`).
- **Pembagian 70/20/10 (`seed=42`)** — sidik jari label: **`89B76F02D647`**:

| Split | Gambar (Latar Kosong) | `car` | `motorcycle` | `stop sign` | Total Kotak |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | 154 (16) | 418 | 73 | 18 | **509** |
| **Val (20%)** | 44 (3) | 120 | 15 | 3 | **138** |
| **Test (10%)** | 22 (1) | 68 | 20 | 1 | **89** |
| **Total** | **220 (20)** | **606** | **108** | **22** | **736** |

---

## 2. Hasil Eksperimen P4 (`YOLO26n`, 30 Epoch, Batch 16, GPU T4)

Log lengkap: [`hasil_praktik_4222401005.txt`](hasil_praktik_4222401005.txt) | [`hasil_praktik_4222401005.csv`](hasil_praktik_4222401005.csv)

| Eksperimen | Perubahan | mAP50 (Val) | mAP50-95 (Val) | Precision | Recall | ms/gambar | Waktu Latih |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1_pretrained`** | `-` (`imgsz=416`) | `0.580` | `0.439` | `0.725` | `0.541` | `4.4` | `1.7 mnt` |
| **`E2_scratch`** | bobot acak (`imgsz=416`) | `0.011` | `0.004` | `0.003` | `0.347` | `3.2` | `1.3 mnt` |
| **`E3_tuning`** | `imgsz=640` | **`0.690`** | **`0.509`** | **`0.835`** | **`0.611`** | `5.4` | `1.6 mnt` |

- **Model terpilih (mAP50-95 val tertinggi)**: **`E3_tuning` (`imgsz=640`)**
- **Hasil uji data TEST (sekali saja, 22 gambar / 89 kotak)**: **`mAP50 = 0.759` | `mAP50-95 = 0.596` | `Precision = 0.739` | `Recall = 0.700`**

### Rincian Per Kelas (`E3_tuning`)

| Split | Kelas | Kotak | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Val** | `car` | 120 | `0.826` | `0.434` | `0.602` | `0.345` |
| **Val** | `motorcycle` | 15 | `0.730` | `0.733` | `0.805` | `0.618` |
| **Val** | `stop sign` | 3 | `0.948` | `0.667` | `0.663` | `0.564` |
| **Test** | `car` | 68 | `0.661` | `0.500` | `0.537` | `0.378` |
| **Test** | `motorcycle` | 20 | `0.846` | `0.600` | `0.739` | `0.410` |
| **Test** | `stop sign` | 1 | `0.711` | `1.000` | `1.000` | `1.000` |

---

## 3. Grafik Pelatihan (`results.png`) & Confusion Matrix

| E1 Pretrained (`imgsz=416`) | E3 Tuning (`imgsz=640` — Terpilih) |
| :---: | :---: |
| ![P4 E1 results](hasil_praktik/E1_pretrained/results.png) | ![P4 E3 results](hasil_praktik/E3_tuning/results.png) |

| E2 Scratch (Bobot Acak) | Confusion Matrix Data Test (`E3_tuning`) |
| :---: | :---: |
| ![P4 E2 results](hasil_praktik/E2_scratch/results.png) | ![P4 Test Confusion Matrix](hasil_praktik/TEST_terbaik/confusion_matrix.svg) |

### Contoh Deteksi Data Test (`E3_tuning`)

![Prediksi Test P4](hasil_praktik/TEST_terbaik/val_batch0_pred.jpg)

---

## 4. Ringkasan Analisis P4

- **Transfer learning krusial**: pada 154 gambar latih COCO yang kompleks, `E2_scratch` praktis gagal belajar (`mAP50-95 = 0.004`), sedangkan `E1_pretrained` langsung mencapai `0.439`.
- **Resolusi `imgsz=640` (`E3`) efektif untuk objek kecil**: foto COCO mengandung banyak mobil kecil di kejauhan (Recall `car` di `E3` pun masih `0.434` di val / `0.500` di test). Menaikkan input dari `416` ke `640` mengangkat `mAP50-95` dari `0.439` ke `0.509` (+0,070) hanya dengan tambahan `1,0 ms/gambar`.
- **Ketidakseimbangan kelas**: `stop sign` hanya memiliki 18 kotak di train, 3 di val, dan 1 di test, sehingga skor `1.000` di test berasal dari 1 objek saja dan tidak dapat digeneralisasi tanpa penambahan data kelas minoritas.
- **Overfitting cepat pada subset COCO kecil**: baik `E1` maupun `E3` mencapai puncak validasi pada Epoch 1 lalu menurun di epoch akhir, namun penyimpanan otomatis `best.pt` memastikan bobot terbaik yang dievaluasi.
