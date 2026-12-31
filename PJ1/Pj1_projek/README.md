# PJ1 — Data Projek Security Patrol Robot (`car` & `motorcycle`)

**Natasyahratu Zulharni** | NIM: `4222401005` | RET503 Computer Vision and Deep Learning

Folder ini menyimpan seluruh bukti **Tahap 1–6 PJ1 (CLO-4)** menggunakan dataset projek `car` dan `motorcycle` (berasal dari 800 gambar unik [`../../TransferLearning/dataset/`](../../TransferLearning/dataset)).

---

## 1. Ringkasan Dataset (`dataset_pj1/`)

- **Sumber**: 800 gambar unik (`400 car` + `400 motorcycle`) dari `TransferLearning/dataset/`.
- **Auto-Label Multi-Kelas** ([`dataset_yolo/CATATAN_LABEL.txt`](dataset_yolo/CATATAN_LABEL.txt)):
  - Model pelabel awal: `yolo26n.pt` (COCO, `conf=0.25`), mendeteksi **kedua kelas (`car` dan `motorcycle`) secara bersamaan** di setiap gambar.
  - Gambar berlabel: **568 gambar** (`299 car`, `407 motorcycle` = **706 kotak**); 232 gambar tanpa deteksi dilewati.
- **Pembagian 70/20/10 (`seed=42`)** — sidik jari label: **`B16EDE3E3B12`**:

| Split | Gambar | `car` | `motorcycle` | Total Kotak |
| :--- | :---: | :---: | :---: | :---: |
| **Train (70%)** | 397 | 212 | 277 | **489** |
| **Val (20%)** | 113 | 58 | 84 | **142** |
| **Test (10%)** | 58 | 29 | 46 | **75** |
| **Total** | **568** | **299** | **407** | **706** |

> **Catatan distribusi:** Dari 400 gambar asal per kelas, **349** gambar `motorcycle` dan **219** gambar `car` lolos auto-labeling (`conf=0.25`), dan **80 gambar** memuat lebih dari satu kendaraan (termasuk 18 kotak `car` di latar foto `motorcycle` dan 1 `motorcycle` di foto `car`). Pembagian acak 70/20/10 di level gambar (`seed=42`) menghasilkan proporsi 42,4% `car` vs 57,6% `motorcycle` yang tetap seimbang untuk tugas deteksi objek.

---

## 2. Hasil Eksperimen PJ1 (`YOLO26n`, 30 Epoch, Batch 16, GPU T4)

Log lengkap: [`hasil_praktik_4222401005.txt`](hasil_praktik_4222401005.txt) | [`hasil_praktik_4222401005.csv`](hasil_praktik_4222401005.csv)

| Eksperimen | Perubahan | mAP50 (Val) | mAP50-95 (Val) | Precision | Recall | ms/gambar | Waktu Latih |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1_pretrained`** | `-` (`imgsz=416`) | **`0.943`** | **`0.846`** | `0.932` | **`0.898`** | `4.1` | `2.8 mnt` |
| **`E2_scratch`** | bobot acak (`imgsz=416`) | `0.718` | `0.418` | `0.870` | `0.681` | `2.5` | `2.6 mnt` |
| **`E3_tuning`** | `imgsz=640` | `0.938` | `0.829` | **`0.975`** | `0.833` | `4.4` | `3.5 mnt` |

- **Model terpilih (mAP50-95 val tertinggi)**: **`E1_pretrained`** (`imgsz=416`, puncak validasi pada Epoch 21)
- **Hasil uji data TEST (sekali saja, 58 gambar / 75 kotak)**: **`mAP50 = 0.928` | `mAP50-95 = 0.779` | `Precision = 0.921` | `Recall = 0.836`**

### Hasil Per Kelas (`E1_pretrained`)

| Split | Kelas | Kotak | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Val** | `car` | 58 | `0.928` | `0.879` | `0.948` | `0.856` |
| **Val** | `motorcycle` | 84 | `0.935` | `0.917` | `0.937` | `0.836` |
| **Test** | `car` | 29 | `0.863` | `0.867` | **`0.948`** | **`0.879`** |
| **Test** | `motorcycle` | 46 | **`0.979`** | `0.804` | `0.907` | `0.680` |

---

## 3. Grafik Pelatihan (`results.png`), Confusion Matrix, & Contoh Prediksi

| E1 Pretrained (`imgsz=416` — Terpilih) | E3 Tuning (`imgsz=640`) |
| :---: | :---: |
| ![PJ1 E1 results](hasil_praktik/E1_pretrained/results.png) | ![PJ1 E3 results](hasil_praktik/E3_tuning/results.png) |

| E2 Scratch (Bobot Acak) | Evaluasi Data Test (`confusion_matrix.svg`) |
| :---: | :---: |
| ![PJ1 E2 results](hasil_praktik/E2_scratch/results.png) | ![PJ1 Test Confusion Matrix](hasil_praktik/TEST_terbaik/confusion_matrix.svg) |

### Contoh Deteksi Data Test (`E1_pretrained`)

![Prediksi Test PJ1](hasil_praktik/TEST_terbaik/val_batch0_pred.jpg)

---

## 4. Ringkasan Analisis

- **Transfer learning 2x lebih akurat**: `E1_pretrained` (`mAP50-95 = 0.846`) melampaui `E2_scratch` (`0.418`) dengan margin besar pada jumlah data dan epoch yang sama.
- **`E1_pretrained` (`imgsz=416`) dipilih dibanding `E3_tuning` (`imgsz=640`)**: karena mayoritas kendaraan pada dataset projek berukuran besar di tengah gambar, resolusi `416` memberi Recall lebih tinggi (`0.898` vs `0.833`), `mAP50-95` lebih baik (`0.846` vs `0.829`), serta inferensi lebih cepat (`4.1 ms` vs `4.4 ms`).
- **Siap pakai & terukur pada data test**: skor test **`mAP50 = 0.928`**, **`mAP50-95 = 0.779`**, dan **`Precision = 0.921`** melampaui target desain proyek. Analisis lengkap beserta konsep sistem persepsi ada di [`../README.md`](../README.md).
