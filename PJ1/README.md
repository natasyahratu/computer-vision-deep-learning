# PJ1: Perception System Concept and Design — Detektor YOLO26n

**Natasyahratu Zulharni** | NIM: `4222401005`  
**Mata Kuliah**: RET503 Computer Vision and Deep Learning (Minggu 4–7)  
**Program Studi**: Teknologi Rekayasa Robotika — Politeknik Negeri Batam  
**Proyek**: *Security Patrol Robot* — Deteksi Mobil (`car`) dan Motor (`motorcycle`)

---

## Pemetaan Bukti Asesmen RPS (Tahap 1–6)

| Bagian | Yang Dikumpulkan | Asesmen RPS | Lokasi di Folder `PJ1/` |
| :--- | :--- | :---: | :--- |
| **Tahap 1–2** | Data projek mahasiswa (format YOLO, cek anotasi, konversi YOLO↔COCO, split train/val/test & `data.yaml`) | **P3 (CLO-3)** | [`P3_P4_coco/`](P3_P4_coco) & [`Pj1_projek/`](Pj1_projek) |
| **Tahap 3** | Hasil eksperimen `E1_pretrained` dan `E3_tuning`, serta grafik `results.png` kedua eksperimen | **P4 (CLO-4)** | [`P3_P4_coco/hasil_praktik/`](P3_P4_coco) & [`Pj1_projek/hasil_praktik/`](Pj1_projek) |
| **Tahap 4–6** | `hasil_praktik_4222401005.txt`, `hasil_praktik_4222401005.csv`, analisis, dan hasil evaluasi data test (`README.md`) | **Pj1 (CLO-4)** | [`Pj1_projek/`](Pj1_projek) & [`README.md`](README.md) |

---

## 1. Lingkup Persepsi (Misi Proyek)

*Security Patrol Robot* bertugas berpatroli di area parkir dan lingkungan kampus/perumahan untuk memantau keberadaan kendaraan. Sistem persepsi visual harus mampu mendeteksi dan melokalisasi dua kelas target secara real-time:
- `0: car` (mobil)
- `1: motorcycle` (sepeda motor)

Keluaran sistem persepsi berupa daftar deteksi `(class_id, confidence, bbox [x1, y1, x2, y2])` pada setiap frame kamera untuk diteruskan ke modul navigasi, penghindaran rintangan, dan pencatatan log patroli.

---

## 2. Target Kinerja Sistem Persepsi

> Sesuaikan kolom **Target** dengan angka di dokumen desain kelompok (Minggu 3), lalu isi kolom **Hasil Terukur** setelah notebook Colab selesai dijalankan.

| Metrik Kinerja | Target Proyek | Hasil Terukur (PJ1 Test) | Keterangan |
| :--- | :---: | :---: | :--- |
| **mAP50** (test) | `>= 0.85` | `[ISI dari hasil_praktik_4222401005.txt]` | Akurasi deteksi ambang IoU 0,50 |
| **mAP50-95** (test) | `>= 0.65` | `[ISI dari hasil_praktik_4222401005.txt]` | Ketepatan kotak ketat (standar COCO) |
| **FPS di perangkat robot** | `>= 15 FPS` | `[ISI setelah uji perangkat robot]` | Target pemantauan real-time |
| **Latensi inferensi** | `<= 66 ms/frame` | `[ISI ms/gambar dari log]` | Dicatat di Colab GPU T4 & perlu diukur ulang di edge device |

---

## 3. Rancangan Pipeline Persepsi

- **Kamera**: Kamera RGB (misal USB/CSI camera `1280x720` @ 30 FPS — *sesuaikan spesifikasi kelompok*).
- **Posisi Pemasangan**: Bagian depan chassis robot, menghadap lurus ke depan dengan sudut sedikit menunduk untuk menangkap kendaraan pada jarak 2–15 m.
- **Perangkat Komputasi**: Edge computing board / laptop onboard (misal Jetson / Mini PC — *sesuaikan spesifikasi kelompok*).

```text
Kamera RGB -> Resize & Normalisasi (imgsz 416/640) -> Detektor YOLO26n -> NMS & Confidence Filter -> (Kelas + BBox) -> Modul Navigasi & Log Patroli
```

---

## 4. Dataset (P3 & PJ1)

Eksperimen dibagi menjadi dua dataset agar memenuhi alur praktik terpadu (subset COCO) sekaligus misi proyek kelompok (dataset `car` & `motorcycle`):

### A. Dataset Praktik P3 & P4 (`P3_P4_coco/`)
- **Sumber**: COCO `val2017` melalui [`scripts/00_ambil_subset_coco.py`](scripts/00_ambil_subset_coco.py).
- **Kelas (3 kelas)**: `0: car`, `1: motorcycle`, `2: stop sign` (`stop sign` dipilih sebagai kelas minoritas untuk mengamati dampak ketidakseimbangan kelas).
- **Jumlah**: 200 gambar berobjek + 10% gambar latar (tanpa objek), dibagi `70% train / 20% val / 10% test` (`seed = 42`).

### B. Dataset Projek PJ1 (`Pj1_projek/`)
- **Sumber**: 800 gambar unik (`400 car` + `400 motorcycle`, bebas duplikat MD5) dari [`../TransferLearning/dataset/`](../TransferLearning/dataset) (Kaggle `mohamedmaher5/vehicle-classification`).
- **Peningkatan dibanding referensi sebelumnya** ([`Computer-Vision-and-Deep-learning-PJ1`](https://github.com/natasyahratu/Computer-Vision-and-Deep-learning-PJ1)):
  1. **Skala data ~8x lebih besar** (hingga ~800 gambar dibanding 103 gambar sebelumnya), sehingga ukuran split `val` (~160 gambar) dan `test` (~80 gambar) jauh lebih representatif dan stabil.
  2. **Pelabelan otomatis multi-kelas** lewat [`scripts/04_siapkan_dataset_projek.py`](scripts/04_siapkan_dataset_projek.py): setiap gambar dideteksi untuk **kedua kelas sekaligus** (`car` dan `motorcycle`), sehingga kendaraan lain di latar ikut diberi label dan tidak memicu *false positive* palsu saat evaluasi.
- **Verifikasi & Konversi Dua Arah**:
  - Pemeriksaan anotasi & visualisasi kotak: [`scripts/01_cek_anotasi.py`](scripts/01_cek_anotasi.py)
  - Konversi YOLO → COCO JSON: [`scripts/02_yolo_ke_coco.py`](scripts/02_yolo_ke_coco.py)
  - Konversi balik COCO JSON → YOLO: [`scripts/03_coco_ke_yolo.py`](scripts/03_coco_ke_yolo.py)
  - Pembagian train/val/test (70/20/10) + `data.yaml`: [`scripts/05_split_dataset_yolo.py`](scripts/05_split_dataset_yolo.py)

---

## 5. Rancangan Eksperimen & Template Hasil (P4 & PJ1)

Setiap alur menjalankan **3 eksperimen terkontrol** menggunakan [`scripts/06_latih_bandingkan.py`](scripts/06_latih_bandingkan.py) dengan pengaturan sama (`model=yolo26n`, `epochs=30`, `batch=16`, `seed=0`, `deterministic=True`) — hanya **1 faktor** yang diubah per eksperimen:

| Eksperimen | Bobot Awal | Perubahan | Tujuan |
| :--- | :--- | :--- | :--- |
| **`E1_pretrained`** | `yolo26n.pt` (COCO) | Baseline (`imgsz=416`) | Titik pembanding transfer learning |
| **`E2_scratch`** | `yolo26n.yaml` (acak) | Tanpa pretrained (`imgsz=416`) | Mengukur manfaat transfer learning vs latih dari nol |
| **`E3_tuning`** | `yolo26n.pt` (COCO) | Satu perubahan: `imgsz=640` | Menguji pengaruh resolusi input lebih tinggi |

> **Prinsip evaluasi jujur**: model terbaik dipilih **hanya berdasarkan `mAP50-95` pada data `val`**, kemudian dievaluasi **tepat satu kali** pada data `test`.

### Template Tabel Hasil — PJ1 (`Pj1_projek/hasil_praktik_4222401005.txt`)

> Setelah menjalankan [`PJ1_YOLO26_Colab.ipynb`](PJ1_YOLO26_Colab.ipynb) dan mengekstrak `PJ1_hasil_colab.zip` ke folder `PJ1/`, salin angka dari `Pj1_projek/hasil_praktik_4222401005.txt` ke tabel berikut.

- **Sidik jari label dataset**: `[ISI]`
- **Model terpilih (mAP50-95 val tertinggi)**: `[ISI]`
- **Hasil uji data TEST (sekali saja)**: `mAP50 = [ISI]` | `mAP50-95 = [ISI]` | `Precision = [ISI]` | `Recall = [ISI]`

| Eksperimen | Perubahan | mAP50 (Val) | mAP50-95 (Val) | Precision | Recall | Inferensi (ms) | Waktu Latih (menit) | Kesimpulan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E1_pretrained` | `-` (`imgsz=416`) | `-` | `-` | `-` | `-` | `-` | `-` | Baseline transfer learning |
| `E2_scratch` | bobot acak | `-` | `-` | `-` | `-` | `-` | `-` | Pembanding tanpa pretrained |
| `E3_tuning` | `imgsz=640` | `-` | `-` | `-` | `-` | `-` | `-` | Dipertahankan / dibatalkan |

#### Grafik Pelatihan & Confusion Matrix (Otomatis Tampil di GitHub Setelah Output Colab Diekstrak)

| E1 Pretrained (`results.png`) | E3 Tuning `imgsz=640` (`results.png`) |
| :---: | :---: |
| ![E1 Pretrained Results](Pj1_projek/hasil_praktik/E1_pretrained/results.png) | ![E3 Tuning Results](Pj1_projek/hasil_praktik/E3_tuning/results.png) |

| E1 Confusion Matrix | E3 Confusion Matrix |
| :---: | :---: |
| ![E1 Confusion Matrix](Pj1_projek/hasil_praktik/E1_pretrained/confusion_matrix.png) | ![E3 Confusion Matrix](Pj1_projek/hasil_praktik/E3_tuning/confusion_matrix.png) |

> Ringkasan dan grafik khusus eksperimen subset COCO 3 kelas (P3 & P4) tersedia di [`P3_P4_coco/README.md`](P3_P4_coco/README.md), dan detail khusus PJ1 tersedia di [`Pj1_projek/README.md`](Pj1_projek/README.md).

---

## 6. Panduan Poin Analisis (Isi Setelah Hasil Keluar)

1. **Transfer Learning (`E1_pretrained` vs `E2_scratch`)**: Bandingkan selisih `mAP50-95`, kecepatan konvergensi pada `results.png`, dan kestabilan kurva loss validasi.
2. **Pengaruh Tuning (`E1_pretrained` vs `E3_tuning` `imgsz=640`)**: Bandingkan kenaikan/penurunan `mAP50-95` terhadap kenaikan waktu inferensi (`ms/gambar`) dan waktu latih.
3. **Generalisasi (`Val` vs `Test`)**: Evaluasi apakah selisih `mAP50-95` antara validasi dan test kecil (sehat) atau terjadi penurunan signifikan (indikasi overfitting / label kurang lengkap).
4. **Analisis Per Kelas & Keterbatasan**: Periksa `Precision`/`Recall` masing-masing kelas (`car`, `motorcycle`, dan `stop sign` pada P4), catatan auto-labeling, serta kebutuhan pengukuran FPS langsung di perangkat robot.

---

## 7. Cara Menjalankan di Google Colab (GPU T4)

1. Push folder `PJ1/` ini ke GitHub terlebih dahulu.
2. Buka [`PJ1_YOLO26_Colab.ipynb`](PJ1_YOLO26_Colab.ipynb) di Google Colab, lalu aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
3. Jalankan seluruh cell secara berurutan:
   - **Bagian A** menghasilkan seluruh bukti **P3 & P4** di `P3_P4_coco/`.
   - **Bagian B** menghasilkan seluruh bukti **PJ1** di `Pj1_projek/` (termasuk `hasil_praktik_4222401005.txt`, `.csv`, dan `results.png`).
   - **Bagian C** otomatis mengemas dan mengunduh `PJ1_hasil_colab.zip`.
4. Ekstrak isi `PJ1_hasil_colab.zip` ke dalam folder lokal `PJ1/`, perbarui angka di tabel `README.md`, lalu `git add .`, `git commit`, dan `git push`.

---

## 8. Struktur Folder

```text
PJ1/
├── README.md                          # Dokumentasi utama P3, P4, dan PJ1
├── PJ1_YOLO26_Colab.ipynb             # Notebook end-to-end Google Colab (GPU T4)
├── .gitignore                         # Mengabaikan cache unduhan COCO & file sementara
├── scripts/
│   ├── 00_ambil_subset_coco.py        # Ambil subset COCO val2017 (3 kelas)
│   ├── 01_cek_anotasi.py              # Validasi label YOLO + visualisasi cek_visual/
│   ├── 02_yolo_ke_coco.py             # Konversi YOLO -> COCO JSON
│   ├── 03_coco_ke_yolo.py             # Konversi balik COCO JSON -> YOLO
│   ├── 04_siapkan_dataset_projek.py   # Auto-label multi-kelas 800 gambar TransferLearning
│   ├── 05_split_dataset_yolo.py       # Split train/val/test (70/20/10) + data.yaml
│   └── 06_latih_bandingkan.py         # Latih E1/E2/E3 + pilih terbaik di val + uji 1x di test
├── P3_P4_coco/                        # Bukti P3 & P4 (subset COCO 3 kelas)
│   └── README.md
└── Pj1_projek/                        # Bukti Pj1 (data projek car & motorcycle)
    └── README.md
```

---

## 9. Referensi

- OpenCV Tutorial — *YOLO Object Detection*: https://opencv-tutorial.readthedocs.io/en/latest/yolo/yolo.html
- Ultralytics Academy — *Prepare a Custom Dataset*: https://academy.ultralytics.com/courses/train-your-first-yolo/prepare-a-dataset
- Ultralytics Docs — *COCO Dataset*: https://docs.ultralytics.com/datasets/detect/coco#what-is-the-coco-dataset-and-why-is-it-important-for-computer-vision
- Referensi eksperimen sebelumnya: https://github.com/natasyahratu/Computer-Vision-and-Deep-learning-PJ1
