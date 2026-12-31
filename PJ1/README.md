# PJ1: Perception System Concept and Design — Detektor YOLO26n

**Natasyahratu Zulharni** | NIM: `4222401005`  
**Mata Kuliah**: RET503 Computer Vision and Deep Learning (Minggu 4–7)  
**Program Studi**: Teknologi Rekayasa Robotika — Politeknik Negeri Batam  
**Proyek**: *Security Patrol Robot* — Deteksi Mobil (`car`) dan Motor (`motorcycle`)

---

## Pemetaan Bukti Asesmen RPS (Tahap 1–6)

| Bagian | Yang Dikumpulkan | Asesmen RPS | Lokasi Bukti |
| :--- | :--- | :---: | :--- |
| **Tahap 1–2** | Data projek mahasiswa (format YOLO, cek anotasi, konversi YOLO↔COCO, split train/val/test & `data.yaml`) | **P3 (CLO-3)** | [`P3_P4_coco/dataset_v1/`](P3_P4_coco/dataset_v1) & [`Pj1_projek/dataset_pj1/`](Pj1_projek/dataset_pj1) |
| **Tahap 3** | Hasil eksperimen `E1_pretrained` dan `E3_tuning`, serta grafik `results.png` kedua eksperimen | **P4 (CLO-4)** | [`P3_P4_coco/README.md`](P3_P4_coco/README.md) & [`P3_P4_coco/hasil_praktik/`](P3_P4_coco/hasil_praktik) |
| **Tahap 4–6** | `hasil_praktik_4222401005.txt`, `hasil_praktik_4222401005.csv`, analisis, dan hasil evaluasi data test (`README.md`) | **Pj1 (CLO-4)** | [`Pj1_projek/hasil_praktik_4222401005.txt`](Pj1_projek/hasil_praktik_4222401005.txt), [`.csv`](Pj1_projek/hasil_praktik_4222401005.csv), & [`README.md`](README.md) |
| **Pertemuan 9** | Experiment tracking MLflow (`mlflow.db`, `mlruns/`), benchmark FPS, penentuan champion (`stage=champion`), screenshot Compare & Overview, refleksi | **P5 (CLO-6)** | [`MLOps/README.md`](MLOps/README.md) & [`MLOps/`](MLOps) |

---

## 1. Lingkup Persepsi (Misi Proyek)

*Security Patrol Robot* bertugas berpatroli di area parkir dan lingkungan kampus/perumahan untuk memantau keberadaan kendaraan. Sistem persepsi visual mendeteksi dan melokalisasi dua kelas target secara real-time:
- `0: car` (mobil)
- `1: motorcycle` (sepeda motor)

Keluaran sistem persepsi berupa daftar deteksi `(class_id, confidence, bbox [x1, y1, x2, y2])` pada setiap frame kamera untuk diteruskan ke modul navigasi, penghindaran rintangan, dan pencatatan log patroli.

---

## 2. Target Kinerja Sistem Persepsi

| Metrik Kinerja | Target Proyek | Hasil Terukur (PJ1 Test — `E1_pretrained`) | Status |
| :--- | :---: | :---: | :---: |
| **mAP50** (test) | `>= 0.850` | **`0.928`** | Tercapai |
| **mAP50-95** (test) | `>= 0.650` | **`0.779`** | Tercapai |
| **Precision / Recall** (test) | Seimbang (`>= 0.800`) | **`P = 0.921` / `R = 0.836`** | Tercapai |
| **Latensi inferensi** | `<= 66 ms/frame` (`>= 15 FPS`) | **`4.1 ms/frame`** (GPU Colab T4) | Perlu diukur ulang di perangkat robot |

---

## 3. Rancangan Pipeline Persepsi

- **Kamera**: Kamera RGB depan (resolusi kerja `1280x720` @ 30 FPS).
- **Posisi Pemasangan**: Bagian depan chassis robot menghadap lurus ke depan dengan sudut sedikit menunduk untuk menjangkau kendaraan pada jarak 2–15 m.
- **Perangkat Komputasi**: Edge computing onboard (Mini PC / Jetson) — pelatihan dan pengujian awal pada tahap PJ1 ini dilakukan di **Google Colab GPU Tesla T4**.

```text
Kamera RGB -> Resize & Normalisasi (imgsz=416) -> YOLO26n (E1_pretrained/best.pt) -> NMS & Threshold -> (Kelas + BBox) -> Modul Navigasi & Log Patroli
```

---

## 4. Dataset (P3 & PJ1)

### A. Dataset Projek PJ1 (`Pj1_projek/dataset_pj1/`)
- **Sumber**: 800 gambar unik (`400 car` + `400 motorcycle`, sudah bebas duplikat MD5) dari [`../TransferLearning/dataset/`](../TransferLearning/dataset) (Kaggle `mohamedmaher5/vehicle-classification`).
- **Pelabelan Otomatis Multi-Kelas** ([`scripts/04_siapkan_dataset_projek.py`](scripts/04_siapkan_dataset_projek.py)): menggunakan `yolo26n.pt` (COCO, `conf=0.25`) dengan menyimpan **semua deteksi `car` dan `motorcycle`** pada tiap gambar agar kendaraan di latar tidak tertinggal labelnya (memperbaiki keterbatasan pada eksperimen referensi sebelumnya).
  - Gambar berlabel otomatis: **568 gambar** (`706 kotak`: `car = 299`, `motorcycle = 407`).
  - Gambar tanpa deteksi (dilewati): **232 gambar**.
- **Verifikasi & Konversi Dua Arah**: diperiksa dengan `01_cek_anotasi.py`, diuji konversi YOLO → COCO JSON (`02_yolo_ke_coco.py`) dan kembali COCO JSON → YOLO (`03_coco_ke_yolo.py`).
- **Pembagian Data (`05_split_dataset_yolo.py`, `seed=42`, rasio 70/20/10)** — sidik jari label: **`B16EDE3E3B12`**:

| Split | Jumlah Gambar | Kotak `car` | Kotak `motorcycle` | Total Kotak |
| :--- | :---: | :---: | :---: | :---: |
| **Train (70%)** | 397 | 212 | 277 | **489** |
| **Val (20%)** | 113 | 58 | 84 | **142** |
| **Test (10%)** | 58 | 29 | 46 | **75** |
| **Total** | **568** | **299** | **407** | **706** |

> **Catatan distribusi kelas & kotak:** Meskipun sumber awal berimbang (`400 car` dan `400 motorcycle`), jumlah akhir menjadi `299` kotak `car` (42,4%) dan `407` kotak `motorcycle` (57,6%) karena: (1) saat auto-labeling (`conf=0.25`), **349/400** gambar `motorcycle` lolos sedangkan pada `car` **219/400** lolos (sebagian foto *close-up*/sudut ekstrem atau terdeteksi sebagai kelas COCO lain seperti `truck`/`bus` dilewati); (2) terdapat **80 gambar** dengan lebih dari satu objek (termasuk 18 kotak `car` di latar foto `motorcycle` dan 1 kotak `motorcycle` di foto `car`); serta (3) pembagian 70/20/10 dilakukan acak di level gambar (`seed=42`) sehingga proporsi tiap split mengikuti proporsi total (~40–43% `car` vs ~57–60% `motorcycle`), yang tetap tergolong seimbang untuk deteksi objek.

### B. Dataset Praktik P3 & P4 (`P3_P4_coco/dataset_v1/`)
- **Sumber**: Subset COCO `val2017` (`00_ambil_subset_coco.py`), 3 kelas (`car`, `motorcycle`, `stop sign`), 200 gambar berobjek + 20 gambar latar = **220 gambar**, dibagi 70/20/10 (`train=154`, `val=44`, `test=22`; total 736 kotak; sidik jari label **`89B76F02D647`**). Detail lengkap ada di [`P3_P4_coco/README.md`](P3_P4_coco/README.md).

### Distribusi Kelas & Ukuran Kotak (`labels.jpg`)

| Dataset Projek PJ1 (`car` & `motorcycle`) | Dataset Praktik COCO (`car`, `motorcycle`, `stop sign`) |
| :---: | :---: |
| ![Distribusi Label PJ1](Pj1_projek/hasil_praktik/E1_pretrained/labels.jpg) | ![Distribusi Label COCO](P3_P4_coco/hasil_praktik/E1_pretrained/labels.jpg) |

---

## 5. Hasil Eksperimen & Evaluasi

Seluruh eksperimen dijalankan di Google Colab (GPU T4) memakai [`scripts/06_latih_bandingkan.py`](scripts/06_latih_bandingkan.py) dengan pengaturan sama: **`model=yolo26n`, `epochs=30`, `batch=16`, `seed=0`, `deterministic=True`**.

### A. Hasil Eksperimen Utama — PJ1 (`Pj1_projek/dataset_pj1`)

Sumber log resmi: [`Pj1_projek/hasil_praktik_4222401005.txt`](Pj1_projek/hasil_praktik_4222401005.txt) & [`Pj1_projek/hasil_praktik_4222401005.csv`](Pj1_projek/hasil_praktik_4222401005.csv)  
Sidik jari label: **`B16EDE3E3B12`** | Waktu run: `31-12-2026 04:07:48`

| Eksperimen | Perubahan | mAP50 (Val) | mAP50-95 (Val) | Precision | Recall | Inferensi (ms) | Waktu Latih | Kesimpulan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E1_pretrained`** | `-` (`imgsz=416`) | **`0.943`** | **`0.846`** | `0.932` | **`0.898`** | `4.1 ms` | `2.8 mnt` | **Model terpilih** (mAP50-95 val tertinggi & lebih cepat) |
| **`E2_scratch`** | bobot acak (`imgsz=416`) | `0.718` | `0.418` | `0.870` | `0.681` | `2.5 ms` | `2.6 mnt` | Tertinggal jauh dari pretrained (-0,428 mAP50-95) |
| **`E3_tuning`** | `imgsz=640` | `0.938` | `0.829` | **`0.975`** | `0.833` | `4.4 ms` | `3.5 mnt` | **Dibatalkan** (Recall turun sehingga mAP50-95 turun -0,017) |

- **Model terpilih (berdasarkan `mAP50-95` validasi tertinggi)**: **`E1_pretrained`** (`imgsz=416`, bobot terbaik pada Epoch 21).
- **Hasil evaluasi data TEST (58 gambar, 75 kotak — dipakai sekali saja)**:  
  **`mAP50 = 0.928` | `mAP50-95 = 0.779` | `Precision = 0.921` | `Recall = 0.836`**

#### Rincian Per Kelas Model Terpilih (`E1_pretrained` — PJ1)

| Split | Kelas | Jumlah Kotak | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Val** | `car` | 58 | `0.928` | `0.879` | `0.948` | `0.856` |
| **Val** | `motorcycle` | 84 | `0.935` | `0.917` | `0.937` | `0.836` |
| **Test** | `car` | 29 | `0.863` | `0.867` | **`0.948`** | **`0.879`** |
| **Test** | `motorcycle` | 46 | **`0.979`** | `0.804` | `0.907` | `0.680` |

#### Grafik Pelatihan PJ1 (`results.png`)

| E1 Pretrained (`imgsz=416` — Terpilih) | E3 Tuning (`imgsz=640`) |
| :---: | :---: |
| ![PJ1 E1 results](Pj1_projek/hasil_praktik/E1_pretrained/results.png) | ![PJ1 E3 results](Pj1_projek/hasil_praktik/E3_tuning/results.png) |

| E2 Scratch (Bobot Acak) | Confusion Matrix Data Test (`E1_pretrained`) |
| :---: | :---: |
| ![PJ1 E2 results](Pj1_projek/hasil_praktik/E2_scratch/results.png) | ![PJ1 Test Confusion Matrix](Pj1_projek/hasil_praktik/TEST_terbaik/confusion_matrix.svg) |

#### Contoh Hasil Deteksi pada Data Test PJ1 (`E1_pretrained`)

![Prediksi Data Test PJ1](Pj1_projek/hasil_praktik/TEST_terbaik/val_batch0_pred.jpg)

---

### B. Ringkasan Pembanding — P4 Subset COCO 3 Kelas (`P3_P4_coco/dataset_v1`)

Sumber log resmi: [`P3_P4_coco/hasil_praktik_4222401005.txt`](P3_P4_coco/hasil_praktik_4222401005.txt) | Sidik jari label: **`89B76F02D647`**

| Eksperimen | Perubahan | mAP50 (Val) | mAP50-95 (Val) | Precision | Recall | Inferensi (ms) | Waktu Latih | Kesimpulan |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E1_pretrained`** | `-` (`imgsz=416`) | `0.580` | `0.439` | `0.725` | `0.541` | `4.4 ms` | `1.7 mnt` | Baseline transfer learning |
| **`E2_scratch`** | bobot acak (`imgsz=416`) | `0.011` | `0.004` | `0.003` | `0.347` | `3.2 ms` | `1.3 mnt` | Gagal konvergen pada 154 gambar |
| **`E3_tuning`** | `imgsz=640` | **`0.690`** | **`0.509`** | **`0.835`** | **`0.611`** | `5.4 ms` | `1.6 mnt` | **Model terpilih** (+0,070 mAP50-95) |

- **Hasil uji data TEST P4 (`E3_tuning`, 22 gambar, 89 kotak)**: **`mAP50 = 0.759` | `mAP50-95 = 0.596` | `Precision = 0.739` | `Recall = 0.700`**.
- Grafik `results.png` E1 & E3 serta rincian per kelas untuk P4 tersedia lengkap di [`P3_P4_coco/README.md`](P3_P4_coco/README.md).

---

## 6. Analisis Mendalam: Kenapa Hasilnya Seperti Ini?

### 1. Transfer Learning Mengungguli Latih dari Nol di Kedua Dataset (`E1` vs `E2`)
- Pada **PJ1 (`dataset_pj1`)**, dengan data dan epoch yang identik (397 gambar latih, 30 epoch), `E1_pretrained` mencapai `mAP50-95 = 0.846`, lebih dari **2x lebih tinggi** dibanding `E2_scratch` (`0.418`). Kurva `E1_pretrained` sudah dimulai di `mAP50-95 = 0.7615` pada Epoch 1 lalu terus membaik hingga puncak `0.8473` di Epoch 21, sedangkan `E2_scratch` mulai dari `0.0000` dan baru mencapai `0.4202` di Epoch 30.
- Pada **P4 (`dataset_v1` COCO)**, kesenjangannya jauh lebih ekstrem (`0.439` vs `0.004`) karena jumlah data latih lebih sedikit (154 gambar), jumlah kelas lebih banyak (3 kelas), sangat tidak seimbang (`418 car`, `73 motorcycle`, `18 stop sign`), dan penuh objek kecil di latar belakang.

### 2. Mengapa `imgsz=640` (`E3`) Menang di COCO tetapi Kalah Tipis di PJ1?
Perbandingan dua eksperimen ini menunjukkan prinsip penting dalam *hyperparameter tuning*: **tidak ada satu setelan yang selalu menang di semua dataset**, karena karakteristik ukuran objek sangat menentukan:
- **Pada P4 (COCO)**, grafik `labels.jpg` memperlihatkan konsentrasi kotak sangat kuat pada ukuran kecil (`< 15%` ukuran gambar — mobil dan rambu di kejauhan). Menaikkan resolusi dari `416` ke `640` menyelamatkan detail piksel objek kecil sehingga `mAP50-95` melonjak dari `0.439` menjadi **`0.509`** (+16% relatif) dengan tambahan latensi hanya `1,0 ms`.
- **Pada PJ1 (`dataset_pj1`)**, grafik `labels.jpg` memperlihatkan mayoritas objek `car` dan `motorcycle` berukuran **besar (50%–100% frame)** dan terpusat di tengah. Pada objek besar, resolusi `416` sudah cukup menangkap struktur utuh kendaraan dengan Recall lebih tinggi (`0.898` vs `0.833`). Menaikkan ke `640` memang membuat Precision lebih ketat (`0.975`), tetapi menurunkan Recall (`0.833`) sehingga `mAP50-95` turun dari `0.846` ke `0.829` sekaligus memperlambat inferensi (`4.1 -> 4.4 ms`) dan pelatihan (`2.8 -> 3.5 mnt`). Sesuai kaidah tuning ilmiah, perubahan `imgsz=640` **dibatalkan** untuk PJ1 dan **`E1_pretrained` (`imgsz=416`) dipilih sebagai model final**.

### 3. Generalisasi Validasi vs Test & Perbandingan Per Kelas (PJ1)
- Pada data **TEST PJ1** (58 gambar, 75 kotak), `E1_pretrained` mencapai **`mAP50 = 0.928`** (hanya turun `0.015` dari validasi `0.943`) dan **`mAP50-95 = 0.779`** (turun `0.067` dari validasi `0.846`). Selisih yang wajar ini menunjukkan model tergeneralisasi dengan baik tanpa *overfitting* parah.
- **Perbandingan kelas di Test**:
  - `car`: `mAP50 = 0.948`, `mAP50-95 = 0.879` (`P = 0.863`, `R = 0.867`) — bahkan lebih tinggi dibanding validasi (`0.856`), menunjukkan bentuk kotak bodi mobil sangat konsisten.
  - `motorcycle`: `Precision` sangat tinggi (**`0.979`**, hampir tidak ada salah deteksi), namun `Recall = 0.804` dan `mAP50-95 = 0.680` lebih rendah dibanding validasi (`0.836`). Ini wajar karena bentuk sepeda motor memiliki siluet yang lebih beragam dan ramping (sudut depan/belakang, motor terparkir berdempetan, atau sebagian tertutup), sehingga lebih sensitif pada IoU ketat (`0.75–0.95`).
- **Peningkatan dibanding referensi sebelumnya**: dibandingkan dataset PJ1 referensi (103 gambar; val 20 gambar, test 11 gambar; Precision test sempat jatuh ke `0.822` akibat label satu kelas), dataset baru ini **5,5x lebih besar** (568 gambar berlabel; val 113 gambar, test 58 gambar) dan menerapkan auto-label multi-kelas, sehingga **Precision test melonjak ke `0.921`** dengan evaluasi yang jauh lebih stabil.

---

## 7. Keterbatasan & Langkah Lanjutan

### Keterbatasan
1. **Anotasi otomatis**: label awal dibuat menggunakan `yolo26n.pt` (COCO) sehingga belum seluruhnya diverifikasi manual; 232 gambar dari 800 gambar asal terlewati karena tidak terdeteksi di atas `conf=0.25`.
2. **Domain gambar internet**: gambar berasal dari dataset publik Kaggle (*vehicle-classification*), belum langsung direkam dari kamera *Security Patrol Robot* (sudut rendah, *motion blur*, pencahayaan malam/hujan).
3. **Pengukuran latensi**: `4.1 ms/gambar` diukur di GPU Tesla T4 Google Colab, belum diukur langsung di perangkat onboard robot.

### Langkah Lanjutan
1. Verifikasi manual label pada data test dan tinjau sebagian dari 232 gambar yang dilewati untuk menambah contoh sulit (*hard examples*), khususnya kelas `motorcycle`.
2. Tambahkan foto lapangan dari kamera robot pada berbagai kondisi cahaya dan jarak, lalu bangun `dataset_pj2` (*data-centric iteration*).
3. Ekspor `E1_pretrained/weights/best.pt` ke ONNX/TensorRT dan ukur FPS serta latensi aktual pada komputer onboard robot.

---

## 8. Struktur Folder & Reproduksibilitas

```text
PJ1/
├── README.md                              # Dokumentasi utama P3, P4, dan PJ1 (file ini)
├── PJ1_YOLO26_Colab.ipynb                 # Notebook Google Colab (GPU T4) end-to-end
├── scripts/
│   ├── 00_ambil_subset_coco.py            # Ambil subset COCO val2017 (3 kelas)
│   ├── 01_cek_anotasi.py                  # Cek format YOLO + visualisasi cek_visual/
│   ├── 02_yolo_ke_coco.py                 # Konversi YOLO -> COCO JSON
│   ├── 03_coco_ke_yolo.py                 # Konversi balik COCO JSON -> YOLO
│   ├── 04_siapkan_dataset_projek.py       # Auto-label multi-kelas 800 gambar TransferLearning
│   ├── 05_split_dataset_yolo.py           # Split 70/20/10 (train/val/test) + data.yaml
│   └── 06_latih_bandingkan.py             # Latih E1/E2/E3 + pilih terbaik di val + uji 1x di test
├── P3_P4_coco/                            # Bukti P3 & P4 (subset COCO 3 kelas)
│   ├── README.md
│   ├── dataset_v1/
│   ├── hasil_praktik/
│   ├── hasil_praktik_4222401005.txt
│   └── hasil_praktik_4222401005.csv
└── Pj1_projek/                            # Bukti PJ1 (data projek car & motorcycle)
    ├── README.md
    ├── dataset_pj1/
    ├── hasil_praktik/
    ├── hasil_praktik_4222401005.txt
    └── hasil_praktik_4222401005.csv
```

---

## 9. Referensi

- OpenCV Tutorial — *YOLO Object Detection*: https://opencv-tutorial.readthedocs.io/en/latest/yolo/yolo.html
- Ultralytics Academy — *Prepare a Custom Dataset*: https://academy.ultralytics.com/courses/train-your-first-yolo/prepare-a-dataset
- Ultralytics Docs — *COCO Dataset*: https://docs.ultralytics.com/datasets/detect/coco#what-is-the-coco-dataset-and-why-is-it-important-for-computer-vision
- Repositori referensi sebelumnya: https://github.com/natasyahratu/Computer-Vision-and-Deep-learning-PJ1
