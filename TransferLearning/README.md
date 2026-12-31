# Transfer Learning Klasifikasi Mobil vs Motor dengan ResNet-50

Eksperimen ini membandingkan **4 strategi pelatihan ResNet-50** untuk klasifikasi citra biner (`car` vs `motorcycle`) pada dataset berukuran kecil (800 gambar):

1. **Feature Extraction** (pretrained, melatih layer `fc` saja)
2. **Partial Fine-Tuning** (pretrained, melatih `layer4` + `fc`)
3. **Full Fine-Tuning** (pretrained, melatih seluruh layer)
4. **From Scratch** (tanpa pretrained, melatih seluruh layer dari bobot acak)

---

## 1. Dataset

Dataset dibuat secara otomatis oleh [`dataset.py`](dataset.py) dari dataset Kaggle [`mohamedmaher5/vehicle-classification`](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification) dengan mengambil dua kelas: **Cars** (`car`) dan **Motorcycles** (`motorcycle`).

### Proses Kurasi Data
- **Filter format**: hanya gambar `.jpg`, `.jpeg`, dan `.png` (hasil akhir: 798 `.jpg` dan 2 `.png`).
- **Deduplikasi MD5**: setiap file di-hash dengan MD5 agar tidak ada gambar identik yang bocor antar split `train`, `val`, dan `test`.
- **Validasi integritas**: setiap gambar dibuka dan dikonversi ke RGB untuk menyaring file korup.
- **Sampling seimbang**: diambil tepat **400 gambar per kelas** secara acak terkontrol (`seed = 42`) sehingga total berjumlah **800 gambar** (50% `car`, 50% `motorcycle`).

### Pembagian Dataset (70% / 15% / 15%)

| Split | `car` | `motorcycle` | Total | Persentase |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 280 | 280 | **560** | 70% |
| **Validation** | 60 | 60 | **120** | 15% |
| **Test** | 60 | 60 | **120** | 15% |
| **Total** | **400** | **400** | **800** | **100%** |

### Preprocessing & Augmentasi
Semua gambar dinormalisasi menggunakan rata-rata dan standar deviasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`):
- **Train**: `RandomResizedCrop(224, scale=(0.7, 1.0))` + `RandomHorizontalFlip()` + `ToTensor()` + `Normalize`
- **Val & Test**: `Resize(256)` + `CenterCrop(224)` + `ToTensor()` + `Normalize`

---

## 2. Konfigurasi Eksperimen (ResNet-50)

Seluruh pelatihan dijalankan di [`CarMotorcycleResNet50.ipynb`](CarMotorcycleResNet50.ipynb) dengan konfigurasi yang konsisten untuk semua metode:

- **Arsitektur**: `ResNet-50` (`torchvision.models.resnet50`), layer akhir `fc` diganti menjadi `nn.Linear(2048, 2)` (total **23.512.130 parameter**).
- **Bobot Pretrained**: `ResNet50_Weights.IMAGENET1K_V2` (untuk 3 metode transfer learning) dan `None` (untuk `from_scratch`).
- **BatchNorm pada layer beku**: modul yang tidak dilatih tetap dipertahankan pada mode `.eval()` agar statistik *running mean/variance* pretrained tidak rusak saat training.
- **Hyperparameter**: `EPOCHS = 5`, `BATCH = 16`, `SEED = 42`, Loss = `CrossEntropyLoss`, Optimizer = `Adam`, Perangkat = `CPU`.
- **Seleksi Model Terbaik**: bobot terbaik dipilih berdasarkan akurasi validasi tertinggi (dengan validation loss terkecil sebagai pemecah seri), lalu dievaluasi pada data `test`.

| Metode | Bobot Pretrained | Bagian Dilatih | Jumlah Parameter Dilatih | Learning Rate |
| :--- | :---: | :--- | :---: | :---: |
| `feature_extraction` | `IMAGENET1K_V2` | `fc` | 4.098 (0,02%) | `1e-3` |
| `partial_finetuning` | `IMAGENET1K_V2` | `layer4`, `fc` | 14.968.834 (63,66%) | `1e-4` |
| `full_finetuning` | `IMAGENET1K_V2` | Seluruh layer | 23.512.130 (100%) | `1e-4` |
| `from_scratch` | Tidak ada (acak) | Seluruh layer | 23.512.130 (100%) | `1e-3` |

---

## 3. Hasil Eksperimen

### Ringkasan Performa

Data lengkap juga tersimpan di [`hasil/ringkasan.csv`](hasil/ringkasan.csv).

| Metode | Acc Train (Best Val) | Acc Val (Best) | Acc Test | Kesalahan Test (dari 120) | Waktu Training (CPU) | Epoch Capai Val >= 90% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`feature_extraction`** | 96,96% (`0.9696`) | **100,00%** (`1.0000`) | 99,17% (`0.9917`) | 1 (1 motor -> mobil) | **473,0 dtk** (~7,9 mnt) | **Epoch 1** |
| **`partial_finetuning`** | 99,82% (`0.9982`) | **100,00%** (`1.0000`) | 99,17% (`0.9917`) | 1 (1 mobil -> motor) | 776,7 dtk (~12,9 mnt) | **Epoch 1** |
| **`full_finetuning`** | 99,82% (`0.9982`) | 98,33% (`0.9833`) | **100,00%** (`1.0000`) | **0** | 1441,4 dtk (~24,0 mnt) | **Epoch 1** |
| **`from_scratch`** | 81,79% (`0.8179`) | 84,17% (`0.8417`) | 79,17% (`0.7917`) | 25 (19 mobil -> motor, 6 motor -> mobil) | 1408,5 dtk (~23,5 mnt) | Tidak tercapai (`-`) |

### Perkembangan Akurasi Validation per Epoch

| Metode | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `feature_extraction` | **1.0000** | 0.9917 | 0.9917 | 0.9917 | 0.9917 |
| `partial_finetuning` | 0.9917 | 0.9917 | 0.9917 | 0.9917 | **1.0000** |
| `full_finetuning` | 0.9583 | 0.9833 | 0.9833 | **0.9833**\* | 0.9833 |
| `from_scratch` | 0.6500 | 0.5583 | 0.8250 | **0.8417** | 0.7667 |

<sub>\*Pada `full_finetuning`, bobot terbaik diambil dari Epoch 4 karena memiliki validation loss terendah di antara epoch dengan akurasi validasi `0.9833` (acc train `0.9982`).</sub>

### Grafik Perbandingan Akurasi Validation

![Perbandingan Akurasi Validation](hasil/perbandingan_val.png)

### Confusion Matrix pada Data Test (120 Gambar)

| Feature Extraction (99,17%) | Partial Fine-Tuning (99,17%) |
| :---: | :---: |
| <img src="hasil/confusion_feature_extraction.png" alt="Confusion Matrix Feature Extraction" width="300"> | <img src="hasil/confusion_partial_finetuning.png" alt="Confusion Matrix Partial Fine-Tuning" width="300"> |
| **Full Fine-Tuning (100,00%)** | **From Scratch (79,17%)** |
| <img src="hasil/confusion_full_finetuning.png" alt="Confusion Matrix Full Fine-Tuning" width="300"> | <img src="hasil/confusion_from_scratch.png" alt="Confusion Matrix From Scratch" width="300"> |

---

## 4. Analisis: Kenapa Hasilnya Seperti Ini?

### 1. Mengapa Transfer Learning Langsung Sangat Tinggi Sejak Epoch 1?
Ketiga metode pretrained (`feature_extraction`, `partial_finetuning`, dan `full_finetuning`) langsung menembus akurasi validasi **> 95% pada Epoch 1** dan menghasilkan akurasi test **99,17% – 100%**. Penyebab utamanya:
- **Kecocokan domain dengan ImageNet**: bobot `IMAGENET1K_V2` telah dilatih pada jutaan citra dari 1.000 kelas yang **sudah mencakup berbagai jenis mobil dan sepeda motor** (seperti *sports car*, *convertible*, *minivan*, *moped*, *motor scooter*). Artinya, filter visual ResNet-50 sudah sangat matang dalam mengenali roda, rangka, kaca depan, stang, hingga siluet kendaraan.
- **Efektif pada dataset kecil**: dengan hanya **560 gambar latih**, model tidak perlu mempelajari fitur visual dari nol—cukup memanfaatkan representasi fitur yang sudah ada untuk memisahkan 2 kelas target.

### 2. Mengapa `feature_extraction` Sudah Hampir Sempurna dan Paling Cepat?
- `feature_extraction` hanya melatih **4.098 parameter (`0,02%`)** pada layer `fc`. Karena backbone dibekukan, tidak ada pembaruan gradien pada 49 layer konvolusi sebelumnya sehingga waktu training hanya **473,0 detik (~7,9 menit)**—sekitar **3x lebih cepat** dibanding `full_finetuning` (1441,4 detik).
- Akurasi test-nya sudah mencapai **99,17%** (hanya salah 1 gambar motor dari 120 gambar). Ini menunjukkan bahwa fitur bawaan ResNet-50 ImageNet sudah terpisah secara linear dengan sangat baik untuk membedakan mobil dan motor.

### 3. Mengapa `full_finetuning` Mencapai 100% dan Bagaimana Perbandingannya dengan `partial_finetuning`?
- `partial_finetuning` membuka blok semantik terakhir (`layer4` + `fc`, ~14,97 juta parameter / 63,66%) sehingga waktu naik menjadi **776,7 detik**, dengan hasil test **99,17%** (salah 1 gambar mobil).
- `full_finetuning` memperbarui seluruh **23,51 juta parameter** dengan learning rate kecil (`1e-4`) agar pengetahuan awal tidak rusak, sehingga mampu menyesuaikan fitur menyeluruh ke dataset ini dan mencapai **100% (120/120 benar)** pada test set, namun dengan biaya waktu terbesar (**1441,4 detik / ~24 menit**).
- **Catatan statistik**: karena test set berjumlah 120 gambar, selisih antara **99,17%** dan **100%** hanya berasal dari **1 gambar**. Jadi secara praktis, ketiga pendekatan transfer learning memiliki kualitas prediksi yang hampir setara, dengan **`feature_extraction` sebagai pilihan paling efisien** dari sisi rasio akurasi terhadap waktu komputasi.

### 4. Mengapa `from_scratch` Jauh Lebih Rendah dan Tidak Stabil?
- **Ketimpangan jumlah parameter vs data**: melatih **23,5 juta parameter** dari bobot acak hanya dengan **560 gambar latih** selama **5 epoch** membuat jaringan sangat kekurangan data untuk membentuk filter ekstraksi fitur yang kuat.
- **Konvergensi lambat & fluktuatif**: terlihat jelas pada grafik validasi, akurasi `from_scratch` naik-turun tajam (`0.6500 -> 0.5583 -> 0.8250 -> 0.8417 -> 0.7667`) karena bobot dan statistik BatchNorm masih beradaptasi besar-besaran di tiap epoch.
- **Tanda overfitting dan bias kesalahan**: pada Epoch 5 akurasi train naik ke `83,93%` sementara validasi justru turun ke `76,67%`. Pada confusion matrix test, terdapat **25 kesalahan dari 120 gambar**, didominasi oleh **19 mobil yang salah diprediksi sebagai motor** (dibanding 6 motor yang salah diprediksi sebagai mobil), menandakan model belum berhasil mempelajari ciri umum bodi mobil dengan baik.
- **Tidak efisien**: membutuhkan waktu training hampir sama lamanya dengan `full_finetuning` (**1408,5 detik / ~23,5 menit**), tetapi akurasi test-nya tertinggal **~20 poin persentase** (`79,17%` vs `99,17%–100%`).

---

## 5. Kesimpulan

Untuk klasifikasi citra dengan **dataset terbatas (800 gambar)** dan domain yang dekat dengan ImageNet:
- **Transfer learning jauh mengungguli training dari nol** baik dari sisi akurasi (`99,17%–100%` vs `79,17%`), kecepatan konvergensi (tembus >= 90% di Epoch 1 vs tidak tercapai dalam 5 epoch), maupun stabilitas.
- **`feature_extraction`** menjadi opsi terbaik bila komputasi terbatas (CPU) karena ~3x lebih cepat dengan akurasi hampir identik dengan fine-tuning penuh.
- **`full_finetuning`** memberikan akurasi test tertinggi (**100%**), cocok bila waktu komputasi atau GPU tersedia.

---

## 6. Struktur Folder

```text
TransferLearning/
├── CarMotorcycleResNet50.ipynb      # Notebook eksperimen training & evaluasi
├── dataset.py                       # Script unduh, deduplikasi, dan split dataset Kaggle
├── README.md                        # Dokumentasi & analisis hasil eksperimen
├── dataset/                         # 800 gambar (train: 560, val: 120, test: 120)
│   ├── train/
│   │   ├── car/
│   │   └── motorcycle/
│   ├── val/
│   │   ├── car/
│   │   └── motorcycle/
│   └── test/
│       ├── car/
│       └── motorcycle/
└── hasil/                           # Output evaluasi, grafik, dan checkpoint model
    ├── ringkasan.csv
    ├── perbandingan_val.png
    ├── confusion_feature_extraction.png
    ├── confusion_partial_finetuning.png
    ├── confusion_full_finetuning.png
    ├── confusion_from_scratch.png
    ├── feature_extraction.pth
    ├── partial_finetuning.pth
    ├── full_finetuning.pth
    └── from_scratch.pth
```

---

## 7. Cara Menjalankan Ulang

1. Siapkan dataset (membutuhkan akun/akses Kaggle melalui `kagglehub`):
   ```bash
   pip install kagglehub pillow
   python dataset.py
   ```
2. Buka dan jalankan seluruh cell secara berurutan di [`CarMotorcycleResNet50.ipynb`](CarMotorcycleResNet50.ipynb) (menginstal `torch`, `torchvision`, dan `matplotlib` pada cell pertama).
