# Pertemuan 9 (P5 — CLO-6): MLOps Experiment Tracking & Manajemen Artefak (MLflow)

**Natasyahratu Zulharni** | NIM: `4222401005`  
**Mata Kuliah**: RET503 Computer Vision and Deep Learning — Program Studi Teknologi Rekayasa Robotika, Politeknik Negeri Batam  
**Proyek**: *Security Patrol Robot* — Deteksi Mobil (`car`) dan Motor (`motorcycle`)  
**Experiment MLflow**: `pj1-4222401005` ([`mlflow.db`](mlflow.db) & [`mlruns/`](mlruns))  
**Skrip Pencatat**: [`08_catat_mlflow.py`](08_catat_mlflow.py)

---

## 1. Posisi Pertemuan 9 dalam Siklus MLOps

| Aspek | Pertemuan 8 (Evaluasi) | **Pertemuan 9 (Tracking & Champion)** | Pertemuan 10 (Edge Deployment) |
| :--- | :--- | :--- | :--- |
| **CLO** | CLO-5 | **CLO-6** | CLO-7 |
| **Pertanyaan Utama** | Seberapa bagus model ini? | **Model mana yang dipakai, dan dari mana asalnya?** | Apakah model cukup cepat di perangkat robot? |
| **Masukan** | Model hasil PJ1 | **Semua run PJ1 (`E1`, `E2`, `E3`)** | Run champion & `best.pt` |
| **Keluaran** | Metrik & diagnosis tiap run | **Satu champion yang terukur & bisa diulang** | Model ONNX/TensorRT & laporan benchmark |
| **Asesmen** | Pertanyaan tertulis & lisan | **Jurnal & Portofolio (P5)** | Performance rating |

---

## 2. Empat Hal yang Dicatat di Setiap Run MLflow

Seluruh eksperimen PJ1 (`E1_pretrained`, `E2_scratch`, `E3_tuning`) dicatat ke MLflow menggunakan [`08_catat_mlflow.py`](08_catat_mlflow.py) **tanpa melatih ulang**, sehingga empat komponen *reproducibility* tersimpan lengkap di satu tempat:

| Kategori | Arti | Yang Tercatat di Experiment `pj1-4222401005` |
| :--- | :--- | :--- |
| **1. Parameter** | Pengaturan sebelum training (`args.yaml`) | `model` (`yolo26n.pt` / `.yaml`), `pretrained`, `epochs=30`, `imgsz=416/640`, `batch=16`, `seed=0`, `optimizer=auto`, `lr0=0.01`, `mosaic=1.0`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_v=0.4` |
| **2. Metrik** | Angka hasil evaluasi & benchmark | `val_mAP50`, `val_mAP50_95`, `val_precision`, `val_recall`, `train_box_loss`, `val_box_loss`, `epoch_mAP50_95`, `inferensi_ms_val`, `latency_ms`, `latency_p95_ms`, `fps`, `waktu_latih_menit` |
| **3. Artefak** | File hasil training & evaluasi | `weights/best.pt`, `training/args.yaml`, `training/results.csv`, `training/results.png`, `training/results.svg`, `evaluasi/confusion_matrix.svg`, `evaluasi/BoxPR_curve.svg`, `evaluasi/BoxF1_curve.svg` |
| **4. Metadata (Tags)** | Konteks agar run bisa ditelusuri & diulang | `nim=4222401005`, `dataset_sidik_jari=B16EDE3E3B12`, `git_commit=523a891`, `perangkat_fps`, `perubahan`, `terpilih_di_pj1`, `stage=champion`, `alasan` |

---

## 3. Tabel Perbandingan Run & Benchmark FPS

Benchmark kecepatan dijalankan pada **satu perangkat yang sama** dengan perintah `--ukur-fps` (batch 1, 10 kali pemanasan + 50 gambar validasi dari `dataset_pj1/images/val`):

- **Perangkat Uji FPS**: `LAPTOP-JTA1ADKU — Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz (CPU)`
- **Dataset & Sidik Jari Label**: `dataset_pj1` (`B16EDE3E3B12`) | **Commit Git**: `523a891`

### Tabel Ringkasan Keputusan Champion (Format PPT Pertemuan 9)

| Run | Perubahan | `mAP50` (Val) | **`mAP50-95` (Val)** | `Precision` | `Recall` | `val_box_loss` | Inferensi Val GPU (ms) | Latency CPU (ms) | p95 Latency CPU (ms) | **FPS CPU** | Waktu Latih | **Keputusan** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E1_pretrained`** | `yolo26n.pt`, `imgsz=416` (baseline) | **`0.9429`** | **`0.8462`** | `0.9316` | **`0.8980`** | **`0.554`** | `4.06` | `53.32` | `73.67` | **`18.76`** | `2.84 mnt` | **CHAMPION**: paling akurat & cepat |
| `E3_tuning` | `yolo26n.pt`, `imgsz=640` | `0.9382` | `0.8290` | **`0.9745`** | `0.8329` | `0.559` | `4.36` | `63.75` | `100.40` | `15.69` | `3.50 mnt` | **Ditolak**: ~16% lebih lambat, Recall & mAP50-95 turun |
| `E2_scratch` | `yolo26n.yaml` (bobot acak, `imgsz=416`) | `0.7176` | `0.4182` | `0.8696` | `0.6808` | `1.546` | `2.53` | `38.58` | `64.80` | `25.92` | `2.63 mnt` | **Ditolak**: *underfitting* berat tanpa pretrained |

| Run | Run ID MLflow | Tag `stage` | Artefak `weights/best.pt` |
| :--- | :--- | :---: | :---: |
| **`E1_pretrained`** | `91493727c623479fab19c6e4c8e2456e` | **`champion`** | Ada (`5.17 MB`) |
| `E2_scratch` | `73cc62bd14a64a109f28f3153bceb94a` | `-` | Ada (`5.11 MB`) |
| `E3_tuning` | `4bbcd95b56074dff91840a8c3bf1364f` | `-` | Ada (`5.20 MB`) |

---

## 4. Aturan & Urutan 5 Kriteria Penentuan Champion

Sesuai **Bagian 4 Materi Pertemuan 9**, *champion* adalah **run dengan `mAP50-95` validasi tertinggi di antara run yang memenuhi batas kecepatan** — bukan sekadar mAP tertinggi tanpa melihat kestabilan loss, keseimbangan kelas, dan FPS. Berikut pemeriksaan 5 tahap secara berurutan:

### Tahap 1 — Kurva Loss (`train_box_loss` & `val_box_loss`)
- **`E1_pretrained`** memiliki `val_box_loss` terendah (**`0.554`**) dengan `train_box_loss = 0.388`; kedua kurva loss turun stabil tanpa lonjakan *overfitting* di akhir training (puncak `mAP50-95` dicapai pada Epoch 21 = `0.8473`).
- **`E2_scratch`** masih memiliki `val_box_loss` sangat tinggi (**`1.546`**) dan `train_box_loss = 1.452` — tanda jelas *underfitting* karena 30 epoch dari bobot acak belum cukup → **dibuang**.

### Tahap 2 — Metrik Per Kelas (`Precision`, `Recall`, `mAP50`, `mAP50-95`)
Memastikan tidak ada kelas yang tertinggal jauh pada kandidat terkuat (`E1_pretrained`):

| Split | Kelas | Jumlah Kotak | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Val** | `car` | 58 | `0.928` | `0.879` | `0.948` | `0.856` |
| **Val** | `motorcycle` | 84 | `0.935` | `0.917` | `0.937` | `0.836` |
| **Test** | `car` | 29 | `0.863` | `0.867` | **`0.948`** | **`0.879`** |
| **Test** | `motorcycle` | 46 | **`0.979`** | `0.804` | `0.907` | `0.680` |

Kedua kelas seimbang pada validasi (`mAP50-95`: `0.856` vs `0.836`; `Recall`: `0.879` vs `0.917`), tidak ada kelas yang tertinggal.

### Tahap 3 — Kecepatan (`FPS`, `latency_ms`, `latency_p95_ms`) di Perangkat yang Sama
- Target proyek *Security Patrol Robot*: **`>= 15 FPS`** (`<= 66 ms/frame`).
- **`E1_pretrained` (`imgsz=416`)**: **`18.76 FPS`** (`latency 53.32 ms`, `p95 73.67 ms`) — lolos target dengan margin aman bahkan di CPU laptop.
- **`E3_tuning` (`imgsz=640`)**: **`15.69 FPS`** (`latency 63.75 ms`, `p95 100.40 ms`) — ~16% lebih lambat dan latensi ekor (*p95*) menembus >100 ms tanpa kenaikan akurasi.
- *(Catatan: `E2_scratch` tercatat `25.92 FPS` hanya karena beban NMS lebih sedikit akibat banyak objek gagal terdeteksi / underfitting, namun sudah gugur di Tahap 1 & 4.)*

### Tahap 4 — `mAP50-95` Validasi Tertinggi (Plus `mAP50` & `Recall`)
Dari kandidat yang lolos kurva loss, keseimbangan kelas, dan kecepatan (`E1` vs `E3`):
- **`E1_pretrained`** unggul pada tiga metrik kunci sekaligus:
  - **`mAP50-95` tertinggi**: **`0.8462`** (vs `E3`: `0.8290`, selisih `+0.0172`)
  - **`mAP50` tertinggi**: **`0.9429`** (vs `E3`: `0.9382`)
  - **`Recall` tertinggi**: **`0.8980`** (vs `E3`: `0.8329`, selisih `+0.0651` — sangat penting untuk robot patroli agar kendaraan tidak terlewat)
- **`E3_tuning`** memang memiliki `Precision` sedikit lebih tinggi (`0.9745` vs `0.9316`), namun mengorbankan `Recall` (-6,5%), menurunkan `mAP50-95`, dan memperlambat FPS → **ditolak**.

### Tahap 5 — Evaluasi Champion di Data Test (Dipakai Sekali Saja)
Model terpilih **`E1_pretrained`** diuji **sekali saja** pada data `test` (58 gambar, 75 kotak):
- **`mAP50 = 0.928`** (target `>= 0.850` — tercapai)
- **`mAP50-95 = 0.779`** (target `>= 0.650` — tercapai)
- **`Precision = 0.921`** | **`Recall = 0.836`**

**Kesimpulan Penentuan Champion:** **`E1_pretrained`** (`run_id: 91493727c623479fab19c6e4c8e2456e`) ditetapkan sebagai **`stage = champion`** karena merupakan kombinasi terbaik antara akurasi ketat (`mAP50-95 = 0.8462`), daya tangkap objek (`Recall = 0.8980`), kestabilan loss (`val_box_loss = 0.554`), dan kecepatan inferensi (`18.76 FPS` / `53.32 ms` di CPU).

---

## 5. Dokumentasi Visual Dashboard MLflow & Grafik Evaluasi

### A. Perbandingan 3 Run (MLflow Compare — Parallel Coordinates Plot)
![MLflow Compare Parallel Coordinates](screenshots/01_compare_plot.png)

### B. Perbandingan Run Details & Parameters (`imgsz`, `model`, `pretrained` tersorot berbeda)
![MLflow Compare Parameters](screenshots/02_compare_params.png)

### C. Perbandingan Metrik Kecepatan (`fps`, `latency_ms`, `latency_p95_ms`) & `train_box_loss`
![MLflow Compare Metrics FPS](screenshots/03_compare_metrics_fps.png)

### D. Perbandingan Metrik Akurasi (`val_mAP50`, `val_mAP50_95`, `val_precision`, `val_recall`) & Tags (`stage = champion`)
![MLflow Compare Metrics and Tags](screenshots/04_compare_metrics_tags.png)

### E. Detail Run Champion `E1_pretrained` (Overview & Tags)
![MLflow Champion Overview and Tags](screenshots/05_champion_overview_tags.png)

### F. Grafik Pelatihan & Artefak Evaluasi Run Champion (`E1_pretrained`)

| Kurva Loss & mAP (`results.png`) | Confusion Matrix (`confusion_matrix.svg`) |
| :---: | :---: |
| ![E1 Results](../Pj1_projek/hasil_praktik/E1_pretrained/results.png) | ![E1 Confusion Matrix](../Pj1_projek/hasil_praktik/E1_pretrained/confusion_matrix.svg) |

| Kurva Precision–Recall (`BoxPR_curve.svg`) | Kurva F1–Confidence (`BoxF1_curve.svg`) |
| :---: | :---: |
| ![E1 PR Curve](../Pj1_projek/hasil_praktik/E1_pretrained/BoxPR_curve.svg) | ![E1 F1 Curve](../Pj1_projek/hasil_praktik/E1_pretrained/BoxF1_curve.svg) |

---

## 6. Uji Reproducibility dari Run ID & Serah Terima ke Pertemuan 10

### Uji Sederhana Reproducibility (Cukup dari Run ID `91493727c623479fab19c6e4c8e2456e`)

| Komponen | Lokasi di MLflow | Nilai / Bukti |
| :--- | :--- | :--- |
| **`best.pt`** | `Artifacts > weights/best.pt` | Tersedia (`5.17 MB`, tanpa peringatan hilang) |
| **Pengaturan Training** | `Params` & `Artifacts > training/args.yaml` | `yolo26n.pt`, `epochs=30`, `imgsz=416`, `batch=16`, `seed=0` |
| **Versi Data & Kode** | `Tags` | `dataset_sidik_jari = B16EDE3E3B12`, `git_commit = 523a891` |
| **Alasan Dipilih** | `Tags` | `stage = champion`, `alasan = mAP50-95 val tertinggi (0.8462)...` |

### Daftar Bahan Serah Terima Champion ke Pertemuan 10 (ONNX / TensorRT)

| Bahan dari Run Champion | Nilai / Lokasi | Dipakai di Pertemuan 10–11 untuk |
| :--- | :--- | :--- |
| **`best.pt`** | [`mlruns/1/91493727c623479fab19c6e4c8e2456e/artifacts/weights/best.pt`](mlruns/1/91493727c623479fab19c6e4c8e2456e/artifacts/weights/best.pt) | Sumber `yolo export model=best.pt format=onnx` |
| **`imgsz`** | `416` | Ukuran input export harus sama dengan saat training |
| **Nama kelas (`data.yaml`)** | `0: car`, `1: motorcycle` ([`../Pj1_projek/dataset_pj1/data.yaml`](../Pj1_projek/dataset_pj1/data.yaml)) | Memastikan label keluaran ONNX/TensorRT benar |
| **`mAP50-95` PyTorch** | Val `0.8462` / Test `0.779` | Pembanding: akurasi setelah konversi tidak boleh turun jauh |
| **Latency & FPS PyTorch** | `53.32 ms` / `18.76 FPS` (`p95 73.67 ms`) di CPU laptop | Pembanding seberapa besar percepatan ONNX / TensorRT |
| **Kurva F1 (Confidence Threshold)** | `Artifacts > evaluasi/BoxF1_curve.svg` | Penentuan confidence threshold saat inferensi di robot |
| **Sidik jari dataset** | `B16EDE3E3B12` | Menjamin data validasi yang sama dipakai saat uji konversi |
| **Gambar validasi** | [`../Pj1_projek/dataset_pj1/images/val/`](../Pj1_projek/dataset_pj1/images/val) (113 gambar) | Data validasi & kalibrasi INT8 di Pertemuan 11 |

### Rencana Pencatatan Lanjutan di Experiment `pj1-4222401005` (Pertemuan 9 → 11)

| Run | Format | Perangkat | mAP50-95 Val | FPS | Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`E1_pretrained`** | PyTorch (`.pt`) | `LAPTOP-JTA1ADKU` (CPU) | **`0.8462`** | **`18.76`** | **Tercatat (Pertemuan 9 — Champion)** |
| `E1-onnx` | ONNX | Edge / Jetson | *(diisi Pertemuan 10)* | *(diisi Pertemuan 10)* | Rencana Pertemuan 10 |
| `E1-trt-fp16` | TensorRT FP16 | Jetson | *(diisi Pertemuan 10)* | *(diisi Pertemuan 10)* | Rencana Pertemuan 10 |
| `E1-trt-int8` | TensorRT INT8 | Jetson | *(diisi Pertemuan 11)* | *(diisi Pertemuan 11)* | Rencana Pertemuan 11 |

---

## 7. Refleksi Portofolio P5

Pada praktik Pertemuan 9 ini, seluruh eksperimen PJ1 (`E1_pretrained`, `E2_scratch`, dan `E3_tuning`) berhasil dicatat secara terpusat ke experiment MLflow `pj1-4222401005` (`mlflow.db`) beserta parameter, metrik per epoch, artefak evaluasi (`results.png`, `confusion_matrix`, kurva PR & F1), dan file bobot `weights/best.pt`. Dengan menggabungkan evaluasi akurasi dan benchmark kecepatan pada perangkat yang sama (`LAPTOP-JTA1ADKU — Intel Core i7-1065G7 CPU`), **`E1_pretrained`** (`run_id: 91493727c623479fab19c6e4c8e2456e`) dipilih sebagai **`stage = champion`**. Model ini meraih **`mAP50-95` validasi tertinggi sebesar `0.8462`** (`mAP50 = 0.9429`, `Precision = 0.9316`, `Recall = 0.8980`, `val_box_loss = 0.554`, serta hasil uji data test `mAP50-95 = 0.779` dan `mAP50 = 0.928`) sekaligus mempertahankan kecepatan **`18.76 FPS`** (`latency 53.32 ms`, `p95 73.67 ms`) yang sudah melampaui target proyek (`>= 15 FPS`). `E3_tuning` (`imgsz=640`) ditolak karena justru menurunkan `mAP50-95` menjadi `0.8290` dan `Recall` menjadi `0.8329` dengan beban inferensi lebih lambat (`15.69 FPS` / `63.75 ms`, `p95 100.40 ms`), sedangkan `E2_scratch` ditolak karena *underfitting* berat (`mAP50-95 = 0.4182`).

Untuk iterasi eksperimen lanjutan (**hipotesis E4**), perubahan satu faktor yang paling relevan diuji dari `E1_pretrained` adalah mematikan augmentasi mosaic (`mosaic=0.0`) atau memperpanjang pelatihan menjadi `epochs=50` dengan mempertahankan `imgsz=416`, dengan hipotesis bahwa objek kendaraan pada dataset projek berukuran besar di tengah frame sehingga pengurangan pemotongan mosaic dapat meningkatkan *recall* kelas `motorcycle` di data test (`0.804`) tanpa menurunkan FPS.

Agar orang lain dapat mengulang atau memakai kembali model champion ini tanpa bertanya kepada pemilik proyek, seluruh bahan *reproducibility* sudah melekat pada **Run ID `91493727c623479fab19c6e4c8e2456e`**: bobot `weights/best.pt`, parameter training lengkap (`args.yaml` & Params), versi kode (`git_commit = 523a891`), versi dataset (`dataset_sidik_jari = B16EDE3E3B12`), perangkat uji kecepatan (`perangkat_fps`), serta alasan pemilihan (`stage = champion` & tag `alasan`).

---

## 8. Jawaban Pertanyaan Diskusi (Pertemuan 9)

1. **Folder `weights/` dikecualikan dari Git. Apa akibatnya untuk pertemuan 10, dan di mana `best.pt` sebaiknya disimpan?**  
   Akibatnya pada Pertemuan 10 file `best.pt` champion tidak tersedia bagi anggota tim lain untuk dikonversi ke ONNX/TensorRT sehingga model tidak dapat dipakai ulang tanpa melatih dari nol. File `best.pt` sebaiknya disimpan sebagai **artefak run di MLflow** (`Artifacts > weights/best.pt`) atau di object storage / Git LFS yang tertaut langsung ke Run ID.
2. **E1 dan E3 punya `mAP50-95` yang hampir sama. Kenapa E3 tidak dipilih?**  
   Karena champion dipilih berdasarkan **`mAP50-95` tertinggi di antara model yang efisien secara kecepatan**. Di data kami `E3_tuning` (`imgsz=640`) lebih lambat ~16% (`15.69 FPS` / `63.75 ms`, `p95 100.40 ms` vs `E1` `18.76 FPS` / `53.32 ms`, `p95 73.67 ms`) sekaligus mengalami penurunan `Recall` (`0.8329` vs `0.8980`) dan `mAP50-95` (`0.8290` vs `0.8462`), sehingga tidak layak dipilih.
3. **Kenapa FPS dari laptop yang berbeda tidak boleh dibandingkan langsung?**  
   Karena FPS sangat dipengaruhi perbedaan perangkat keras (tipe CPU/GPU, jumlah core, clock speed, RAM), suhu (*thermal throttling*), beban sistem lain, serta driver/runtime. Perbandingan kecepatan antar-model hanya valid jika diukur pada **perangkat yang sama** dengan data uji yang sama.
4. **Misalkan setelah dikonversi ke TensorRT di pertemuan 10, mAP champion turun sedikit tetapi FPS naik dua kali lipat. Apakah konversi itu layak? Apa yang perlu Anda lihat selain mAP?**  
   Umumnya **layak** jika penurunan mAP tetap dalam batas toleransi target proyek sementara lonjakan FPS 2× membuat deteksi berjalan *real-time* di robot. Selain mAP rata-rata, hal lain yang wajib diperiksa adalah **AP & Recall per kelas** (memastikan kelas kritis tidak anjlok), **confusion matrix** (lonjakan *false positive* / *false negative*), **p95/p99 latency** (kestabilan frame), serta **konsumsi memori & daya** pada Jetson/edge device.

---

## 9. Cara Membuka Kembali Dashboard MLflow

```powershell
cd "C:\Users\muham\Documents\computer-vision-deep-learning\PJ1\MLOps"
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Buka **http://127.0.0.1:5000** → klik **Model training** di kiri atas → buka experiment **`pj1-4222401005`**.
