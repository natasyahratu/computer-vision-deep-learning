# Pertemuan 9 (P5 — CLO-6): MLOps Experiment Tracking & Manajemen Artefak (MLflow)

**Natasyahratu Zulharni** | NIM: `4222401005`  
**Mata Kuliah**: RET503 Computer Vision and Deep Learning — Program Studi Teknologi Rekayasa Robotika, Politeknik Negeri Batam  
**Proyek**: *Security Patrol Robot* — Deteksi Mobil (`car`) dan Motor (`motorcycle`)  
**Experiment MLflow**: `pj1-4222401005` ([`mlflow.db`](mlflow.db) & [`mlruns/`](mlruns))  
**Skrip Pencatat**: [`08_catat_mlflow.py`](08_catat_mlflow.py) | **Notebook E4**: [`E4_Colab.ipynb`](E4_Colab.ipynb)

---

## 1. Posisi Pertemuan 9 dalam Siklus MLOps

| Aspek | Pertemuan 8 (Evaluasi) | **Pertemuan 9 (Tracking & Champion)** | Pertemuan 10 (Edge Deployment) |
| :--- | :--- | :--- | :--- |
| **CLO** | CLO-5 | **CLO-6** | CLO-7 |
| **Pertanyaan Utama** | Seberapa bagus model ini? | **Model mana yang dipakai, dan dari mana asalnya?** | Apakah model cukup cepat di perangkat robot? |
| **Masukan** | Model hasil PJ1 | **Semua run PJ1 (`E1`–`E3`) + eksperimen hipotesis `E4`** | Run champion & `best.pt` |
| **Keluaran** | Metrik & diagnosis tiap run | **Satu champion yang terukur & bisa diulang** | Model ONNX/TensorRT & laporan benchmark |
| **Asesmen** | Pertanyaan tertulis & lisan | **Jurnal & Portofolio (P5)** | Performance rating |

---

## 2. Empat Hal yang Dicatat di Setiap Run MLflow

Seluruh eksperimen (`E1_pretrained`, `E2_scratch`, `E3_tuning`, dan **`E4_epochs50`**) dicatat ke MLflow menggunakan [`08_catat_mlflow.py`](08_catat_mlflow.py) sehingga empat komponen *reproducibility* tersimpan lengkap di satu tempat:

| Kategori | Arti | Yang Tercatat di Experiment `pj1-4222401005` |
| :--- | :--- | :--- |
| **1. Parameter** | Pengaturan sebelum training (`args.yaml`) | `model` (`yolo26n.pt` / `.yaml`), `pretrained`, `epochs=30/50`, `imgsz=416/640`, `batch=16`, `seed=0`, `optimizer=auto`, `lr0=0.01`, `mosaic=1.0`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_v=0.4` |
| **2. Metrik** | Angka hasil evaluasi & benchmark | `val_mAP50`, `val_mAP50_95`, `val_precision`, `val_recall`, `train_box_loss`, `val_box_loss`, `epoch_mAP50_95`, `inferensi_ms_val`, `latency_ms`, `latency_p95_ms`, `fps`, `waktu_latih_menit`, serta metrik `test_*` pada run champion |
| **3. Artefak** | File hasil training & evaluasi | `weights/best.pt`, `training/args.yaml`, `training/results.csv`, `training/results.png`, `training/results.svg`, `evaluasi/confusion_matrix.svg`, `evaluasi/BoxPR_curve.svg`, `evaluasi/BoxF1_curve.svg` |
| **4. Metadata (Tags)** | Konteks agar run bisa ditelusuri & diulang | `nim=4222401005`, `dataset_sidik_jari=B16EDE3E3B12`, `git_commit=b35f520`, `perangkat_fps`, `perubahan`, `terpilih_di_pj1`, `stage=champion`, `alasan` |

---

## 3. Tabel Perbandingan 4 Run (`E1`–`E4`) & Benchmark FPS

Benchmark kecepatan dijalankan dalam **satu sesi berurutan di perangkat yang sama** memakai `--ukur-fps` (batch 1, 10 pemanasan + 50 gambar validasi dari `dataset_pj1/images/val`):

- **Perangkat Uji FPS**: `LAPTOP-JTA1ADKU — Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz (CPU)`
- **Dataset & Sidik Jari Label**: `dataset_pj1` (`B16EDE3E3B12`) | **Commit Git**: `b35f520`

### Tabel Ringkasan Keputusan Champion (Format PPT Pertemuan 9)

| Run | Perubahan | `mAP50` (Val) | **`mAP50-95` (Val)** | `Precision` | `Recall` | `val_box_loss` | Inferensi Val GPU (ms) | Latency CPU (ms) | p95 Latency CPU (ms) | **FPS CPU** | Waktu Latih | **Keputusan** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E4_epochs50`** | `yolo26n.pt`, `imgsz=416`, **`epochs=50`** | **`0.9537`** | **`0.8529`** | `0.9677` | **`0.9011`** | `0.574` | **`2.83`** | **`25.67`** | **`30.20`** | **`38.95`** | `4.92 mnt` | **CHAMPION BARU**: mAP50-95, mAP50, Recall & FPS tertinggi |
| `E1_pretrained` | `yolo26n.pt`, `imgsz=416`, `epochs=30` (baseline) | `0.9429` | `0.8462` | `0.9316` | `0.8980` | **`0.554`** | `4.06` | `27.66` | `30.77` | `36.15` | `2.84 mnt` | Runner-up (champion awal PJ1, digantikan E4) |
| `E3_tuning` | `yolo26n.pt`, **`imgsz=640`**, `epochs=30` | `0.9382` | `0.8290` | **`0.9745`** | `0.8329` | `0.559` | `4.36` | `46.06` | `74.69` | `21.71` | `3.50 mnt` | **Ditolak**: ~44% lebih lambat (p95 74,7 ms), mAP50-95 & Recall turun |
| `E2_scratch` | `yolo26n.yaml` (bobot acak, `imgsz=416`) | `0.7176` | `0.4182` | `0.8696` | `0.6808` | `1.546` | `2.53` | `28.08` | `35.31` | `35.62` | `2.63 mnt` | **Ditolak**: *underfitting* berat tanpa pretrained |

| Run | Run ID MLflow | Tag `stage` | Artefak `weights/best.pt` |
| :--- | :--- | :---: | :---: |
| **`E4_epochs50`** | `e3a1ed4dfabd478a9e75ea8396f8d31c` | **`champion`** | Ada (`5.17 MB`) |
| `E1_pretrained` | `aee96cf2622042039fe8db9937dfdf0b` | `-` | Ada (`5.17 MB`) |
| `E3_tuning` | `4d48eeca19cc4136b88b468b985b1cbe` | `-` | Ada (`5.20 MB`) |
| `E2_scratch` | `e1d8337658e34bc28fa3f4b516859165` | `-` | Ada (`5.11 MB`) |

---

## 4. Hipotesis E4 & Urutan 5 Kriteria Penentuan Champion

### Hipotesis Eksperimen E4 (`E4_epochs50`)
Dari analisis PJ1, `E1_pretrained` (`epochs=30`, `imgsz=416`) masih terus menurun *loss*-nya hingga akhir pelatihan dan *recall* kelas `motorcycle` pada data test berada di `0.804`. Dengan prinsip **satu perubahan per eksperimen**, `E4_epochs50` hanya mengubah **`epochs=30 -> 50`** (seluruh pengaturan lain identik: `yolo26n.pt`, `imgsz=416`, `batch=16`, `seed=0`) dengan hipotesis bahwa pelatihan lebih panjang (termasuk fase *close_mosaic* di 10 epoch terakhir) akan meningkatkan ketepatan kotak (`mAP50-95`) dan *recall* tanpa mengurangi FPS karena `imgsz` tetap `416`. **Hasilnya: hipotesis terbukti!**

### Pemeriksaan 5 Tahap Pemilihan Champion (Sesuai Materi Pertemuan 9)

1. **Kurva Loss (`train_box_loss` & `val_box_loss`)**:
   - **`E4_epochs50`** menunjukkan penurunan stabil `train/box_loss` (`0.90 -> 0.355`) dan `val/cls_loss` (`0.65 -> 0.408`), sementara `val/box_loss` stabil di `0.55–0.57` tanpa lonjakan *overfitting*; puncak `mAP50-95` tercapai di **Epoch 42 (`0.8529`)**.
   - **`E2_scratch`** gagal konvergen (`val_box_loss = 1.546`, `train_box_loss = 1.452`) → **dibuang**.

2. **Metrik Per Kelas (`Precision`, `Recall`, `mAP50`, `mAP50-95` — `E4_epochs50`)**:
   Memastikan tidak ada kelas yang tertinggal pada kandidat champion:

   | Split | Kelas | Jumlah Kotak | Precision | Recall | mAP50 | mAP50-95 |
   | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
   | **Val** | `car` | 58 | `0.963` | `0.885` | `0.967` | `0.874` |
   | **Val** | `motorcycle` | 84 | `0.973` | `0.917` | `0.940` | `0.831` |
   | **Test** | `car` | 29 | `0.808` | **`0.966`** | **`0.967`** | **`0.903`** |
   | **Test** | `motorcycle` | 46 | **`0.976`** | **`0.886`** | **`0.942`** | **`0.715`** |

   Kedua kelas sangat kuat dan seimbang; bahkan pada data test, *recall* `motorcycle` melonjak **+8,2%** (`0.804` di `E1` → **`0.886`** di `E4`) dan `mAP50-95` `car` menembus **`0.903`**.

3. **Kecepatan (`FPS`, `latency_ms`, `latency_p95_ms`) di Perangkat yang Sama**:
   - Target proyek *Security Patrol Robot*: **`>= 15 FPS`** (`<= 66 ms/frame`), atau aturan relatif laptop (`>= 80%` dari run tercepat = `>= 31.2 FPS`).
   - **`E4_epochs50` (`imgsz=416`)**: **`38.95 FPS`** (`25.67 ms`, `p95 30.20 ms`) — **tercepat (100%)** dan stabil (*p95* hanya `30.2 ms`).
   - `E1_pretrained` (`imgsz=416`): `36.15 FPS` (`27.66 ms`, `p95 30.77 ms`) — lolos batas kecepatan (92,8% dari tercepat).
   - `E3_tuning` (`imgsz=640`): `21.71 FPS` (`46.06 ms`, `p95 74.69 ms`) — **tidak lolos aturan relatif** (hanya 55,7% dari tercepat; ~1,8× lebih lambat dari `E4`) → **dibuang**.

4. **`mAP50-95` Validasi Tertinggi di antara Kandidat yang Lolos Kecepatan**:
   - **`E4_epochs50`** unggul atas `E1_pretrained` di semua metrik validasi sekaligus:
     - **`mAP50-95`**: **`0.8529`** vs `0.8462` (`+0.0067`)
     - **`mAP50`**: **`0.9537`** vs `0.9429` (`+0.0108`)
     - **`Precision`**: **`0.9677`** vs `0.9316` (`+0.0361`)
     - **`Recall`**: **`0.9011`** vs `0.8980` (`+0.0031`)
   - Sesuai **Langkah 11 Panduan MLflow**, tag **`stage = champion`** dipindahkan dari `E1_pretrained` ke **`E4_epochs50`** (`run_id: e3a1ed4dfabd478a9e75ea8396f8d31c`).

5. **Evaluasi Champion Baru (`E4_epochs50`) di Data Test (Dipakai Sekali Saja)**:
   - **`mAP50 = 0.9541`** (naik dari `0.928` di `E1`, melampaui target `>= 0.850`)
   - **`mAP50-95 = 0.8088`** (naik dari `0.779` di `E1`, melampaui target `>= 0.650`)
   - **`Precision = 0.8922`** | **`Recall = 0.9259`** (naik tajam dari `0.836` di `E1`)

---

## 5. Dokumentasi Visual Dashboard MLflow & Grafik Champion (`E4_epochs50`)

### A. Grafik Pelatihan & Artefak Evaluasi Run Champion (`E4_epochs50`)

| Kurva Loss & mAP 50 Epoch (`results.png`) | Confusion Matrix Validasi (`confusion_matrix.svg`) |
| :---: | :---: |
| ![E4 Results](../Pj1_projek/hasil_praktik/E4_epochs50/results.png) | ![E4 Confusion Matrix](../Pj1_projek/hasil_praktik/E4_epochs50/confusion_matrix.svg) |

| Kurva Precision–Recall (`BoxPR_curve.svg`) | Kurva F1–Confidence (`BoxF1_curve.svg`) |
| :---: | :---: |
| ![E4 PR Curve](../Pj1_projek/hasil_praktik/E4_epochs50/BoxPR_curve.svg) | ![E4 F1 Curve](../Pj1_projek/hasil_praktik/E4_epochs50/BoxF1_curve.svg) |

### B. Evaluasi Data Test Champion Baru (`E4_epochs50`)

| Confusion Matrix Data Test (`TEST_E4_champion`) | Contoh Prediksi Data Test (`TEST_E4_champion`) |
| :---: | :---: |
| ![E4 Test Confusion Matrix](../Pj1_projek/hasil_praktik/TEST_E4_champion/confusion_matrix.svg) | ![E4 Test Predictions](../Pj1_projek/hasil_praktik/TEST_E4_champion/val_batch0_pred.jpg) |

### C. Screenshot Dashboard MLflow UI (Compare 4 Run `E1`–`E4` & Champion `E4_epochs50`)

#### 1. Halaman Compare — Parallel Coordinates Plot & Run Details (4 Run)
![MLflow Compare 4 Runs Plot](screenshots/01_compare_4runs_plot.jpg)

#### 2. Halaman Compare — Parameters (`epochs`, `imgsz`, `model`) & Metrik Kecepatan (`fps`, `latency_ms`, `latency_p95_ms`)
![MLflow Compare 4 Runs Params and FPS](screenshots/02_compare_4runs_params_fps.jpg)

#### 3. Halaman Compare — Parameters (`pretrained`) & Metrik Test/Loss (`test_mAP50_95`, `test_recall`, `val_box_loss`)
![MLflow Compare 4 Runs Metrics Test](screenshots/03_compare_4runs_metrics_test.png)

#### 4. Halaman Compare — Metrik Validasi (`val_mAP50`, `val_mAP50_95`, `val_precision`, `val_recall`, `waktu_latih_menit`)
![MLflow Compare 4 Runs Metrics Val](screenshots/04_compare_4runs_metrics_val.png)

#### 5. Halaman Compare — Tags (`stage = champion`, `alasan`, `dataset_sidik_jari`, `git_commit`, `perangkat_fps`)
![MLflow Compare 4 Runs Tags](screenshots/05_compare_4runs_tags.png)

#### 6. Detail Run Champion `E4_epochs50` — Tab Overview (Metrics, Parameters, Run ID, & Tags)
![MLflow Champion E4 Overview](screenshots/06_champion_e4_overview.jpg)

#### 7. Detail Run Champion `E4_epochs50` — Tab Model Metrics (Kurva 50 Epoch & Metrik Akhir)
![MLflow Champion E4 Model Metrics](screenshots/07_champion_e4_model_metrics.jpg)

---

## 6. Uji Reproducibility dari Run ID & Serah Terima ke Pertemuan 10

### Uji Sederhana Reproducibility (Cukup dari Run ID `e3a1ed4dfabd478a9e75ea8396f8d31c`)

| Komponen | Lokasi di MLflow | Nilai / Bukti |
| :--- | :--- | :--- |
| **`best.pt`** | `Artifacts > weights/best.pt` | Tersedia (`5.17 MB`, tanpa peringatan hilang) |
| **Pengaturan Training** | `Params` & `Artifacts > training/args.yaml` | `yolo26n.pt`, `epochs=50`, `imgsz=416`, `batch=16`, `seed=0` |
| **Versi Data & Kode** | `Tags` | `dataset_sidik_jari = B16EDE3E3B12`, `git_commit = b35f520` |
| **Alasan Dipilih** | `Tags` | `stage = champion`, `alasan = mAP50-95 val tertinggi (0.8529)...` |

### Daftar Bahan Serah Terima Champion ke Pertemuan 10 (ONNX / TensorRT)

| Bahan dari Run Champion | Nilai / Lokasi | Dipakai di Pertemuan 10–11 untuk |
| :--- | :--- | :--- |
| **`best.pt`** | [`mlruns/1/e3a1ed4dfabd478a9e75ea8396f8d31c/artifacts/weights/best.pt`](mlruns/1/e3a1ed4dfabd478a9e75ea8396f8d31c/artifacts/weights/best.pt) | Sumber `yolo export model=best.pt format=onnx` |
| **`imgsz`** | `416` | Ukuran input export harus sama dengan saat training |
| **Nama kelas (`data.yaml`)** | `0: car`, `1: motorcycle` ([`../Pj1_projek/dataset_pj1/data.yaml`](../Pj1_projek/dataset_pj1/data.yaml)) | Memastikan label keluaran ONNX/TensorRT benar |
| **`mAP50-95` PyTorch** | Val `0.8529` / Test `0.8088` | Pembanding: akurasi setelah konversi tidak boleh turun jauh |
| **Latency & FPS PyTorch** | `25.67 ms` / `38.95 FPS` (`p95 30.20 ms`) di CPU laptop | Pembanding seberapa besar percepatan ONNX / TensorRT |
| **Kurva F1 (Confidence Threshold)** | `Artifacts > evaluasi/BoxF1_curve.svg` | Penentuan confidence threshold saat inferensi di robot |
| **Sidik jari dataset** | `B16EDE3E3B12` | Menjamin data validasi yang sama dipakai saat uji konversi |
| **Gambar validasi** | [`../Pj1_projek/dataset_pj1/images/val/`](../Pj1_projek/dataset_pj1/images/val) (113 gambar) | Data validasi & kalibrasi INT8 di Pertemuan 11 |

### Rencana Pencatatan Lanjutan di Experiment `pj1-4222401005` (Pertemuan 9 → 11)

| Run | Format | Perangkat | mAP50-95 Val | FPS | Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`E4_epochs50`** | PyTorch (`.pt`) | `LAPTOP-JTA1ADKU` (CPU) | **`0.8529`** | **`38.95`** | **Tercatat (Pertemuan 9 — Champion)** |
| `E4-onnx` | ONNX | Edge / Jetson | *(diisi Pertemuan 10)* | *(diisi Pertemuan 10)* | Rencana Pertemuan 10 |
| `E4-trt-fp16` | TensorRT FP16 | Jetson | *(diisi Pertemuan 10)* | *(diisi Pertemuan 10)* | Rencana Pertemuan 10 |
| `E4-trt-int8` | TensorRT INT8 | Jetson | *(diisi Pertemuan 11)* | *(diisi Pertemuan 11)* | Rencana Pertemuan 11 |

---

## 7. Refleksi Portofolio P5

Pada praktik Pertemuan 9 ini, keempat eksperimen (`E1_pretrained`, `E2_scratch`, `E3_tuning`, dan eksperimen hipotesis baru **`E4_epochs50`**) berhasil dicatat secara terpusat di MLflow (`pj1-4222401005`, `mlflow.db`) lengkap dengan parameter, kurva pelatihan per epoch, artefak evaluasi, file bobot `weights/best.pt`, dan benchmark FPS pada perangkat yang sama (`LAPTOP-JTA1ADKU — Intel Core i7-1065G7 CPU`). Hipotesis untuk **E4** disusun berdasarkan pengamatan bahwa pada `E1_pretrained` (`epochs=30`, `imgsz=416`) *loss* pelatihan masih terus menurun dan *recall* kelas `motorcycle` di data test berada di `0.804`; oleh karena itu diuji satu perubahan saja berupa perpanjangan pelatihan menjadi **`epochs=50`** (`E4_epochs50`) sambil mempertahankan `imgsz=416` agar kecepatan inferensi tidak menurun.

Hasil eksperimen membuktikan hipotesis tersebut: **`E4_epochs50`** (`run_id: e3a1ed4dfabd478a9e75ea8396f8d31c`) mengungguli baseline `E1_pretrained` di seluruh metrik validasi dengan **`mAP50-95 = 0.8529`** (vs `E1` `0.8462`), **`mAP50 = 0.9537`** (vs `0.9429`), **`Precision = 0.9677`** (vs `0.9316`), dan **`Recall = 0.9011`** (vs `0.8980`), dengan puncak tercapai di Epoch 42 tanpa *overfitting*. Dari sisi kecepatan, `E4_epochs50` juga menjadi yang tercepat di CPU laptop dengan **`38.95 FPS`** (`latency 25.67 ms`, `p95 30.20 ms`), jauh lebih cepat dibanding `E3_tuning` (`imgsz=640`, `21.71 FPS` / `46.06 ms`, `p95 74.69 ms`, `mAP50-95 = 0.8290`) yang ditolak karena lebih lambat ~44% sekaligus lebih rendah akurasinya, serta jauh lebih akurat dibanding `E2_scratch` (`mAP50-95 = 0.4182`, *underfitting*). Karena `E4_epochs50` unggul di akurasi sekaligus kecepatan, tag **`stage = champion`** dipindahkan ke `E4_epochs50`, dan evaluasi sekali pada data test mengonfirmasi peningkatan nyata: **`mAP50 = 0.9541`**, **`mAP50-95 = 0.8088`** (naik dari `0.779` di `E1`), dan **`Recall = 0.9259`** (dengan *recall* `motorcycle` naik dari `0.804` menjadi `0.886`).

Agar orang lain dapat mengulang atau membawa model champion ini ke Pertemuan 10 tanpa harus bertanya kepada pemilik model, seluruh bahan *reproducibility* sudah melekat pada **Run ID `e3a1ed4dfabd478a9e75ea8396f8d31c`**: file `weights/best.pt` dan kurva evaluasi di tab *Artifacts*, konfigurasi pelatihan lengkap (`model=yolo26n.pt`, `epochs=50`, `imgsz=416`, `batch=16`, `seed=0`) di tab *Params* dan `args.yaml`, versi kode (`git_commit = b35f520`) dan versi dataset (`dataset_sidik_jari = B16EDE3E3B12`) di tab *Tags*, serta catatan perangkat benchmark (`perangkat_fps`) dan alasan pemilihan (`stage = champion`, `alasan`).

---

## 8. Jawaban Pertanyaan Diskusi (Pertemuan 9)

1. **Folder `weights/` dikecualikan dari Git. Apa akibatnya untuk pertemuan 10, dan di mana `best.pt` sebaiknya disimpan?**  
   Akibatnya pada Pertemuan 10 file `best.pt` champion tidak tersedia bagi anggota tim lain untuk dikonversi ke ONNX/TensorRT sehingga model tidak dapat dipakai ulang tanpa melatih dari nol. File `best.pt` sebaiknya disimpan sebagai **artefak run di MLflow** (`Artifacts > weights/best.pt`) atau di object storage / Git LFS yang tertaut langsung ke Run ID.
2. **E1 dan E3 punya `mAP50-95` yang hampir sama. Kenapa E3 tidak dipilih?**  
   Karena champion dipilih berdasarkan **`mAP50-95` tertinggi di antara model yang efisien secara kecepatan**. Di data kami `E3_tuning` (`imgsz=640`) lebih lambat ~44% dibanding `E4` / ~40% dibanding `E1` (`21.71 FPS` / `46.06 ms`, `p95 74.69 ms` vs `E4` `38.95 FPS` / `25.67 ms` & `E1` `36.15 FPS` / `27.66 ms`) sekaligus mengalami penurunan `Recall` (`0.8329`) dan `mAP50-95` (`0.8290`), sehingga tidak layak dipilih.
3. **Kenapa FPS dari laptop yang berbeda tidak boleh dibandingkan langsung?**  
   Karena FPS sangat dipengaruhi perbedaan perangkat keras (tipe CPU/GPU, jumlah core, clock speed, RAM), suhu (*thermal throttling*), beban sistem lain, serta driver/runtime. Perbandingan kecepatan antar-model hanya valid jika diukur pada **perangkat yang sama** dengan data uji yang sama.
4. **Misalkan setelah dikonversi ke TensorRT di pertemuan 10, mAP champion turun sedikit tetapi FPS naik dua kali lipat. Apakah konversi itu layak? Apa yang perlu Anda lihat selain mAP?**  
   Umumnya **layak** jika penurunan mAP tetap dalam batas toleransi target proyek sementara lonjakan FPS 2× membuat deteksi berjalan *real-time* di robot. Selain mAP rata-rata, hal lain yang wajib diperiksa adalah **AP & Recall per kelas** (memastikan kelas kritis tidak anjlok), **confusion matrix** (lonjakan *false positive* / *false negative*), **p95/p99 latency** (kestabilan frame), serta **konsumsi memori & daya** pada Jetson/edge device.

---

## 9. Cara Membuka Dashboard MLflow

```powershell
cd "C:\Users\muham\Documents\computer-vision-deep-learning\PJ1\MLOps"
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Buka **http://127.0.0.1:5000** → klik **Model training** di kiri atas → buka experiment **`pj1-4222401005`**.
