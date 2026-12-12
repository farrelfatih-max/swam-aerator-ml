# Spesifikasi Teknis Machine Learning — IoT Swam Aerator 2.0

Dokumen ini merupakan cetak biru (*blueprint*) pengembangan subsistem **Machine Learning** untuk proyek **IoT Swam Aerator 2.0**. Arsitektur dirancang secara *decoupled* (mandiri) agar dapat langsung dibangun menggunakan data sintetis (*dummy*) pada tahap awal, lalu disambungkan secara mulus ke data *real-time* dari ESP32, PostgreSQL, dan Firebase tanpa membongkar ulang kode inti.

## 1. Konteks Proyek & Keputusan Utama

* **Latar Belakang:** Pengembangan versi 2.0 dari Swam Aerator (versi 1.0 belum memiliki fitur ML). Aplikasi web baru dibangun menggunakan **Next.js**, dengan **Firebase** dan **PostgreSQL** sebagai infrastruktur data.

* **Sensor Input:** Dissolved Oxygen (`do_level`), pH (`ph_level`), dan Suhu Air (`temperature`).

* **Mandat Interval Waktu:** Pencatatan histori dan prediksi dilakukan **per 1 jam** (sesuai arahan dosen pembimbing agar lebih akurat menangkap perubahan kondisi air dibanding interval 6 jam, sekaligus menjaga efisiensi penyimpanan).

* **Status Data Saat Ini:** Perangkat keras (ESP32 + sensor) baru mulai dirakit. Pengembangan ML dimulai dari **Fase 1 (Data Dummy Realistis)** dengan arsitektur *adapter* yang siap dialihkan ke **Fase 2 (Data Real-Time & Retraining)**.

## 2. Formulasi Masalah (Arsitektur 2 Tahap)

Jangan menggabungkan prediksi angka dan klasifikasi kualitas air ke dalam satu model ML. Pisahkan menjadi dua tahap yang transparan dan mudah diaudit:

### Tahap 1 — Multivariate 1-Step-Ahead Forecasting (ML Regresi)

* **Tujuan:** Memprediksi nilai 3 parameter sensor pada **1 jam ke depan (**$t+1$**)** berdasarkan histori per jam sebelumnya.

* **Pendekatan Model:** Latih **3 model regresi tabular terpisah** (masing-masing untuk target `do_level`, `ph_level`, dan `temperature`), namun ketiganya menerima *feature set* yang lengkap (lintas sensor + fitur waktu + status aerator jika tersedia).

* **Kandidat Algoritma:** Gunakan model tabular ringan yang tahan terhadap dataset berukuran kecil–menengah (24 baris/hari = 168 baris/minggu):

  * **Utama:** `XGBoost` (`max_depth` kecil, misal 3–5) atau `RandomForestRegressor`.

  * **Baseline Pembanding:** `Ridge Regression` atau *Naive Persistence* ($\hat{y}_{t+1} = y_t$).

  * *Catatan:* Hindari *Deep Learning* berat (LSTM/GRU) pada tahap awal karena sangat rawan *overfitting* pada dataset ratusan baris.

### Tahap 2 — Penilaian Kualitas Air (*Rule-Based Engine*)

* **Tujuan:** Menerjemahkan hasil prediksi $(\widehat{\text{DO}}_{t+1}, \widehat{\text{pH}}_{t+1}, \widehat{\text{Temp}}_{t+1})$ menjadi status kualitas air (`Optimal`, `Waspada`, `Kritis`) beserta daftar peringatan (*alerts*).

* **Konfigurasi Threshold:** Simpan ambang batas di file konfigurasi terpisah (`config/thresholds.json`) agar mudah disesuaikan dengan komoditas kolam. Gunakan standar umum budidaya air tawar sebagai *default*:

| Parameter | Optimal | Waspada | Kritis |
| ----- | ----- | ----- | ----- |
| **DO (mg/L)** | $\ge 5.0$ | $3.5 \le \text{DO} < 5.0$ | $< 3.5$ |
| **pH** | $6.5 - 8.5$ | $6.0 - 6.49$ atau $8.51 - 9.0$ | $< 6.0$ atau $> 9.0$ |
| **Suhu (**$^\circ\text{C}$**)** | $25.0 - 30.0$ | $22.0 - 24.9$ atau $30.1 - 32.0$ | $< 22.0$ atau $> 32.0$ |

* **Aturan Status Keseluruhan:**

  * Jika minimal 1 parameter masuk **Kritis** $\rightarrow$ Status = `Kritis`.

  * Jika tidak ada yang Kritis, namun minimal 1 parameter masuk **Waspada** $\rightarrow$ Status = `Waspada`.

  * Jika seluruh parameter masuk **Optimal** $\rightarrow$ Status = `Optimal`.

## 3. Arsitektur Sistem & Alur Integrasi

Gunakan pembagian tanggung jawab database agar tidak tumpang tindih:

* **PostgreSQL:** Menyimpan *historical log* per 1 jam (`sensor_logs`) dan arsip prediksi (`ml_predictions`) sebagai sumber data *training* dan *inference*.

* **Firebase (RTDB / Firestore):** Menyimpan *live state* sensor, perintah kontrol ON/OFF dari Next.js ke ESP32, serta node `latest_prediction` yang langsung dibaca oleh frontend Next.js secara *real-time*.

### Alur Kerja Terjadwal (*Scheduled Worker*)

1. **Menit `:00`:** Data rata-rata (atau median) pembacaan sensor 2–5 menit terakhir disimpan sebagai 1 baris ke tabel `sensor_logs` (PostgreSQL).

2. **Menit `:01`:** Worker Python (`APScheduler` / Cron) menarik minimal **24 baris histori terakhir** melalui `DataAdapter`.

3. **Proses ML:** Menghitung fitur *lag*, *delta*, dan waktu siklik $\rightarrow$ memprediksi nilai sensor untuk $t+1$ $\rightarrow$ mengevaluasi status kualitas air via *Rule Engine*.

4. **Penyimpanan Ganda:**

   * Simpan arsip hasil ke tabel `ml_predictions` (PostgreSQL).

   * Timpa (*overwrite*) node `latest_prediction` di Firebase agar tampilan Web Next.js langsung terbarui.

5. **REST API Opsional (FastAPI):** Sediakan endpoint ringan (`POST /predict`, `GET /health`, `POST /retrain`) untuk pengujian manual, integrasi alternatif, dan demo presentasi/sidang.

## 4. Kontrak Data & Skema Database (PostgreSQL)

### A. Tabel `sensor_logs` (PostgreSQL / Header CSV Dummy)

| Kolom | Tipe Data (PostgreSQL) | Wajib | Keterangan |
| ----- | ----- | ----- | ----- |
| `id` | `SERIAL` (PK) | Ya (PostgreSQL) | ID unik baris |
| `recorded_at` | `TIMESTAMPTZ` | Ya | Waktu pencatatan per jam (ISO-8601, zona waktu WIB/+07:00) |
| `do_level` | `DOUBLE PRECISION` | Ya | Dissolved Oxygen (mg/L) |
| `ph_level` | `DOUBLE PRECISION` | Ya | Nilai pH (0–14) |
| `temperature` | `DOUBLE PRECISION` | Ya | Suhu air ($^\circ\text{C}$) |
| `aerator_status` | `BOOLEAN` | **Opsional** | `false` = OFF, `true` = ON. Kode ML harus tetap berjalan mulus jika kolom ini `NULL` atau tidak ada. |

### B. Tabel `ml_predictions` (PostgreSQL)

| Kolom | Tipe Data (PostgreSQL) | Keterangan |
| ----- | ----- | ----- |
| `id` | `SERIAL` (PK) | ID unik prediksi |
| `predicted_at` | `TIMESTAMPTZ` | Waktu eksekusi model |
| `target_time` | `TIMESTAMPTZ` | Waktu yang diprediksi (`predicted_at + 1 jam`) |
| `pred_do` | `DOUBLE PRECISION` | Prediksi DO 1 jam ke depan |
| `pred_ph` | `DOUBLE PRECISION` | Prediksi pH 1 jam ke depan |
| `pred_temp` | `DOUBLE PRECISION` | Prediksi Suhu 1 jam ke depan |
| `water_quality` | `VARCHAR(20)` | `Optimal`, `Waspada`, atau `Kritis` |
| `alerts` | `JSONB` | Daftar pesan peringatan parameter |

### C. Payload JSON `latest_prediction` (Firebase & Response FastAPI)

```json
{
  "predicted_at": "2026-12-11T14:01:00+07:00",
  "target_time": "2026-12-11T15:00:00+07:00",
  "predictions": {
    "do_level": 4.65,
    "ph_level": 7.35,
    "temperature": 28.4
  },
  "water_quality": "Waspada",
  "alerts": [
    "DO diprediksi turun ke zona Waspada (4.65 mg/L)"
  ],
  "model_version": "v1.0-dummy"
}
```

## 5. Spesifikasi Data Dummy (Fase 1)

Buat skrip `scripts/generate_dummy_data.py` untuk menghasilkan **30 hari data per jam (720 baris)** yang meniru perilaku biologis kolam asli (bukan angka acak murni):

* **Siklus Harian 24 Jam (Diurnal):** Gunakan fungsi gelombang sinus sehingga suhu, DO, dan pH naik perlahan mulai pagi menuju puncak sore (14.00–16.00 WIB), lalu turun ke titik terendah pada dini hari (03.00–05.00 WIB).

* **Korelasi & Noise:** Tambahkan *Gaussian noise* realistis untuk meniru fluktuasi sensor lapangan.

* **Skenario Cuaca / Anomali:** Sisipkan beberapa periode penurunan DO dan suhu yang lebih tajam (mensimulasikan cuaca mendung/hujan) agar evaluasi *Rule Engine* mencakup kasus `Optimal`, `Waspada`, dan `Kritis`.

* **Efek Aerator:** Sertakan kolom `aerator_status` (`true`/`false`) yang secara logis memberi tambahan kenaikan DO ketika bernilai `true`.

## 6. Feature Engineering & Evaluasi Model

### Fitur yang Wajib Dibentuk (`src/features.py`)

1. **Lag Features:** Nilai sensor pada $t-1, t-2, t-3$ jam sebelumnya. Tambahkan $t-24$ (jam yang sama kemarin) jika panjang histori mencukupi ($\ge 25$ baris).

2. **Laju Perubahan (*Delta*):** $\Delta x_t = x_t - x_{t-1}$ untuk masing-masing DO, pH, dan Suhu.

3. **Rolling Statistics:** *Rolling mean* 3 jam terakhir untuk meredam *noise* sesaat.

4. **Cyclical Time Encoding:**

   * $\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right)$

   * $\text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$

5. **Fitur Eksogen Opsional:** `aerator_status` pada waktu $t$ (dikonversi ke `0`/`1`, jika tersedia).

### Validasi & Metrik (`src/train.py`)

* **Chronological Split (Wajib):** Pisahkan data secara berurutan berdasarkan waktu (misal 80% awal untuk *train*, 20% terakhir untuk *test*). **Dilarang menggunakan `random split`** untuk mencegah *data leakage*.

* **Metrik Regresi:** Laporkan **MAE**, **RMSE**, dan $R^2$ untuk masing-masing sensor (DO, pH, Suhu), serta bandingkan terhadap *Naive Persistence Baseline*.

* **Metrik Kualitas Air:** Evaluasi akurasi klasifikasi status akhir hasil *Rule Engine* (khususnya **Recall** untuk kondisi `Kritis`).

## 7. Strategi Transisi ke Data Real-Time (Cold-Start Plan)

1. **Hari 1–6 (Pengumpulan Data Asli):** Jalankan alat untuk merekam `sensor_logs` ke PostgreSQL. Jangan langsung melatih ulang model di hari pertama (24 baris terlalu sedikit). Gunakan model awal atau *fallback* aturan statis.

2. **Hari ke-7+ (**$\ge 168$ **baris):** Jalankan `src/train.py` dengan mode `DATA_SOURCE=postgres` untuk melatih ulang model menggunakan data kolam asli dan perbarui artefak model (`.joblib`).

3. **Fail-Safe Hardware:** Di sisi mikrokontroler (ESP32), tetap sediakan logika darurat *hard-coded* jika koneksi terputus atau pembacaan sensor menyentuh batas kritis langsung.

## 8. Struktur Direktori yang Disarankan

```text
swam-aerator-ml/
├── config/
│   ├── settings.py             # Konfigurasi env (DATA_SOURCE=csv|postgres, DATABASE_URL, Firebase)
│   └── thresholds.json         # Ambang batas Optimal/Waspada/Kritis
├── data/
│   └── dummy_sensor_logs.csv   # Dihasilkan oleh script generator
├── models/
│   ├── do_model.joblib
│   ├── ph_model.joblib
│   └── temp_model.joblib
├── scripts/
│   ├── init_db.sql             # Skrip DDL pembuatan tabel sensor_logs & ml_predictions (PostgreSQL)
│   └── generate_dummy_data.py  # Generator 720 baris data kolam sintetis
├── src/
│   ├── adapters/
│   │   ├── base.py             # Interface DataAdapter
│   │   ├── csv_adapter.py      # Implementasi Fase 1 (CSV Dummy)
│   │   ├── postgres_adapter.py # Implementasi Fase 2 (PostgreSQL via SQLAlchemy + psycopg2-binary)
│   │   └── firebase_sync.py    # Push latest_prediction ke Firebase (siap pakai via env)
│   ├── features.py             # Preprocessing, lag, delta, cyclical time
│   ├── rules.py                # Rule Engine penilaian kualitas air
│   ├── train.py                # Training, chronological split, evaluasi & save model
│   ├── predict.py              # Pipeline inference 1-step-ahead
│   ├── worker.py               # Scheduler per 1 jam (APScheduler)
│   └── api.py                  # FastAPI endpoints (/predict, /health, /retrain)
├── .env.example
├── requirements.txt
└── README.md
```

## 9. Instruksi Eksekusi untuk Claude

Saat membangun proyek ini berdasarkan spesifikasi di atas, ikuti urutan implementasi berikut:

1. Buat struktur folder, `requirements.txt` (sertakan `SQLAlchemy` dan `psycopg2-binary`), `.env.example`, `scripts/init_db.sql` (DDL PostgreSQL), dan `config/thresholds.json`.

2. Bangun `scripts/generate_dummy_data.py` dan pastikan data yang dihasilkan memiliki pola diurnal realistis untuk DO, pH, dan Suhu.

3. Bangun `src/adapters/` dengan pola *Strategy/Adapter* sehingga pergantian antara `csv` dan `postgres` cukup lewat variabel lingkungan `DATA_SOURCE` di `.env`. Buat `firebase_sync.py` bersifat opsional (aktif hanya jika kredensial Firebase diisi).

4. Implementasikan `src/features.py` (pastikan menangani kondisi `aerator_status` ada maupun tidak ada) dan `src/rules.py`.

5. Implementasikan `src/train.py` menggunakan **XGBoost** (dan perbandingan dengan *Naive Baseline* + *Random Forest*), simpan model ke folder `models/`, dan cetak laporan evaluasi MAE/RMSE/$R^2$.

6. Implementasikan `src/predict.py`, `src/worker.py`, dan `src/api.py` (FastAPI) lengkap dengan validasi input (Pydantic).

7. Sertakan `README.md` singkat berisi perintah terminal untuk menjalankan generator data, inisialisasi database PostgreSQL, training, prediksi lokal, dan server FastAPI.