# Subsistem Machine Learning — IoT Swam Aerator 2.0

Subsistem Machine Learning mandiri (*decoupled*) untuk memprediksi kualitas air kolam budidaya air tawar **1 jam ke depan ($t+1$)** pada proyek **IoT Swam Aerator 2.0**.

Arsitektur dipisah menjadi dua tahap:
1. **Regresi 1-Step-Ahead (`src/train.py`, `src/predict.py`)**: 3 model terpisah untuk `do_level`, `ph_level`, dan `temperature` menggunakan fitur *lag* ($t-1, t-2, t-3, t-24$), *delta*, *rolling mean* 3 jam, waktu siklik, dan `aerator_status` (opsional).
2. **Rule Engine Berbasis Tabel (`src/rules.py`, `config/thresholds.json`)**: menerjemahkan prediksi angka menjadi status `Optimal`, `Waspada`, atau `Kritis` serta pesan peringatan Bahasa Indonesia dengan batas kontinu tanpa celah.

Pergantian sumber data antara **Fase 1 (`csv`)** dan **Fase 2 (`postgres`)** diatur melalui variabel lingkungan `DATA_SOURCE` tanpa mengubah kode inti. Repo ML ini **hanya membaca** tabel `sensor_logs` (penulisan `sensor_logs` dilakukan oleh sistem ingestion terpisah) dan menulis hasil prediksi ke `ml_predictions` serta node Firebase RTDB `devices/{device_id}/prediction` (default `devices/swarm01/prediction`, opsional).

---

## Struktur Direktori

```text
swam-aerator-ml/
├── config/
│   ├── settings.py                 # Konfigurasi env & konstanta domain
│   └── thresholds.json             # Tabel ambang batas Optimal/Waspada/Kritis
├── data/
│   └── dummy_sensor_logs.csv       # 720 baris dummy (dihasilkan generator)
├── docs/
│   └── spesifikasi_teknis_ml_iot_swam_aerator_2_0.md
├── models/
│   ├── do_model.joblib             # Bundle model + feature_columns + metadata
│   ├── ph_model.joblib
│   ├── temp_model.joblib
│   └── metrics.json                # Laporan evaluasi lengkap
├── scripts/
│   ├── init_db.sql                 # DDL PostgreSQL (sensor_samples, sensor_logs, ml_predictions)
│   ├── migrate_add_sensor_samples.sql # Migrasi non-destruktif tambah tabel sensor_samples
│   ├── generate_dummy_data.py      # Generator 720 baris data realistis (seed=42)
│   ├── verify_dummy_data.py        # Verifikasi distribusi status, anomali, efek aerator
│   └── seed_postgres_from_csv.py   # Memuat CSV dummy ke PostgreSQL untuk uji coba
├── src/
│   ├── adapters/
│   │   ├── base.py                 # Interface DataAdapter
│   │   ├── csv_adapter.py          # Fase 1: baca CSV, arsip prediksi CSV
│   │   ├── postgres_adapter.py     # Fase 2: baca sensor_logs, upsert ml_predictions
│   │   ├── firebase_sync.py        # Opsional: tulis payload datar (set) ke devices/{device_id}/prediction di Firebase RTDB
│   │   └── db_schema.py            # Definisi tabel SQLAlchemy Core
│   ├── features.py                 # Validasi rentang, reindex, ffill<=2j, fitur tanpa leakage
│   ├── rules.py                    # Rule Engine berbasis tabel thresholds.json
│   ├── model_store.py              # Bundle .joblib atomik & PersistenceRegressor
│   ├── train.py                    # Split 80/20, TimeSeriesSplit (train only), evaluasi
│   ├── predict.py                  # Pipeline inference & fallback-persistence
│   ├── ingest.py                   # Ingestion read-only Firebase -> sensor_samples -> sensor_logs
│   ├── worker.py                   # Scheduler APScheduler tiap jam menit :01 + retry 3x2m
│   └── api.py                      # FastAPI (/predict, /health, /retrain)
├── tests/
├── docker-compose.yml              # PostgreSQL 16 + auto init_db.sql
├── pytest.ini
├── requirements.txt
└── .env.example
```

---

## Prasyarat & Instalasi

Gunakan **Python 3.11**.

```powershell
# Di dalam folder swam-aerator-ml/
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Di Linux/macOS, aktifkan dengan `source .venv/bin/activate` dan salin `.env.example` dengan `cp .env.example .env`.

---

## Perintah Terminal Utama

### 1. Data Dummy (Fase 1)

```powershell
python scripts/generate_dummy_data.py
python scripts/verify_dummy_data.py
```

`verify_dummy_data.py` mengembalikan exit code non-zero (`1`) jika ada kriteria yang tidak terpenuhi.

### 2. Inisialisasi & Seed PostgreSQL (Fase 2 / Uji Integrasi)

Opsi A — menggunakan Docker Compose (otomatis menjalankan `scripts/init_db.sql` saat pertama kali dibuat):

```powershell
docker compose up -d
```

Opsi B — menggunakan `psql` ke instance PostgreSQL yang sudah ada:

```powershell
psql "postgresql://postgres:postgres@127.0.0.1:55433/swam_aerator" -f scripts/init_db.sql
```

Muat CSV dummy ke `sensor_logs` (idempoten):

```powershell
python scripts/seed_postgres_from_csv.py
```

Untuk beralih ke PostgreSQL, ubah `.env`: `DATA_SOURCE=postgres` dan sesuaikan `DATABASE_URL`.

### 3. Training & Evaluasi Model

```powershell
python -m src.train
```

Menyimpan `models/do_model.joblib`, `models/ph_model.joblib`, `models/temp_model.joblib` (masing-masing berupa bundle `model`, `feature_columns`, `model_version`, `trained_at`, `data_source`, `metrics`) dan `models/metrics.json`.

### 4. Prediksi Lokal (CLI)

```powershell
python -m src.predict
# atau sekaligus simpan ke arsip DB/CSV & Firebase (jika aktif):
python -m src.predict --save
```

### 5. Scheduled Worker (Menit `:01` WIB)

```powershell
# Jalan terus-menerus (terjadwal tiap jam menit :01 Asia/Jakarta)
python -m src.worker

# Uji satu siklus sekarang lalu keluar
python -m src.worker --once
```

### 6. Server REST API (FastAPI)

```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Contoh pengujian endpoint:

```powershell
# Health check
curl http://localhost:8000/health

# Prediksi dari DataAdapter (body kosong)
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{}"

# Retrain di background (butuh header X-API-Key sesuai RETRAIN_API_KEY di .env)
curl -X POST http://localhost:8000/retrain -H "X-API-Key: ganti-dengan-kunci-rahasia"
```

### 7. Menjalankan Tes (`pytest`)

```powershell
# Tes unit & API (tes @pytest.mark.postgres di-skip otomatis bila TEST_DATABASE_URL kosong)
pytest -v

# Tes integrasi PostgreSQL asli (pastikan PostgreSQL aktif, mis. via docker compose up -d)
$env:TEST_DATABASE_URL="postgresql+psycopg2://postgres:postgres@127.0.0.1:55433/swam_aerator"
pytest -m postgres -v
```

*(Catatan: jika `TEST_DATABASE_URL` diisi tetapi PostgreSQL tidak bisa dihubungi, tes integrasi akan **gagal/error**, bukan di-skip.)*

---

## Ingestion Firebase -> PostgreSQL & Jadwal

Modul [`src/ingest.py`](src/ingest.py) mengambil data sensor dari Firebase RTDB secara **read-only** (hanya membaca `devices/{FIREBASE_DEVICE_ID}/latest` dan `status`, tidak pernah menulis ke `latest`/`history`/`control`/`status`), lalu mengagregasikannya per jam sebelum dipakai oleh worker prediksi:

```text
Firebase RTDB (latest + status, read-only)
  └─▶ sample_once() [tiap 5 menit] ─▶ sensor_samples (ON CONFLICT DO NOTHING)
        └─▶ aggregate_hour() [:00:30, median per jam] ─▶ sensor_logs (ON CONFLICT DO UPDATE)
              └─▶ worker.py [:01] ─▶ ml_predictions (upsert) + devices/{device_id}/prediction (set)
```

### Migrasi Database yang Sudah Berjalan

Jika container PostgreSQL sudah dibuat sebelum `sensor_samples` ditambahkan, jalankan migrasi tanpa menghapus volume:

```powershell
psql "postgresql://postgres:postgres@127.0.0.1:55433/swam_aerator" -f scripts/migrate_add_sensor_samples.sql
# atau langsung ke container Docker (PowerShell tidak mendukung operator <):
Get-Content scripts/migrate_add_sensor_samples.sql | docker compose exec -T postgres psql -U postgres -d swam_aerator
```

### Perintah CLI Ingestion

Wajib mengisi `DATABASE_URL`, `FIREBASE_DB_URL`, dan `FIREBASE_CREDENTIALS_PATH` di `.env` (jika belum lengkap, CLI keluar dengan pesan jelas tanpa crash):

```powershell
# Ambil 1 sampel dari Firebase -> sensor_samples
python -m src.ingest --sample-once

# Agregasi median jam berjalan (:00) -> sensor_logs
python -m src.ingest --aggregate-now

# Agregasi ulang N jam terakhir (mis. 24 jam)
python -m src.ingest --backfill-hours 24

# Jalankan scheduler ingestion terus-menerus (APScheduler, Asia/Jakarta)
python -m src.ingest --run
```

### Tabel Jadwal (Timezone `Asia/Jakarta`)

| Tugas | Modul | Jadwal | Kebijakan Penulisan & Ketahanan Error |
|---|---|---|---|
| **Sampling sensor** | `src/ingest.py` (`--run`) | Setiap `SAMPLE_INTERVAL_MIN` menit (default **5 menit**) | `INSERT ... ON CONFLICT (sampled_at) DO NOTHING`; kegagalan Firebase/DB di-log tanpa mematikan scheduler. |
| **Agregasi per jam** | `src/ingest.py` (`--run`) | Setiap jam pada **`:00:30`** | Median `(hour_end - 1j, hour_end]`, `UPSERT` ke `sensor_logs` jika sampel $\ge$ `MIN_SAMPLES_PER_HOUR` (default **6**). |
| **Prediksi & sync** | `src/worker.py` | Setiap jam pada **`:01`** (retry **3×2 menit**) | `ml_predictions` di-`upsert` per `target_time` (arsip tetap utuh); Firebase `devices/{device_id}/prediction` ditimpa dengan `set()`. |

### Asumsi Ingestion & Payload Prediksi

* **Validasi sampel (`sample_once`)**: `ts` (epoch ms) harus `> 0` dan tidak sama dengan `sampled_at` terakhir; nilai `do`, `ph`, `temp` harus numerik dalam rentang fisik (`DO 0–20`, `pH 0–14`, `suhu 0–50`). Sampel dengan `do == 0` **dan** `ph == 0` sekaligus ditolak (`WARNING`, tidak disimpan) karena menandakan sensor belum terhubung, sedangkan bila hanya salah satu bernilai `0` sampel tetap diterima. Nilai `DO == 20.0` tetap diterima namun dicatat sebagai `WARNING`.
* **Agregasi median tahan outlier**: memakai `statistics.median` pada jendela `(hour_end - 1 jam, hour_end]` dan modus untuk `aerator_status` (boleh `NULL`). Jika jumlah sampel `< MIN_SAMPLES_PER_HOUR`, jam tersebut dilewati (`WARNING`) dan tidak menulis baris ke `sensor_logs`.
* **Kedaluwarsa di Web Next.js**: payload di `devices/{device_id}/prediction` selalu menyertakan `ts` (epoch ms saat prediksi dibuat) agar frontend Next.js dapat menandai prediksi sebagai kedaluwarsa jika usianya `> 2 jam`.

---

## Hasil Evaluasi Training (Data Dummy Fase 1)

Hasil berikut berasal langsung dari eksekusi `python -m src.train` (`models/metrics.json`, versi `v1.0-dummy-202612111537`, `DATA_SOURCE=csv`, 720 baris -> 695 sampel *supervised* setelah lag $t-24$, split kronologis **556 train / 139 test**).

Pemilihan model & hyperparameter dilakukan dengan **5-fold `TimeSeriesSplit` pada data train saja** (kriteria: rata-rata CV MAE terendah). Test set (`2026-11-25T04:00+07:00` s/d `2026-11-30T22:00+07:00`) tidak digunakan untuk memilih model.

### Metrik Regresi per Sensor

| Target | Model | CV MAE (Train) | Test MAE | Test RMSE | Test $R^2$ | Status |
|---|---|---:|---:|---:|---:|---|
| `do_level` | `ridge` (`alpha=1.0`) | **0.1351** | **0.1445** | **0.1827** | **0.9835** | **Terpilih** |
| `do_level` | `xgboost` (`d=5, lr=0.03, n=150`) | 0.1603 | 0.1501 | 0.1946 | 0.9813 | — |
| `do_level` | `random_forest` (`d=None, leaf=1`) | 0.1661 | 0.1494 | 0.1905 | 0.9820 | — |
| `do_level` | `naive_persistence` | 0.3002 | 0.3355 | 0.4265 | 0.9100 | Baseline |
| `do_level` | `seasonal_naive` ($t-24\text{j}$) | 0.3562 | 0.5591 | 0.8545 | 0.6388 | Baseline |
| `ph_level` | `ridge` (`alpha=10.0`) | **0.0451** | **0.0446** | **0.0575** | **0.9820** | **Terpilih** |
| `ph_level` | `random_forest` (`d=8, leaf=1`) | 0.0512 | 0.0480 | 0.0665 | 0.9759 | — |
| `ph_level` | `xgboost` (`d=5, lr=0.1, n=150`) | 0.0556 | 0.0462 | 0.0638 | 0.9778 | — |
| `ph_level` | `naive_persistence` | 0.0812 | 0.1000 | 0.1297 | 0.9084 | Baseline |
| `ph_level` | `seasonal_naive` ($t-24\text{j}$) | 0.1123 | 0.1971 | 0.3340 | 0.3924 | Baseline |
| `temperature` | `ridge` (`alpha=0.1`) | **0.1638** | 0.1831 | **0.2499** | **0.9867** | **Terpilih** |
| `temperature` | `random_forest` (`d=None, leaf=1`) | 0.2182 | 0.2012 | 0.2967 | 0.9813 | — |
| `temperature` | `xgboost` (`d=4, lr=0.03, n=400`) | 0.2403 | **0.1739** | 0.2527 | 0.9864 | — |
| `temperature` | `naive_persistence` | 0.3575 | 0.4761 | 0.6285 | 0.9161 | Baseline |
| `temperature` | `seasonal_naive` ($t-24\text{j}$) | 0.6117 | 1.0572 | 1.8549 | 0.2690 | Baseline |

### Evaluasi Status Kualitas Air (Test Set = 139 baris: 100 Optimal, 30 Waspada, 9 Kritis)

| Model | Akurasi | Recall `Kritis` | Recall `Waspada` |
|---|---:|---:|---:|
| **Model terpilih (`ridge`)** | **0.950** | **1.000 (9/9)** | **0.833 (25/30)** |
| `xgboost` | 0.942 | 1.000 (9/9) | 0.800 (24/30) |
| `random_forest` | 0.942 | 1.000 (9/9) | 0.800 (24/30) |
| `naive_persistence` | 0.827 | 0.778 (7/9) | 0.600 (18/30) |
| `seasonal_naive` (jam sama kemarin) | 0.748 | 0.000 (0/9) | 0.433 (13/30) |

Confusion matrix model terpilih (baris = aktual dari rule engine pada nilai $t+1$, kolom = prediksi):

| Aktual \ Prediksi | Optimal | Waspada | Kritis |
|---|---:|---:|---:|
| **Optimal** | 98 | 2 | 0 |
| **Waspada** | 5 | 25 | 0 |
| **Kritis** | 0 | 0 | 9 |

**Catatan Keterbatasan & Transparansi:**
* **XGBoost tidak menang pada data dummy ini**: Pada CV train di ketiga sensor, `Ridge` mengungguli `XGBoost` dan `RandomForest` karena data sintetis Fase 1 dibangkitkan oleh proses linear AR + gelombang sinus diurnal. Pada `temperature`, `XGBoost` memang mencatat Test MAE sedikit lebih rendah (`0.1739` vs `0.1831`), namun tetap tidak dipilih karena seleksi wajib berbasis CV train agar bebas *test-set leakage*. Pada data kolam nyata yang lebih non-linear (Fase 2), `TimeSeriesSplit` dapat secara otomatis memilih `XGBoost` atau `RandomForest` bila lebih baik.
* **Sampel `Kritis` di test set terbatas**: Hanya terdapat **9 baris `Kritis`** (dari 2 episode cuaca) pada 20% data terakhir. Karena ukuran sampel kecil, `Recall Kritis = 1.000` (9/9) tidak boleh langsung digeneralisasi ke kondisi lapangan; evaluasi ulang wajib dilakukan setelah data sensor asli terkumpul $\ge 7$ hari.
* Ketiga model ML (termasuk model terpilih) mengalahkan baseline `Naive Persistence` maupun `Seasonal Naive` (jam yang sama kemarin, $t-24\text{j}$) pada metrik regresi maupun klasifikasi status. `Seasonal Naive` mencatat `Recall Kritis = 0.000` karena episode anomali cuaca akut tidak berulang persis pada jam yang sama sehari sebelumnya.

---

## Asumsi

1. **Kesegaran data (`ENFORCE_FRESHNESS`)**: Jika variabel env `ENFORCE_FRESHNESS` dikosongkan, nilainya otomatis `false` saat `DATA_SOURCE=csv` (agar data dummy bertanggal lampau tetap bisa diprediksi oleh CLI/API/worker) dan otomatis `true` saat `DATA_SOURCE=postgres` (menolak prediksi model & jatuh ke `fallback-persistence` bila baris terakhir > `MAX_DATA_AGE_HOURS` = 2 jam).
2. **`POST /predict` dengan atau tanpa body**: Bila `history` dikirim dalam request body dan tidak kosong, API mewajibkan minimal **25 baris** (HTTP 422 jika `1..24` baris). Bila body kosong atau `history` kosong/`null`, API mengambil hingga 48 baris terakhir melalui `DataAdapter` (dan bila histori adapter < 25 baris, `Predictor` tetap merespons menggunakan `fallback-persistence`).
3. **Kolom opsional `aerator_status`**: Pada training, `aerator_status` dipakai sebagai fitur hanya jika cakupan nilai non-NULL $\ge 50\%$ (`AERATOR_MIN_COVERAGE = 0.5`). Saat inference, jika model tersimpan membutuhkan `aerator_status` namun input tidak memilikinya atau bernilai `NULL`, kolom diisi `0` (`OFF`) dan dicatat ke log tanpa error.
4. **Refit model final**: Evaluasi performa menggunakan split kronologis 80/20 dan `TimeSeriesSplit` hanya pada 80% train. Setelah skor test dilaporkan ke `metrics.json`, algoritma pemenang di-refit pada 100% data (`train + test`) untuk menghasilkan `.joblib` produksi.
5. **Arsip prediksi mode CSV**: Saat `DATA_SOURCE=csv`, prediksi dari `worker` atau `predict.py --save` di-upsert (berdasarkan `target_time`) secara atomik ke `data/ml_predictions.csv` sebagai pengganti tabel `ml_predictions`.
6. **Portabilitas `init_db.sql`**: Baris awal `scripts/init_db.sql` menggunakan `SET TIME ZONE INTERVAL '+07:00';` (bukan nama IANA `'Asia/Jakarta'`) agar tetap berhasil pada instalasi PostgreSQL minimal yang tidak menyertakan paket tzdata eksternal.
7. **Kepemilikan data**: Pipeline prediksi (`src/predict.py` & `src/worker.py`) hanya membaca `sensor_logs`; pengisian `sensor_logs` dapat dilakukan oleh modul ingestion [`src/ingest.py`](src/ingest.py) (dari Firebase `latest` & `status` secara read-only) maupun sistem ingestion ESP32 terpisah.
8. **Sinkronisasi Firebase RTDB**: Jika `FIREBASE_DB_URL` dan `FIREBASE_CREDENTIALS_PATH` aktif, worker menulis payload datar (`do_next`, `ph_next`, `temp_next`, `horizon_min=60`, `model`, `ts`, `target_ts`, `water_quality`, `alerts`, `predicted_at`, `target_time`) menimpa node dengan `set()` (bukan `push()`) pada `FIREBASE_PREDICTION_PATH` (default `devices/{device_id}/prediction`) dengan `FIREBASE_DEVICE_ID` (default `swarm01`). Semua error Firebase ditangkap & di-log agar tidak mengganggu penyimpanan ke PostgreSQL.
9. **Mode demo geser waktu (`DEMO_SHIFT_TO_NOW`, hanya `DATA_SOURCE=csv`)**: Default `false`. Jika `DEMO_SHIFT_TO_NOW=true` saat `DATA_SOURCE=csv`, `CSVAdapter` menggeser seluruh timestamp data dummy di memori (tanpa menulis perubahan apa pun ke `data/dummy_sensor_logs.csv`) sehingga baris terakhir jatuh tepat pada jam bulat terakhir waktu sekarang (`Asia/Jakarta`) dengan jarak antar baris tetap 1 jam, serta mencatat `WARNING` `"Mode demo: timestamp data digeser ke waktu sekarang"`. Dengan demikian pada `python -m src.predict --save` maupun `python -m src.worker`, `target_time` jatuh pada jam bulat berikutnya dan `ts`/`target_ts` di payload Firebase bernilai waktu terkini yang wajar. **Mode demo ini murni untuk demonstrasi antarmuka/alur menggunakan data dummy sintetis, bukan data nyata dari kolam.**
10. **Penolakan pembacaan sensor belum terhubung (`DO == 0` dan `pH == 0` sekaligus)**: Pada `src/ingest.py` (`sample_once`), sampel ditolak (`WARNING`, tidak disimpan ke `sensor_samples`) jika `do_level == 0` **dan** `ph_level == 0` secara bersamaan karena mengindikasikan sensor belum terhubung. Rentang valid parameter lain tidak berubah (`DO 0–20`, `pH 0–14`, `suhu 0–50`), sehingga pembacaan dengan hanya salah satu bernilai `0` tetap disimpan.

---

## Status Verifikasi

* **Suite tes (Python 3.11.9):** `108 passed, 9 skipped` pada `pytest -v` tanpa `TEST_DATABASE_URL` (seluruh unit/API, unit test mode demo `DEMO_SHIFT_TO_NOW`, Firebase unit test, dan ingestion unit test lulus). `9` tes `@pytest.mark.postgres` (`tests/test_postgres_integration.py`) di-skip pada run tanpa DB; dari `9` tes tersebut, `7` tes awal sebelumnya sudah lulus di `postgres:16` Docker, sedangkan `2` tes baru untuk `sensor_samples` & migrasi SQL belum dijalankan terhadap container `postgres:16` asli pada sesi ini.
* **Catatan penting:** Seluruh metrik evaluasi training pada bagian sebelumnya (`models/metrics.json`) berasal **hanya dari data dummy sintetis** sehingga **bukan klaim performa di kolam nyata**; evaluasi ulang wajib dilakukan setelah data sensor asli terkumpul. Selain itu, opsi **`DEMO_SHIFT_TO_NOW=true` (khusus `DATA_SOURCE=csv`) hanya untuk demonstrasi** (menggeser timestamp data dummy ke waktu sekarang di memori agar `target_time` dan `ts`/`target_ts` Firebase tampak segar di dashboard), **bukan data sensor nyata**.

| Komponen / Pengujian | Status | Catatan Jujur |
|---|---|---|
| **Data dummy (`generate_dummy_data.py` & `verify_dummy_data.py`)** | **Terverifikasi** | 720 baris (`Optimal` 549, `Waspada` 150, `Kritis` 21); 20% terakhir memiliki 9 `Kritis` & 32 `Waspada`; aturan kausal `aerator_status` & efek positif terverifikasi (observasional + kontrafaktual); exit code `1` teruji pada CSV yang gagal. |
| **Rule engine, Features, Predict, Worker, API, Demo Shift, Ingestion unit (`pytest -v`)** | **Terverifikasi (lokal & SQLite/mock)** | `108 passed, 9 skipped` tanpa `TEST_DATABASE_URL`, mencakup `test_adapters.py` (`16` tes: CSV, SQLite in-memory, serta `DEMO_SHIFT_TO_NOW` dengan waktu di-mock untuk `CSVAdapter`, `worker`, dan `predict.py --save` + Firebase tanpa mengubah `data/dummy_sensor_logs.csv`) dan `test_ingest.py` (`24` unit test: pemetaan field, `DO == 20.0` warning, penolakan `DO == 0` & `pH == 0` sekaligus dengan warning sementara salah satu `0` tetap diterima, penolakan rentang/`ts=0`/duplikat, median tahan outlier, minimum sampel per jam, agregasi idempoten, jadwal APScheduler, dan validasi env). **Mode demo hanya untuk demonstrasi dengan data sintetis, bukan data nyata.** Uji live `uvicorn src.api:app` sebelumnya juga lulus pada `GET /health` (200), `POST /predict` (200), dan `POST /retrain` tanpa key (401). |
| **PostgreSQL asli & `docker-compose.yml` (`@pytest.mark.postgres`)** | **Sebagian terverifikasi (`postgres:16` Docker)** | `7/7` tes integrasi sebelumnya (`ml_predictions`, `sensor_logs`, `seed_postgres_from_csv.py`, `TIMESTAMPTZ`, `JSONB`) lulus di `postgres:16` Docker (`docker compose up -d`, container healthy, `127.0.0.1:55433`). **`2` tes integrasi PostgreSQL baru** untuk `src/ingest.py` (`sensor_samples`) dan `migrate_add_sensor_samples.sql` belum dijalankan ke container `postgres:16` asli karena `TEST_DATABASE_URL` tidak diset pada sesi ini. |
| **Firebase Realtime Database (`firebase_sync.py` & `src/ingest.py`)** | **Terverifikasi ke instance asli (project `swarm-aerator`, RTDB `asia-southeast1`)** | `python -m src.predict --save` berhasil menulis `devices/swarm01/prediction`, dan `python -m src.ingest --sample-once` berhasil membaca `latest`/`status` lalu menyimpan 1 baris ke `sensor_samples` di `postgres:16` Docker (pemetaan field, `DO=20` warning, dan kolom `raw` terverifikasi), melengkapi unit test mock (`tests/test_firebase_sync.py`, `tests/test_ingest.py`, `tests/test_adapters.py`). **Catatan jujur:** data `latest` saat ini statis/dummy dari frontend sehingga agregasi per jam (minimal 6 sampel) dan `--run` jangka panjang **BELUM diuji pada data asli**. |

### Troubleshooting

* **Bentrok port `5432` dengan PostgreSQL lokal:** `docker-compose.yml` sengaja memetakan port host **`55433`** ke port kontainer `5432` (`"55433:5432"`) agar tidak bentrok dengan service PostgreSQL lokal Windows/macOS/Linux yang umumnya sudah memakai port default `5432`. Jika `55433` juga sudah terpakai di mesin Anda, ubah sisi kiri mapping di `docker-compose.yml` (mis. `"55434:5432"`) lalu sesuaikan port pada `DATABASE_URL` dan `TEST_DATABASE_URL`.
* **Gunakan `127.0.0.1:55433` (bukan `localhost`):** Semua URL contoh di `.env.example` dan dokumentasi ini memakai `127.0.0.1:55433` untuk menghindari resolusi IPv6 (`::1`) pada Windows yang dapat mengarahkan koneksi ke listener lokal lain atau gagal terhubung ke port Docker IPv4.
* **Docker Desktop di Windows membutuhkan `Virtual Machine Platform` aktif:** Jika `docker compose up -d` atau Docker Desktop gagal start karena backend WSL 2/hypervisor, aktifkan fitur Windows **Virtual Machine Platform** (jalankan `wsl --install` lewat PowerShell Administrator, atau aktifkan melalui *Turn Windows features on or off*), lalu restart Windows sebelum menjalankan Docker Desktop kembali.
* **Gunakan Python 3.11 saja (hindari versi lebih baru seperti Python 3.15):** Pada versi Python yang lebih baru (misalnya 3.15), `pip` tidak menemukan *wheel* siap pakai sehingga mencoba mengompilasi `numpy` dari *source* dan gagal. Buat virtual environment secara eksplisit dengan Python 3.11, misalnya di Windows: `py -3.11 -m venv .venv`.
* **PowerShell tidak mendukung operator `<` untuk `docker compose exec`:** Di Windows PowerShell, perintah seperti `docker compose exec -T postgres psql ... < file.sql` akan gagal karena operator `<` di-reserve oleh PowerShell. Gunakan pipeline: `Get-Content scripts/migrate_add_sensor_samples.sql | docker compose exec -T postgres psql -U postgres -d swam_aerator`.
* **Container PostgreSQL lama tidak menjalankan `init_db.sql` ulang:** `scripts/init_db.sql` di `/docker-entrypoint-initdb.d/` hanya dieksekusi sekali saat volume `pgdata` pertama kali dibuat. Jika container/volume sudah ada sebelumnya, jalankan migrasi manual dengan `scripts/migrate_add_sensor_samples.sql` agar tabel baru (`sensor_samples`) terbentuk tanpa menghapus data.
* **Pastikan Docker Desktop berstatus `Engine running` sebelum `docker compose up -d`:** Jika Docker Desktop baru dibuka atau masih dalam tahap startup/paused, `docker compose up -d` akan gagal terhubung ke daemon/pipe Docker; tunggu hingga indikator status Docker Desktop menunjukkan **Engine running**.
