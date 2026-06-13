# MCS Scoring API

Project ini adalah API `Member Credit Scoring (MCS)` berbasis `XGBoost` yang menghasilkan skor kelayakan kredit pada rentang `300-850`. Input scoring disusun dari lima domain utama penilaian anggota, lalu model mengubah kombinasi sinyal tersebut menjadi probabilitas kelayakan dan skor akhir yang siap dipakai oleh sistem lain.

## Konsep Scoring

MCS di project ini mengikuti pendekatan `5 domain`:

1. `Character`
   Menilai perilaku dan kedisiplinan anggota dari histori transaksi dan risiko keterlambatan.
   Fitur utamanya:
   `active_transaction_months_12m`, `average_days_past_due_12m`, `average_sync_delay_seconds_12m`, `character_score_rule`

2. `Capacity`
   Menilai kemampuan anggota dalam mengelola kewajiban pinjaman dan aktivitas penarikan dana.
   Fitur utamanya:
   `active_loan_count`, `completed_loan_count`, `cash_withdrawal_total_12m`, `capacity_score_rule`

3. `Capital`
   Menilai kekuatan modal dan kestabilan saldo simpanan anggota.
   Fitur utamanya:
   `average_saving_balance_3m`, `average_saving_balance_6m`, `capital_score_rule`

4. `Conditions`
   Menilai kondisi usaha dan konteks ekonomi anggota berdasarkan sektor usaha dan pekerjaan.
   Fitur utamanya:
   `business_sector_code`, `business_sector_risk_score`, `occupation_code`, `conditions_score_rule`

5. `Collateral`
   Menilai dukungan agunan dan aset yang dapat memperkuat profil risiko anggota.
   Fitur utamanya:
   `collateral_data_available`, `collateral_value`, `asset_data_available`, `asset_coverage_ratio`, `collateral_score_rule`

Secara bisnis, lima domain ini merepresentasikan cara berpikir credit scoring koperasi: apakah anggota disiplin, mampu bayar, punya modal, berada dalam kondisi usaha yang masuk akal, dan memiliki dukungan aset atau agunan.

## Cara Kerja Model

Alur scoring di project ini:

1. Input API diterima sebagai satu profil anggota.
2. Kolom kategori seperti `business_sector_code` dan `occupation_code` diubah menjadi `one-hot encoding`.
3. Fitur diselaraskan dengan struktur fitur saat training.
4. Model `XGBoost` memprediksi probabilitas kelayakan.
5. Probabilitas tersebut dikalibrasi menggunakan `isotonic calibration`.
6. Nilai probabilitas akhir dikonversi menjadi skor `300-850`.

Output API terdiri dari:

- `score`
  Skor akhir MCS dalam bilangan bulat `300-850`.
- `probability`
  Probabilitas kelayakan dalam rentang `0.0-1.0`.
- `eligible`
  Status biner sederhana. Saat ini `true` jika `probability >= 0.5`.

## Benchmark Rule-Based

Selain model machine learning, dataset contoh di project ini juga memiliki `mcs_rule_score` sebagai pembanding rule-based. Skor benchmark ini dibentuk dari agregasi lima domain berikut:

```text
Character  = 25%
Capacity   = 25%
Capital    = 20%
Conditions = 15%
Collateral = 15%
```

Rumus benchmark:

```text
mcs_rule_score =
  character_score_rule  * 0.25 +
  capacity_score_rule   * 0.25 +
  capital_score_rule    * 0.20 +
  conditions_score_rule * 0.15 +
  collateral_score_rule * 0.15
```

Skor rule-based ini tidak dipakai sebagai feature training. Nilainya hanya dipakai untuk pembanding performa model.

## Interpretasi Skor

Interpretasi praktis yang bisa dipakai:

- `750-850` (`AA`)
  Sangat Baik. Risiko kredit sangat rendah.
- `680-749` (`A`)
  Baik. Risiko kredit rendah.
- `580-679` (`B`)
  Cukup. Risiko kredit moderat.
- `480-579` (`C`)
  Perlu Perhatian. Risiko kredit cukup tinggi.
- `300-479` (`D`)
  Buruk. Risiko kredit tinggi.

Rentang ini adalah panduan operasional. Kebijakan final tetap bisa disesuaikan oleh koperasi, misalnya threshold approval, kebutuhan review manual, atau penambahan aturan mitigasi risiko.

## Endpoint API

### `GET /health`

Health check sederhana.

Contoh respons:

```json
{
  "status": "ok"
}
```

### `GET /predict`

Endpoint informasional untuk preview link atau pengecekan manual ringan. Scoring tetap dilakukan lewat `POST /predict`.

Contoh respons:

```json
{
  "message": "Use POST /predict with a JSON body to get a score.",
  "health_endpoint": "/health"
}
```

### `POST /predict`

Menghasilkan skor MCS untuk satu anggota.

Jika `request_id`, `member_id`, dan URL callback tersedia, API akan langsung mengirim `PATCH` callback ke endpoint internal setelah scoring selesai.

Contoh request:

```json
{
  "request_id": "bbec85bb-f6e2-4edf-a97a-9980a0ea0dc2",
  "member_id": "9955c511-6b04-469a-a22f-4460501dd893",
  "active_loan_count": 1,
  "active_transaction_months_12m": 12,
  "asset_coverage_ratio": 1.5,
  "asset_data_available": 1,
  "average_days_past_due_12m": 0,
  "average_saving_balance_3m": 2500000,
  "average_saving_balance_6m": 2200000,
  "average_sync_delay_seconds_12m": 120,
  "business_sector_code": "TRADE",
  "business_sector_risk_score": 0.2,
  "capacity_score_rule": 75,
  "capital_score_rule": 70,
  "cash_withdrawal_total_12m": 5000000,
  "character_score_rule": 80,
  "collateral_data_available": 1,
  "collateral_score_rule": 65,
  "collateral_value": 10000000,
  "completed_loan_count": 2,
  "conditions_score_rule": 72,
  "occupation_code": "TRADER"
}
```

Contoh respons:

```json
{
  "score": 713,
  "probability": 0.75,
  "eligible": true,
  "callback": {
    "sent": true,
    "status_code": 200,
    "response": {
      "status": {
        "code": 200,
        "isSuccess": true
      },
      "message": "success to apply MCS callback"
    }
  }
}
```

Payload callback yang dikirim:

```json
{
  "request_id": "bbec85bb-f6e2-4edf-a97a-9980a0ea0dc2",
  "member_id": "9955c511-6b04-469a-a22f-4460501dd893",
  "mcs_score": 755,
  "mcs_grade": "AA",
  "eligible": true,
  "eligibility_probability": 0.91,
  "model_version": "MCS_XGBOOST_V1",
  "calculation_status": "COMPLETE",
  "explanation": "Riwayat pembayaran baik, simpanan stabil, dan rasio angsuran rendah."
}
```

## Menjalankan Project

## Struktur Project

Struktur API sekarang dipisah per tanggung jawab agar lebih mudah dirawat:

```text
app.py
mcs_api/
  __init__.py
  main.py         # routing FastAPI
  config.py       # environment dan path artifact
  schemas.py      # request/response schema
  scoring.py      # load artifact, preprocessing, scoring logic
  callbacks.py    # pengiriman callback ke backend lain
  utils.py        # helper kompatibilitas kecil
train_mcs_model.py
generate_sample_data.py
```

`app.py` sengaja dibuat tipis sebagai entrypoint supaya command lama seperti `uvicorn app:app` tetap bisa dipakai.

Dengan Docker:

```bash
docker compose up -d --build
```

Environment callback opsional:

```bash
MCS_BASE_URL=https://your-backend/api/v1
MCS_CALLBACK_URL=https://your-backend/api/v1/internal/mcs/callback
MCS_MODEL_VERSION=MCS_XGBOOST_V1
MCS_CALLBACK_TIMEOUT_SECONDS=10
```

Catatan:
- Jika `MCS_CALLBACK_URL` kosong tetapi `MCS_BASE_URL` terisi, API akan otomatis mengirim callback ke `${MCS_BASE_URL}/internal/mcs/callback`.
- Header `Authorization` hanya akan dikirim jika `MCS_CALLBACK_TOKEN` diisi. Jika kosong, callback tetap dikirim tanpa bearer token.
- Simpan konfigurasi ini di file `.env` agar terbaca oleh Docker Compose saat container dijalankan ulang.

API lokal:

```text
http://127.0.0.1:8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Predict:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @example.json
```

## Catatan Implementasi

- Model dilatih dari `mcs_sample.csv` menggunakan `train_mcs_model.py`.
- Artifact model disimpan di folder `model_output/`.
- API memuat artifact tersebut saat startup melalui `app.py`.
- Jika `SHAP` tidak tersedia, training akan fallback ke feature importance bawaan `XGBoost`.

## Ringkasan

Secara singkat, scoring ini bukan sekadar rata-rata lima domain. Lima domain dipakai sebagai struktur bisnis input, lalu model machine learning belajar pola hubungan antar-domain tersebut untuk menghasilkan skor akhir yang lebih adaptif daripada rule-based scoring statis.
