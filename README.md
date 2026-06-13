# MCS Lumbera - Member Credit Scoring API

XGBoost-based credit scoring API for cooperative member evaluation. Produces scores in the range 300-850 across five assessment domains, with automatic callback integration for downstream systems.

---

## Table of Contents

- [Overview](#overview)
- [Scoring Domains](#scoring-domains)
- [Technical Architecture](#technical-architecture)
- [Training Pipeline](#training-pipeline)
- [API Reference](#api-reference)
- [Score Interpretation](#score-interpretation)
- [Callback System](#callback-system)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Configuration](#configuration)

---

## Overview

MCS Lumbera is a production-grade credit scoring service that evaluates cooperative member creditworthiness using an XGBoost classifier calibrated with isotonic regression. The system transforms raw member profile data across five domains into a final credit score, eligibility probability, and risk grade.

The scoring engine is exposed as a FastAPI HTTP service, designed for containerized deployment with support for asynchronous callback delivery to partner systems.

---

## Scoring Domains

Scores are derived from five assessment domains, reflecting cooperative credit evaluation principles:

| Domain | Weight (Rule-Based Benchmark) | Key Features |
|--------|------------------------------|--------------|
| Character | 25% | Transaction history, payment discipline, sync delays |
| Capacity | 25% | Active loans, completed loans, cash withdrawals |
| Capital | 20% | Average savings balance (3m, 6m) |
| Conditions | 15% | Business sector, occupation, sector risk |
| Collateral | 15% | Collateral value, asset coverage ratio |

The rule-based benchmark (`mcs_rule_score`) is computed as a weighted composite of these domains but is used only for model evaluation comparison, not as a training feature.

---

## Technical Architecture

- **API Framework**: FastAPI (Python 3.12)
- **ML Model**: XGBoost Classifier with isotonic probability calibration via `CalibratedClassifierCV`
- **Score Calculation**: `score = 300 + (calibrated_probability * 550)`, clipped to [300, 850]
- **Input Processing**: One-hot encoding for categorical fields (`business_sector_code`, `occupation_code`)

---

## Training Pipeline

The training pipeline (`train_mcs_model.py`) executes eight sequential stages:

1. **Data Loading** -- Loads CSV, filters READY samples, sorts chronologically
2. **Feature Engineering** -- One-hot encoding, numeric coercion, ID/management column exclusion
3. **Time-Based Split** -- 70% train / 15% validation / 15% test (chronological, no shuffle)
4. **Model Training** -- XGBoost with `scale_pos_weight` for class imbalance, early stopping
5. **Calibration** -- Isotonic regression on validation set, converting raw probabilities to calibrated scores
6. **Evaluation** -- ROC-AUC, PR-AUC, accuracy comparison against rule-based benchmark
7. **Interpretation** -- SHAP TreeExplainer feature importance (falls back to XGBoost built-in)
8. **Export** -- Model JSON, calibrator pickle, feature columns, training metadata

Artifacts are written to the `model_output/` directory.

---

## API Reference

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "ok"
}
```

---

### `GET /predict`

Informational endpoint. Returns guidance for using the scoring service.

**Response:**
```json
{
  "message": "Use POST /predict with a JSON body to get a score.",
  "health_endpoint": "/health"
}
```

---

### `POST /predict`

Accepts a member profile and returns the computed MCS score.

**Request Body:**
```json
{
  "request_id": "bbec85bb-f6e2-4edf-a97a-9980a0ea0dc2",
  "member_id": "9955c511-6b04-469a-a22f-4460501dd893",
  "active_loan_count": 1,
  "active_transaction_months_12m": 11,
  "asset_coverage_ratio": 3.0,
  "asset_data_available": 1,
  "average_days_past_due_12m": 1.25,
  "average_saving_balance_3m": 1950000.0,
  "average_saving_balance_6m": 1850000.0,
  "average_sync_delay_seconds_12m": 7200.0,
  "business_sector_code": "AGRICULTURE",
  "business_sector_risk_score": 78.0,
  "capacity_score_rule": 84.0,
  "capital_score_rule": 86.0,
  "cash_withdrawal_total_12m": 150000,
  "character_score_rule": 82.0,
  "collateral_data_available": 1,
  "collateral_score_rule": 85.0,
  "collateral_value": 7000000,
  "completed_loan_count": 1,
  "conditions_score_rule": 76.0,
  "occupation_code": "FARMER"
}
```

**Response:**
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

**Response Fields:**
| Field | Type | Description |
|-------|------|-------------|
| `score` | int | Final MCS score in range 300-850 |
| `probability` | float | Calibrated eligibility probability (0.0-1.0) |
| `eligible` | bool | `true` when probability >= 0.5 |
| `callback` | object | Status of callback delivery (if applicable) |

---

## Score Interpretation

| Range | Grade | Description |
|-------|-------|-------------|
| 750-850 | AA | Very Low Risk. Excellent payment history, stable savings, low installment ratio. |
| 680-749 | A | Low Risk. Good member profile with stable financial condition. |
| 580-679 | B | Moderate Risk. Adequate profile requires ongoing monitoring. |
| 480-579 | C | High Risk. Member profile needs attention. |
| 300-479 | D | Very High Risk. Requires comprehensive evaluation. |

These thresholds serve as operational guidelines. Final approval policies may be adjusted by the cooperative, including custom approval thresholds, manual review triggers, or additional risk mitigation rules.

---

## Callback System

When both `request_id` and `member_id` are provided in the scoring request, the API delivers the result asynchronously via HTTP PATCH to a configurable callback endpoint.

**Callback Payload:**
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

**Callback URL Resolution:**
- If `MCS_CALLBACK_URL` is set, it is used directly.
- Otherwise, if `MCS_BASE_URL` is set, the URL is derived as `{MCS_BASE_URL}/internal/mcs/callback`.
- An `Authorization: Bearer` header is included only if `MCS_CALLBACK_TOKEN` is configured.

---

## Deployment

### Docker Compose (Recommended)

```bash
docker compose up -d --build
```

This starts both the MCS API service and an ngrok tunnel for external access.

### Local Development

```bash
pip install -r requirements.txt
python train_mcs_model.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Docker Only

```bash
docker build -t mcs-api .
docker run -p 8000:8000 mcs-api
```

### Testing the API

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @example.json
```

---

## Project Structure

```
app.py                       # Entry point (uvicorn-compatible)
mcs_api/
  __init__.py
  main.py                    # FastAPI routing and endpoint definitions
  config.py                  # Environment configuration and artifact paths
  schemas.py                 # Pydantic request/response models
  scoring.py                 # Model artifact loading, preprocessing, scoring logic
  callbacks.py               # Asynchronous callback delivery to backend systems
  utils.py                   # Compatibility helpers
train_mcs_model.py           # Full ML training pipeline (8 stages)
generate_sample_data.py      # Sample data generation for development
mcs_sample.csv               # Generated sample dataset
example.json                 # Example API request payload
model_output/                # Trained model artifacts (generated)
  mcs_xgboost_model.json
  mcs_calibrator.pkl
  feature_columns.json
  model_metadata.json
Dockerfile                   # Container build definition
docker-compose.yml           # Multi-service orchestration (API + ngrok)
requirements.txt             # Python dependencies
```

---

## Configuration

All configuration is handled through environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MCS_BASE_URL` | (none) | Base URL of the target backend for callback derivation |
| `MCS_CALLBACK_URL` | (none) | Full callback endpoint URL (overrides base URL) |
| `MCS_CALLBACK_TOKEN` | (none) | Bearer token for callback authentication |
| `MCS_MODEL_VERSION` | `MCS_XGBOOST_V1` | Model version identifier included in callback payload |
| `MCS_CALLBACK_TIMEOUT_SECONDS` | `10` | HTTP timeout for callback requests |

Variables can be defined in a `.env` file for Docker Compose environments.
