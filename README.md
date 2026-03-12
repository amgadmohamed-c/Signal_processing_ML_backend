# BioSignal Analysis API

FastAPI backend that wraps the biosignal processing pipeline — preprocess → feature extraction → ML classification — and exposes it over clean REST endpoints.

---

## Project structure

```
biosignal_api/
├── main.py                   # Entry point
├── requirements.txt
└── app/
    ├── __init__.py           # FastAPI app + middleware
    ├── schemas.py            # Pydantic request/response models
    ├── pipeline.py           # Orchestrates processor → extractor → ML
    ├── routes/
    │   └── signals.py        # All API routes
    └── core/                 # Your original modules (unchanged)
        ├── models.py
        ├── signal_processor.py
        ├── feature_extractor.py
        ├── ml_analyzer.py
        └── online_dataset_loader.py
```

---

## Setup

```bash
cd biosignal_api
pip install -r requirements.txt
```

---

## Run

```bash
python main.py
# or
uvicorn app:app --reload --port 8000
```

Interactive docs available at: **http://localhost:8000/docs**

---

## API Endpoints

### Health
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Liveness check |

### Analysis
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/analyze` | Full pipeline on raw signal |

### ML
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/train` | Train/retrain classifier |
| GET | `/api/v1/models` | List trained models |
| GET | `/api/v1/models/{signal_type}` | Model info |

### Datasets
| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/datasets` | List sample datasets |
| POST | `/api/v1/datasets/download-and-analyze` | Download + analyze sample |

---

## Usage examples

### 1 — Analyze an ECG signal

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "signal_type": "ECG",
    "sampling_rate": 360,
    "signal": [0.1, 0.15, 0.3, 0.8, 1.2, 0.5, 0.1, -0.1, 0.05, ...],
    "preprocess": {
      "notch_freq": 50
    },
    "model_type": "random_forest",
    "train_on_synthetic": true
  }'
```

**Response:**
```json
{
  "signal_type": "ECG",
  "sampling_rate": 360,
  "num_samples": 3600,
  "duration_seconds": 10.0,
  "signal_stats": { "mean": 0.01, "std": 0.42, "min": -1.2, "max": 1.8, "range": 3.0 },
  "signal_analysis": {
    "heart_rate": 74.3,
    "hrv_rmssd": 38.1,
    "hrv_sdnn": 49.7,
    "num_beats": 12
  },
  "ml_result": {
    "prediction": "Normal",
    "prediction_code": 0,
    "confidence": 0.91,
    "model_type": "random_forest"
  },
  "status": "success"
}
```

### 2 — Train a model first (optional — /analyze does this automatically)

```bash
curl -X POST http://localhost:8000/api/v1/train \
  -H "Content-Type: application/json" \
  -d '{"signal_type": "EEG", "model_type": "random_forest", "n_samples": 500}'
```

### 3 — Test with a built-in sample dataset

```bash
# See what's available
curl http://localhost:8000/api/v1/datasets?signal_type=ECG

# Download and analyze
curl -X POST http://localhost:8000/api/v1/datasets/download-and-analyze \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "ecg_synthetic", "max_duration": 30}'
```

---

## Pipeline flow

```
POST /analyze
    │
    ├─ 1. Validate request (Pydantic)
    ├─ 2. SignalProcessor.preprocess()
    │       └─ detrend → bandpass → notch → z-score
    ├─ 3. FeatureExtractor.extract_features()
    │       ├─ ECG: R-peaks, HRV
    │       ├─ EMG: RMS, envelope, frequency
    │       └─ EEG: PSD, band powers
    ├─ 4. MLAnalyzer.classify_signal()
    │       └─ auto-trains on synthetic data if no model exists
    └─ 5. Return JSON response
```

---

## Preprocess defaults (applied when lowcut/highcut are omitted)

| Signal | Lowcut | Highcut | Notes |
|--------|--------|---------|-------|
| ECG | 0.5 Hz | 45 Hz | Standard clinical range |
| EMG | 20 Hz | 450 Hz | Surface EMG |
| EEG | 0.5 Hz | 50 Hz | Full band incl. gamma |

---

## Production notes

- Set `CORS allow_origins` in `app/__init__.py` to your frontend domain.
- The ML analyzer is a singleton — models stay in memory across requests.
- Use `POST /train` to pre-warm models at startup to avoid first-request latency.
- For persistent model storage call `MLAnalyzer.save_model()` / `load_model()` (already implemented in `ml_analyzer.py`).
