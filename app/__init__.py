"""
BioSignal Analysis API
"""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)

app = FastAPI(
    title="BioSignal Analysis API",
    description="""
## Biosignal Analysis Backend

Processes **ECG**, **EMG**, and **EEG** signals through a full pipeline:

1. **Preprocess** — bandpass filter + notch filter + z-score normalisation  
2. **Extract features** — signal-type specific (R-peaks & HRV for ECG, RMS & frequency for EMG, band powers for EEG)  
3. **ML classify** — Random Forest or SVM trained on synthetic reference data

### Quick start
1. `POST /train` — train the model for your signal type (once per session)
2. `POST /analyze` — send raw samples, get back features + classification
3. `GET  /datasets` — explore built-in sample datasets
4. `POST /datasets/download-and-analyze` — test with a sample dataset
""",
    version="1.0.0",
)

# Allow all origins in development — tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
