"""
API routes
"""

import numpy as np
import logging
from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from ..schemas import (
    AnalyzeRequest, AnalyzeResponse,
    TrainRequest, TrainResponse,
    DatasetDownloadRequest, DatasetInfo,
    HealthResponse,
    SignalStatsResponse, MLResult,
)
from ..pipeline import run_full_pipeline, train_pipeline, get_ml_analyzer
from ..core.models import SignalType
from ..core.online_dataset_loader import SmallDatasetLoader

logger = logging.getLogger(__name__)
router = APIRouter()
_loader = SmallDatasetLoader()


# ── Health ───────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Service liveness check."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        supported_signals=["ECG", "EMG", "EEG"],
    )


# ── Core analysis ────────────────────────────────────────────────────────────

@router.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
def analyze_signal(body: AnalyzeRequest):
    """
    Full pipeline: preprocess → extract features → ML classification.

    - **signal_type**: ECG | EMG | EEG
    - **sampling_rate**: Hz (e.g. 360 for ECG, 1000 for EMG, 250 for EEG)
    - **signal**: raw samples as a flat list of floats
    - **preprocess**: optional filter overrides
    - **model_type**: random_forest | svm
    - **train_on_synthetic**: auto-train when no saved model exists (default: true)
    """
    signal_type = SignalType(body.signal_type.value)
    raw = np.array(body.signal, dtype=float)

    try:
        stats, analysis, ml = run_full_pipeline(
            raw_signal=raw,
            sampling_rate=body.sampling_rate,
            signal_type=signal_type,
            lowcut=body.preprocess.lowcut,
            highcut=body.preprocess.highcut,
            notch_freq=body.preprocess.notch_freq,
            model_type=body.model_type.value,
            train_on_synthetic=body.train_on_synthetic,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected pipeline error")
        raise HTTPException(status_code=500, detail=f"Internal pipeline error: {e}")

    return AnalyzeResponse(
        signal_type=body.signal_type.value,
        sampling_rate=body.sampling_rate,
        num_samples=len(raw),
        duration_seconds=len(raw) / body.sampling_rate,
        signal_stats=SignalStatsResponse(**stats),
        signal_analysis=analysis,
        ml_result=MLResult(**ml),
    )


# ── ML training ──────────────────────────────────────────────────────────────

@router.post("/train", response_model=TrainResponse, tags=["ML"])
def train_model(body: TrainRequest):
    """
    Train (or retrain) the ML classifier for a signal type using synthetic data.
    Call this once per signal type before your first /analyze request, 
    or to refresh the model.
    """
    signal_type = SignalType(body.signal_type.value)
    try:
        results = train_pipeline(signal_type, body.model_type.value, body.n_samples)
    except Exception as e:
        logger.exception("Training error")
        raise HTTPException(status_code=500, detail=str(e))

    return TrainResponse(
        signal_type=body.signal_type.value,
        model_type=body.model_type.value,
        accuracy=results["accuracy"],
        confusion_matrix=results["confusion_matrix"],
        feature_names=results.get("feature_names", []),
    )


@router.get("/models", tags=["ML"])
def list_models():
    """List in-memory trained models and any saved .joblib files."""
    ml = get_ml_analyzer()
    in_memory = [st.value for st in ml.models.keys()]
    saved = ml.list_saved_models()
    return {"in_memory": in_memory, "saved_on_disk": saved}


@router.get("/models/{signal_type}", tags=["ML"])
def model_info(signal_type: str):
    """Get info about the trained model for a specific signal type."""
    try:
        st = SignalType(signal_type.upper())
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Unknown signal type: {signal_type}")
    ml = get_ml_analyzer()
    return ml.get_model_info(st)


# ── Datasets ─────────────────────────────────────────────────────────────────

@router.get("/datasets", tags=["Datasets"])
def list_datasets(signal_type: Optional[str] = Query(None, description="Filter by ECG | EMG | EEG")):
    """List all available sample datasets."""
    return _loader.list_available(signal_type.upper() if signal_type else None)


@router.post("/datasets/download-and-analyze", response_model=AnalyzeResponse, tags=["Datasets"])
def download_and_analyze(body: DatasetDownloadRequest):
    """
    Download a sample dataset and run the full analysis pipeline on it.
    Handy for quick testing without uploading your own data.
    """
    try:
        signal, fs, meta = _loader.download_dataset(body.dataset_id, body.max_duration)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Dataset download error")
        raise HTTPException(status_code=500, detail=str(e))

    # Infer signal type from dataset registry
    dataset_info = _loader.datasets.get(body.dataset_id, {})
    raw_type = dataset_info.get("type", "ECG")
    signal_type = SignalType(raw_type)

    try:
        stats, analysis, ml = run_full_pipeline(
            raw_signal=signal,
            sampling_rate=fs,
            signal_type=signal_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Pipeline error on downloaded dataset")
        raise HTTPException(status_code=500, detail=str(e))

    return AnalyzeResponse(
        signal_type=raw_type,
        sampling_rate=fs,
        num_samples=len(signal),
        duration_seconds=len(signal) / fs,
        signal_stats=SignalStatsResponse(**stats),
        signal_analysis=analysis,
        ml_result=MLResult(**ml),
    )
