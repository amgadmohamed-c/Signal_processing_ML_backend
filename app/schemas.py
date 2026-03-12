"""
Pydantic schemas for API request/response validation
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from enum import Enum


class SignalTypeEnum(str, Enum):
    ECG = "ECG"
    EMG = "EMG"
    EEG = "EEG"


class ModelTypeEnum(str, Enum):
    random_forest = "random_forest"
    svm = "svm"


# ── Request schemas ──────────────────────────────────────────────────────────

class PreprocessConfig(BaseModel):
    lowcut: Optional[float] = Field(None, description="Low cutoff frequency (Hz). Uses signal-type default if omitted.")
    highcut: Optional[float] = Field(None, description="High cutoff frequency (Hz). Uses signal-type default if omitted.")
    notch_freq: float = Field(50.0, description="Power-line notch frequency (Hz). Use 60 for US equipment.")


class AnalyzeRequest(BaseModel):
    signal_type: SignalTypeEnum
    sampling_rate: float = Field(..., gt=0, description="Sampling rate in Hz")
    signal: List[float] = Field(..., min_items=10, description="Raw signal samples as a list of floats")
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    model_type: ModelTypeEnum = Field(ModelTypeEnum.random_forest, description="ML model to use for classification")
    train_on_synthetic: bool = Field(True, description="Auto-train on synthetic data when no saved model exists")


class DatasetDownloadRequest(BaseModel):
    dataset_id: str = Field(..., description="Dataset ID from /datasets/list")
    max_duration: int = Field(30, ge=5, le=300, description="Max seconds to load from dataset")


class TrainRequest(BaseModel):
    signal_type: SignalTypeEnum
    model_type: ModelTypeEnum = ModelTypeEnum.random_forest
    n_samples: int = Field(500, ge=100, le=5000, description="Synthetic training samples to generate")


# ── Response schemas ─────────────────────────────────────────────────────────

class SignalStatsResponse(BaseModel):
    mean: float
    std: float
    min: float
    max: float
    range: float


class ECGResult(BaseModel):
    r_peaks: List[int]
    rr_intervals: List[float]
    heart_rate: float
    hrv_rmssd: float
    hrv_sdnn: float
    num_beats: int


class EMGResult(BaseModel):
    mean_rms: float
    max_rms: float
    activation_percentage: float
    mean_frequency: float
    peak_frequency: float
    activation_onsets: List[float]
    activation_offsets: List[float]


class EEGResult(BaseModel):
    band_powers: Dict[str, float]
    normalized_bands: Dict[str, float]
    dominant_frequency: float


class MLResult(BaseModel):
    prediction: str
    prediction_code: int
    confidence: Optional[float]
    features: List[float]
    model_type: str
    accuracy: Optional[float] = None
    feature_importance: Optional[List[float]] = None
    confusion_matrix: Optional[List[List[int]]] = None
    feature_names: Optional[List[str]] = None
    classification_report: Optional[Dict[str, Any]] = None


class AnalyzeResponse(BaseModel):
    signal_type: str
    sampling_rate: float
    num_samples: int
    duration_seconds: float
    signal_stats: SignalStatsResponse
    signal_analysis: Dict[str, Any]   # ECG / EMG / EEG results
    ml_result: MLResult
    status: str = "success"


class DatasetInfo(BaseModel):
    id: str
    name: str
    type: str
    size: str
    description: str
    sampling_rate: Any
    source: str


class TrainResponse(BaseModel):
    signal_type: str
    model_type: str
    accuracy: float
    confusion_matrix: List[List[int]]
    feature_names: List[str]
    status: str = "success"


class HealthResponse(BaseModel):
    status: str
    version: str
    supported_signals: List[str]
