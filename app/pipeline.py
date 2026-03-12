"""
Pipeline service: preprocesses signal → extracts features → runs ML classification
"""

import numpy as np
import logging
from typing import Dict, Any, Tuple

from .core.models import SignalType, SignalData
from .core.signal_processor import SignalProcessor
from .core.feature_extractor import FeatureExtractor
from .core.ml_analyzer import MLAnalyzer

logger = logging.getLogger(__name__)

_ml_analyzer = MLAnalyzer()


def get_ml_analyzer() -> MLAnalyzer:
    return _ml_analyzer


def run_full_pipeline(
    raw_signal: np.ndarray,
    sampling_rate: float,
    signal_type: SignalType,
    lowcut: float = None,
    highcut: float = None,
    notch_freq: float = 50.0,
    model_type: str = "random_forest",
    train_on_synthetic: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:

    processor = SignalProcessor()
    processor.signal_data.set_signal(raw_signal, sampling_rate, signal_type)

    filtered = processor.preprocess(lowcut=lowcut, highcut=highcut, notch_freq=notch_freq)
    if filtered is None:
        raise ValueError("Signal preprocessing failed.")

    signal_stats = processor.get_signal_stats()

    extractor = FeatureExtractor(processor.signal_data)
    signal_analysis = extractor.extract_features()

    if not signal_analysis:
        raise ValueError("Feature extraction returned no results.")

    features = _build_feature_vector(processor.signal_data, signal_type)

    ml = get_ml_analyzer()
    train_results = None

    if signal_type not in ml.models:
        if train_on_synthetic:
            logger.info(f"Training model for {signal_type.value} on synthetic data.")
            train_results = ml.train_model(signal_type, model_type=model_type)
            ml._last_train_results = train_results
        else:
            logger.warning(f"No trained model for {signal_type.value}.")
    else:
        # Re-use cached training results for existing model
        train_results = getattr(ml, "_last_train_results", None)

    ml_result = ml.predict(signal_type, features)
    ml_result["model_type"] = model_type

    tr = train_results
    if tr:
        ml_result["accuracy"]              = tr.get("accuracy")
        ml_result["confusion_matrix"]      = tr.get("confusion_matrix", [])
        ml_result["feature_importance"]    = tr.get("feature_importance", [])
        ml_result["feature_names"]         = tr.get("feature_names", [])
        ml_result["classification_report"] = tr.get("classification_report", {})

    return signal_stats, signal_analysis, ml_result


def _build_feature_vector(signal_data: SignalData, signal_type: SignalType) -> np.ndarray:
    if signal_type == SignalType.ECG:
        ecg = signal_data.ecg_analysis
        return np.array([ecg.heart_rate, ecg.hrv_rmssd, ecg.hrv_sdnn])
    elif signal_type == SignalType.EMG:
        emg = signal_data.emg_analysis
        return np.array([emg.mean_rms, emg.max_rms, emg.activation_percentage, emg.mean_frequency])
    elif signal_type == SignalType.EEG:
        eeg = signal_data.eeg_analysis
        nb = eeg.normalized_bands
        return np.array([nb.get("Delta", 0), nb.get("Theta", 0), nb.get("Alpha", 0), nb.get("Beta", 0), nb.get("Gamma", 0)])
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")


def train_pipeline(signal_type: SignalType, model_type: str = "random_forest", n_samples: int = 500) -> Dict[str, Any]:
    ml = get_ml_analyzer()
    X, y = ml.create_synthetic_dataset(signal_type, n_samples=n_samples)
    results = ml.train_model(signal_type, X=X, y=y, model_type=model_type)
    ml._last_train_results = results
    return results
