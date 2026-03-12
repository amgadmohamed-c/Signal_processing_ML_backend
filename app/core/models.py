"""
Data models for bio-signal analysis
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np
from enum import Enum

class SignalType(Enum):
    """Types of bio-signals"""
    ECG = "ECG"
    EMG = "EMG" 
    EEG = "EEG"

class SignalStatus(Enum):
    """Signal processing status"""
    RAW = "raw"
    FILTERED = "filtered"
    PROCESSED = "processed"
    ERROR = "error"

@dataclass
class DatasetInfo:
    """Dataset metadata"""
    name: str = ""
    source: str = ""
    sampling_rate: float = 0.0
    duration: float = 0.0
    num_samples: int = 0
    num_channels: int = 1
    signal_type: SignalType = SignalType.ECG
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'source': self.source,
            'sampling_rate': self.sampling_rate,
            'duration': self.duration,
            'num_samples': self.num_samples,
            'num_channels': self.num_channels,
            'signal_type': self.signal_type.value,
            'description': self.description
        }

@dataclass
class ECGAnalysis:
    """ECG analysis results"""
    r_peaks: List[int] = field(default_factory=list)
    rr_intervals: List[float] = field(default_factory=list)
    heart_rate: float = 0.0
    hrv_rmssd: float = 0.0
    hrv_sdnn: float = 0.0
    num_beats: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'r_peaks': self.r_peaks,  # ADD THIS
            'rr_intervals': self.rr_intervals,  # ADD THIS
            'heart_rate': self.heart_rate,
            'hrv_rmssd': self.hrv_rmssd,
            'hrv_sdnn': self.hrv_sdnn,
            'num_beats': self.num_beats
        }
    
@dataclass
class EMGAnalysis:
    """EMG analysis results"""
    rms_amplitude: List[float] = field(default_factory=list)
    envelope: List[float] = field(default_factory=list)
    mean_rms: float = 0.0
    max_rms: float = 0.0
    activation_percentage: float = 0.0
    # Add these fields
    mean_frequency: float = 0.0
    peak_frequency: float = 0.0
    activation_onsets: List[float] = field(default_factory=list)
    activation_offsets: List[float] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'rms_amplitude': self.rms_amplitude,
            'envelope': self.envelope,
            'mean_rms': self.mean_rms,
            'max_rms': self.max_rms,
            'activation_percentage': self.activation_percentage,
            'mean_frequency': self.mean_frequency,
            'peak_frequency': self.peak_frequency,
            'activation_onsets': self.activation_onsets,
            'activation_offsets': self.activation_offsets
        }
    
    
@dataclass
class EEGAnalysis:
    """EEG analysis results"""
    frequencies: List[float] = field(default_factory=list)
    psd: List[float] = field(default_factory=list)
    band_powers: Dict[str, float] = field(default_factory=dict)
    normalized_bands: Dict[str, float] = field(default_factory=dict)
    dominant_frequency: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'frequencies': self.frequencies,
            'psd': self.psd,
            'band_powers': self.band_powers,
            'normalized_bands': self.normalized_bands,
            'dominant_frequency': self.dominant_frequency
        }

@dataclass
class MLAnalysis:
    """Machine learning analysis results"""
    model_type: str = ""
    accuracy: float = 0.0
    feature_importance: List[float] = field(default_factory=list)
    confusion_matrix: List[List[int]] = field(default_factory=list)
    classification_report: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'model_type': self.model_type,
            'accuracy': self.accuracy,
            'feature_importance': self.feature_importance
        }

class SignalData:
    """Main signal data container"""
    def clear(self):
        """Clear all data"""
        self.raw_signal = None
        self.filtered_signal = None
        self.time_axis = None
        self.status = SignalStatus.RAW
        self.ecg_analysis = ECGAnalysis()
        self.emg_analysis = EMGAnalysis()
        self.eeg_analysis = EEGAnalysis()
        self.ml_analysis = MLAnalysis()
        self.info = DatasetInfo()  # Reset info too

    def __init__(self):
        self.raw_signal: Optional[np.ndarray] = None
        self.filtered_signal: Optional[np.ndarray] = None
        self.time_axis: Optional[np.ndarray] = None
        self.info = DatasetInfo()
        self.status = SignalStatus.RAW
        
        # Analysis results
        self.ecg_analysis = ECGAnalysis()
        self.emg_analysis = EMGAnalysis()
        self.eeg_analysis = EEGAnalysis()
        self.ml_analysis = MLAnalysis()
    
    def set_signal(self, signal: np.ndarray, fs: float, signal_type: SignalType):
        """Set raw signal data"""
        self.raw_signal = signal
        self.info.sampling_rate = fs
        self.info.signal_type = signal_type
        self.info.num_samples = len(signal)
        self.info.duration = len(signal) / fs
        self.time_axis = np.arange(len(signal)) / fs
        self.status = SignalStatus.RAW
    
    def clear(self):
        """Clear all data"""
        self.raw_signal = None
        self.filtered_signal = None
        self.time_axis = None
        self.status = SignalStatus.RAW
        self.ecg_analysis = ECGAnalysis()
        self.emg_analysis = EMGAnalysis()
        self.eeg_analysis = EEGAnalysis()
        self.ml_analysis = MLAnalysis()
