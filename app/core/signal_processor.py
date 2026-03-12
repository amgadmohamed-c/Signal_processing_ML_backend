"""
Core signal processing functionality
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt
from scipy.stats import zscore
import logging
from typing import Tuple, Optional
from .models import SignalData, SignalType, SignalStatus

logger = logging.getLogger(__name__)

class SignalProcessor:
    """Handles all signal processing operations"""
    
    def __init__(self):
        self.signal_data = SignalData()
        
    def preprocess(self, lowcut: float = None, highcut: float = None, 
                   notch_freq: float = 50) -> Optional[np.ndarray]:
        """
        Apply preprocessing to the raw signal
        
        Args:
            lowcut: Low cutoff frequency for bandpass
            highcut: High cutoff frequency for bandpass
            notch_freq: Notch filter frequency (power line)
            
        Returns:
            Filtered signal or None if no raw signal
        """
        if self.signal_data.raw_signal is None:
            logger.error("No raw signal to process")
            return None
        
        # Validate sampling rate
        fs = self.signal_data.info.sampling_rate
        if fs <= 0:
            logger.error(f"Invalid sampling rate: {fs}")
            # Try to fix by using a default
            self.signal_data.info.sampling_rate = 360
            fs = 360
            logger.info(f"Using default sampling rate: {fs} Hz")
        
        # Use default cutoffs based on signal type
        if lowcut is None or highcut is None:
            lowcut, highcut = self._get_default_cutoffs()
        
        # Ensure cutoffs are valid
        nyquist = fs / 2
        if lowcut <= 0:
            lowcut = 0.1  # Minimum safe value
        if highcut >= nyquist:
            highcut = nyquist * 0.95  # Stay below Nyquist
        
        logger.info(f"Preprocessing with: fs={fs}Hz, lowcut={lowcut}Hz, highcut={highcut}Hz, notch={notch_freq}Hz")
        
        try:
            # Copy raw signal
            signal_processed = self.signal_data.raw_signal.copy()
            
            # 1. Baseline correction (detrend)
            signal_processed = signal.detrend(signal_processed)
            logger.debug("Baseline correction applied")
            
            # 2. Bandpass filter
            signal_processed = self._apply_bandpass(
                signal_processed, lowcut, highcut
            )
            logger.debug(f"Bandpass filter applied: {lowcut}-{highcut} Hz")
            
            # 3. Notch filter (if within valid range)
            if 0 < notch_freq < nyquist:
                signal_processed = self._apply_notch(
                    signal_processed, notch_freq
                )
                logger.debug(f"Notch filter applied: {notch_freq} Hz")
            
            # 4. Normalize (z-score)
            signal_processed = zscore(signal_processed)
            logger.debug("Signal normalized")
            
            # Store filtered signal
            self.signal_data.filtered_signal = signal_processed
            self.signal_data.status = SignalStatus.FILTERED
            
            return signal_processed
            
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            self.signal_data.status = SignalStatus.ERROR
            return None
    
    def _get_default_cutoffs(self) -> Tuple[float, float]:
        """Get default cutoff frequencies based on signal type"""
        signal_type = self.signal_data.info.signal_type
        fs = self.signal_data.info.sampling_rate
        nyquist = fs / 2
        
        if signal_type == SignalType.ECG:
            low, high = 0.5, 45
        elif signal_type == SignalType.EMG:
            low, high = 20, 450
        elif signal_type == SignalType.EEG:
            low, high = 0.5, 50
        else:
            low, high = 0.5, 45
        
        # Ensure cutoffs are below Nyquist
        if high >= nyquist:
            high = nyquist * 0.95
            logger.warning(f"High cutoff adjusted to {high}Hz (Nyquist: {nyquist}Hz)")
        
        return low, high
    
    def _apply_bandpass(self, data: np.ndarray, lowcut: float, 
                        highcut: float) -> np.ndarray:
        """Apply bandpass filter"""
        fs = self.signal_data.info.sampling_rate
        nyquist = fs / 2
        
        # Normalize frequencies
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # Design filter
        b, a = butter(4, [low, high], btype='band')
        
        # Apply filter
        return filtfilt(b, a, data)
    
    def _apply_notch(self, data: np.ndarray, notch_freq: float) -> np.ndarray:
        """Apply notch filter"""
        fs = self.signal_data.info.sampling_rate
        nyquist = fs / 2
        
        if notch_freq >= nyquist:
            logger.warning(f"Notch frequency {notch_freq}Hz above Nyquist {nyquist}Hz, skipping")
            return data
        
        # Design notch filter
        b, a = signal.iirnotch(notch_freq, 30, fs)
        
        # Apply filter
        return filtfilt(b, a, data)
    
    def get_signal_for_plotting(self, max_points: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get signal data optimized for plotting
        
        Returns:
            Tuple of (time_axis, signal_data)
        """
        # Determine which signal to plot
        if self.signal_data.filtered_signal is not None:
            signal_to_plot = self.signal_data.filtered_signal
        else:
            signal_to_plot = self.signal_data.raw_signal
            
        if signal_to_plot is None:
            return np.array([]), np.array([])
        
        # Create time axis if needed
        if self.signal_data.time_axis is None or len(self.signal_data.time_axis) != len(signal_to_plot):
            fs = self.signal_data.info.sampling_rate
            if fs > 0:
                self.signal_data.time_axis = np.arange(len(signal_to_plot)) / fs
            else:
                self.signal_data.time_axis = np.arange(len(signal_to_plot))
        
        # Downsample if needed
        if len(signal_to_plot) > max_points:
            indices = np.linspace(0, len(signal_to_plot)-1, max_points, dtype=int)
            return self.signal_data.time_axis[indices], signal_to_plot[indices]
        
        return self.signal_data.time_axis, signal_to_plot
    
    def get_signal_stats(self) -> dict:
        """Get statistical information about the signal"""
        if self.signal_data.raw_signal is None:
            return {}
        
        # FIX: Explicit None check instead of boolean context on array
        if self.signal_data.filtered_signal is not None:
            signal = self.signal_data.filtered_signal
        else:
            signal = self.signal_data.raw_signal
        
        # Handle empty signal
        if signal is None or len(signal) == 0:
            return {}
        
        return {
            'mean': float(np.mean(signal)),
            'std': float(np.std(signal)),
            'min': float(np.min(signal)),
            'max': float(np.max(signal)),
            'range': float(np.max(signal) - np.min(signal))
        }