"""
Feature extraction for different signal types
"""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks, welch
import logging
from typing import Dict, Any
from .models import SignalData, SignalType, ECGAnalysis, EMGAnalysis, EEGAnalysis

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Extracts features from bio-signals"""
    
    def __init__(self, signal_data: SignalData):
        self.signal_data = signal_data
    
    def extract_features(self) -> Dict[str, Any]:
        """
        Extract features based on signal type
        
        Returns:
            Dictionary of extracted features
        """
        if self.signal_data.filtered_signal is None:
            logger.error("No filtered signal available")
            return {}
        
        signal_type = self.signal_data.info.signal_type
        
        try:
            if signal_type == SignalType.ECG:
                return self._extract_ecg_features()
            elif signal_type == SignalType.EMG:
                return self._extract_emg_features()
            elif signal_type == SignalType.EEG:
                return self._extract_eeg_features()
            else:
                logger.warning(f"Unknown signal type: {signal_type}")
                return {}
                
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _extract_ecg_features(self) -> Dict[str, Any]:
        """Extract ECG-specific features"""
        fs = self.signal_data.info.sampling_rate
        signal = self.signal_data.filtered_signal
        
        print(f"ECG Feature Extraction - Signal length: {len(signal)}, FS: {fs}")
        
        # R-peak detection
        min_distance = int(0.4 * fs)
        height_threshold = np.std(signal) * 0.3
        prominence_threshold = np.std(signal) * 0.2
        
        peaks, properties = find_peaks(signal, 
                                      distance=min_distance,
                                      height=height_threshold,
                                      prominence=prominence_threshold)
        
        print(f"Detected {len(peaks)} potential R-peaks")
        
        # Calculate heart rate and HRV
        if len(peaks) > 1:
            rr_intervals = np.diff(peaks) / fs * 1000
            heart_rate = 60000 / np.mean(rr_intervals)
            hrv_rmssd = np.sqrt(np.mean(np.diff(rr_intervals) ** 2))
            hrv_sdnn = np.std(rr_intervals)
        else:
            rr_intervals = []
            heart_rate = 0
            hrv_rmssd = 0
            hrv_sdnn = 0
        
        # Store in data model
        self.signal_data.ecg_analysis = ECGAnalysis(
            r_peaks=peaks.tolist(),
            rr_intervals=rr_intervals.tolist(),
            heart_rate=float(heart_rate),
            hrv_rmssd=float(hrv_rmssd),
            hrv_sdnn=float(hrv_sdnn),
            num_beats=len(peaks)
        )
        
        return self.signal_data.ecg_analysis.to_dict()
    
    def _extract_emg_features(self) -> Dict[str, Any]:
        """Extract EMG-specific features"""
        fs = self.signal_data.info.sampling_rate
        signal = self.signal_data.filtered_signal
        
        if signal is None or len(signal) == 0:
            logger.error("No signal data for EMG extraction")
            return {}
        
        print(f"EMG Feature Extraction - Signal length: {len(signal)}, FS: {fs}")
        
        # Calculate RMS (Root Mean Square) - measures signal power
        # Use sliding window for time-varying RMS
        window_size = int(0.05 * fs)  # 50ms windows (typical for EMG)
        step_size = int(0.01 * fs)    # 10ms step for smoothness
        
        rms_values = []
        rms_times = []
        
        for i in range(0, len(signal) - window_size, step_size):
            window = signal[i:i+window_size]
            rms = np.sqrt(np.mean(window ** 2))
            rms_values.append(rms)
            rms_times.append(i / fs)
        
        # Calculate signal envelope using Hilbert transform
        from scipy.signal import hilbert
        analytic_signal = hilbert(signal)
        envelope = np.abs(analytic_signal)
        
        # Apply low-pass filter to smooth envelope (typical EMG envelope frequency < 5 Hz)
        from scipy.signal import butter, filtfilt
        b, a = butter(4, 5 / (fs/2), btype='low')
        envelope_smoothed = filtfilt(b, a, envelope)
        
        # Muscle activation detection
        # Threshold-based: resting level + 3*SD (typical for EMG)
        resting_level = np.percentile(envelope_smoothed[:int(fs)], 25)  # First second as baseline
        threshold = resting_level + 2 * np.std(envelope_smoothed)
        
        activation_regions = envelope_smoothed > threshold
        activation_pct = np.sum(activation_regions) / len(activation_regions) * 100
        
        # Find activation onsets and offsets
        diff_activation = np.diff(activation_regions.astype(int))
        onsets = np.where(diff_activation == 1)[0] / fs
        offsets = np.where(diff_activation == -1)[0] / fs
        
        # Calculate mean frequency (using FFT)
        from scipy.fft import fft, fftfreq
        n = len(signal)
        fft_vals = np.abs(fft(signal))
        fft_freqs = fftfreq(n, 1/fs)
        
        # Only use positive frequencies up to 500 Hz (typical EMG range)
        pos_mask = (fft_freqs > 0) & (fft_freqs < 500)
        freqs = fft_freqs[pos_mask]
        mags = fft_vals[pos_mask]
        
        if len(mags) > 0:
            mean_freq = np.sum(freqs * mags) / np.sum(mags)
            peak_freq = freqs[np.argmax(mags)]
        else:
            mean_freq = 0
            peak_freq = 0
        
        # Store in data model
        self.signal_data.emg_analysis = EMGAnalysis(
            rms_amplitude=rms_values,
            envelope=envelope_smoothed.tolist(),
            mean_rms=float(np.mean(rms_values)) if rms_values else 0,
            max_rms=float(np.max(rms_values)) if rms_values else 0,
            activation_percentage=float(activation_pct),
            # Additional fields for EMG (you may need to add these to your EMGAnalysis class)
            mean_frequency=float(mean_freq),
            peak_frequency=float(peak_freq),
            activation_onsets=onsets.tolist(),
            activation_offsets=offsets.tolist()
        )
        
        print(f"\n✅ EMG Analysis Results:")
        print(f"  - RMS values: {len(rms_values)} points")
        print(f"  - Mean RMS: {np.mean(rms_values):.4f}")
        print(f"  - Max RMS: {np.max(rms_values):.4f}")
        print(f"  - Activation: {activation_pct:.1f}%")
        print(f"  - Mean Frequency: {mean_freq:.1f} Hz")
        print(f"  - Peak Frequency: {peak_freq:.1f} Hz")
        print(f"  - Activation onsets: {len(onsets)}")
        print(f"  - Activation offsets: {len(offsets)}")
        
        return self.signal_data.emg_analysis.to_dict()
    
    def _extract_eeg_features(self) -> Dict[str, Any]:
        """Extract EEG-specific features"""
        fs = self.signal_data.info.sampling_rate
        signal = self.signal_data.filtered_signal
        
        if signal is None or len(signal) == 0:
            logger.error("No signal data for EEG extraction")
            return {}
        
        print(f"EEG Feature Extraction - Signal length: {len(signal)}, FS: {fs}")
        
        # Ensure minimum signal length for PSD calculation
        min_samples = int(fs * 2)  # At least 2 seconds of data
        if len(signal) < min_samples:
            logger.warning(f"Signal too short for PSD: {len(signal)} samples, need at least {min_samples}")
            # Pad signal if too short
            signal = np.pad(signal, (0, min_samples - len(signal)), 'constant')
        
        # Compute power spectral density with appropriate parameters
        nperseg = min(int(fs * 2), len(signal) // 2)  # 2-second windows or half signal length
        nperseg = max(nperseg, 256)  # Ensure minimum segment size
        
        try:
            frequencies, psd = welch(signal, fs, nperseg=nperseg, noverlap=nperseg//2)
            print(f"PSD computed: {len(frequencies)} frequency points")
            print(f"Frequency range: {frequencies[0]:.1f} - {frequencies[-1]:.1f} Hz")
        except Exception as e:
            logger.error(f"PSD computation failed: {e}")
            frequencies = np.array([])
            psd = np.array([])
        
        # Define frequency bands
        bands = {
            'Delta': (0.5, 4),
            'Theta': (4, 8),
            'Alpha': (8, 13),
            'Beta': (13, 30),
            'Gamma': (30, 45)
        }
        
        # Calculate band powers
        band_powers = {}
        if len(frequencies) > 0 and len(psd) > 0:
            for band_name, (low, high) in bands.items():
                idx = np.logical_and(frequencies >= low, frequencies <= high)
                if np.any(idx):
                    # Use trapezoidal integration
                    try:
                        # Try new numpy version first
                        band_powers[band_name] = float(np.trapezoid(psd[idx], frequencies[idx]))
                    except AttributeError:
                        # Fall back to old version
                        band_powers[band_name] = float(np.trapz(psd[idx], frequencies[idx]))
                    print(f"  {band_name}: {band_powers[band_name]:.6f}")
                else:
                    band_powers[band_name] = 0.0
        else:
            # Default values if PSD failed
            band_powers = {band: 0.0 for band in bands.keys()}
        
        # Normalize band powers
        total_power = sum(band_powers.values())
        if total_power > 0:
            normalized_bands = {k: (v/total_power * 100) for k, v in band_powers.items()}
        else:
            normalized_bands = {k: 0.0 for k in bands.keys()}
        
        # Dominant frequency
        if len(frequencies) > 0 and len(psd) > 0:
            dominant_idx = np.argmax(psd)
            dominant_freq = float(frequencies[dominant_idx])
        else:
            dominant_freq = 0.0
        
        # Store in data model
        self.signal_data.eeg_analysis = EEGAnalysis(
            frequencies=frequencies.tolist() if len(frequencies) > 0 else [],
            psd=psd.tolist() if len(psd) > 0 else [],
            band_powers=band_powers,
            normalized_bands=normalized_bands,
            dominant_frequency=dominant_freq
        )
        
        print(f"\n✅ EEG Analysis Results:")
        print(f"  - Frequencies: {len(self.signal_data.eeg_analysis.frequencies)} points")
        print(f"  - PSD: {len(self.signal_data.eeg_analysis.psd)} points")
        print(f"  - Band powers: {self.signal_data.eeg_analysis.band_powers}")
        print(f"  - Normalized bands: {self.signal_data.eeg_analysis.normalized_bands}")
        print(f"  - Dominant frequency: {self.signal_data.eeg_analysis.dominant_frequency:.2f} Hz")
        
        return self.signal_data.eeg_analysis.to_dict()