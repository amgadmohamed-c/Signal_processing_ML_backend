"""
Online dataset loader for bio-signals - SMALL SIZES ONLY
Downloads tiny test samples (< 50 MB total)
"""

import requests
import wfdb
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import zipfile
import io
from typing import Dict, List, Tuple, Optional, Any

logger = logging.getLogger(__name__)

class SmallDatasetLoader:
    """Download tiny datasets for testing (< 50 MB total)"""
    
    def __init__(self, cache_dir: str = "sample_datasets"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Tiny dataset registry - ALL UNDER 20 MB EACH
        self.datasets = {
            # ECG - Tiny samples
            'ecg_mit_sample': {
                'name': 'MIT-BIH Arrhythmia Sample',
                'type': 'ECG',
                'source': 'physionet',
                'records': ['100', '101'],  # Just 2 records
                'size_mb': 5.2,
                'description': '2 records from MIT-BIH database (5.2 MB)',
                'sampling_rate': 360,
                'citations': ['Goldberger et al., Circulation 101(23):e215-e220, 2000']
            },
            'ecg_ptb_sample': {
                'name': 'PTB-XL Sample',
                'type': 'ECG',
                'source': 'direct',
                'url': 'https://raw.githubusercontent.com/physionet/ptb-xl/master/sample.csv',
                'size_mb': 0.5,
                'description': 'Sample of PTB-XL database (0.5 MB)',
                'sampling_rate': 500
            },
            'ecg_synthetic': {
                'name': 'Synthetic ECG',
                'type': 'ECG',
                'source': 'generate',
                'size_mb': 0.1,
                'description': 'Generated synthetic ECG (no download)',
                'sampling_rate': 360
            },
            
            # EEG - Tiny samples
            'eeg_single_file': {
                'name': 'Single EEG Recording',
                'type': 'EEG',
                'source': 'direct',
                'url': 'https://github.com/akcarsten/EEG_data/raw/master/EEG_data.csv',
                'size_mb': 16.1,
                'description': 'Single EEG recording (16.1 MB)',
                'sampling_rate': 128
            },
            'eeg_sample': {
                'name': 'EEG Sample Data',
                'type': 'EEG',
                'source': 'direct',
                'url': 'https://raw.githubusercontent.com/khushhallchandra/EEG-classification/master/data.csv',
                'size_mb': 2.3,
                'description': 'Small EEG sample (2.3 MB)',
                'sampling_rate': 160
            },
            'eeg_synthetic': {
                'name': 'Synthetic EEG',
                'type': 'EEG',
                'source': 'generate',
                'size_mb': 0.1,
                'description': 'Generated synthetic EEG (no download)',
                'sampling_rate': 250
            },
            
            # EMG - Tiny samples
            'emg_excel_sample': {
                'name': 'EMG Excel Sample',
                'type': 'EMG',
                'source': 'direct',
                'url': 'https://github.com/matlab-deep-learning/emg-human-gait-recognition/raw/main/data/emg.csv',
                'size_mb': 10.6,
                'description': 'EMG gait data (10.6 MB)',
                'sampling_rate': 1000
            },
            'emg_gesture_sample': {
                'name': 'EMG Gesture Sample',
                'type': 'EMG',
                'source': 'direct',
                'url': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00481/EMG%20data%20for%20gestures.zip',
                'size_mb': 8.2,
                'description': 'EMG gesture data (8.2 MB zipped)',
                'sampling_rate': 500
            },
            'emg_synthetic': {
                'name': 'Synthetic EMG',
                'type': 'EMG',
                'source': 'generate',
                'size_mb': 0.1,
                'description': 'Generated synthetic EMG (no download)',
                'sampling_rate': 1000
            }
        }
    
    def list_available(self, signal_type: str = None) -> List[Dict]:
        """List all available tiny datasets"""
        results = []
        for key, info in self.datasets.items():
            if signal_type is None or info['type'] == signal_type:
                results.append({
                    'id': key,
                    'name': info['name'],
                    'type': info['type'],
                    'size': f"{info['size_mb']} MB",
                    'description': info['description'],
                    'sampling_rate': info.get('sampling_rate', 'N/A'),
                    'source': info.get('source', 'unknown')
                })
        return results
    
    def download_dataset(self, dataset_id: str, max_duration: int = 30) -> Tuple[np.ndarray, float, Dict]:
        """
        Download a tiny dataset
        
        Args:
            dataset_id: ID from registry
            max_duration: Max seconds to load (for large files)
            
        Returns:
            (signal, sampling_rate, metadata)
        """
        if dataset_id not in self.datasets:
            raise ValueError(f"Unknown dataset: {dataset_id}")
        
        info = self.datasets[dataset_id]
        logger.info(f"Downloading {info['name']} ({info['size_mb']} MB)...")
        
        if info['source'] == 'physionet':
            return self._download_physionet_sample(info, max_duration)
        elif info['source'] == 'direct':
            return self._download_direct_url(info, max_duration)
        elif info['source'] == 'generate':
            return self._generate_synthetic(info)
        else:
            raise ValueError(f"Unknown source: {info['source']}")
    
    def _download_physionet_sample(self, info: Dict, max_duration: int) -> Tuple[np.ndarray, float, Dict]:
        """Download sample from PhysioNet"""
        signals = []
        
        for record_name in info.get('records', []):
            try:
                # Download just a small portion
                record = wfdb.rdrecord(
                    record_name,
                    pn_dir='mitdb',
                    sampto=max_duration * info['sampling_rate']  # Limit duration
                )
                signals.append(record.p_signal[:, 0])
                logger.info(f"  Downloaded {record_name}")
            except Exception as e:
                logger.error(f"Failed to download {record_name}: {e}")
        
        if signals:
            combined = np.concatenate(signals)
            metadata = {
                'name': info['name'],
                'records': len(signals),
                'duration': len(combined) / info['sampling_rate'],
                'source': 'PhysioNet'
            }
            return combined, info['sampling_rate'], metadata
        else:
            # Fallback to synthetic
            return self._generate_synthetic(info)
    
    def _download_direct_url(self, info: Dict, max_duration: int) -> Tuple[np.ndarray, float, Dict]:
        """Download from direct URL"""
        try:
            response = requests.get(info['url'], timeout=30)
            response.raise_for_status()
            
            filename = Path(info['url']).name
            
            # Handle different file types
            if filename.endswith('.csv'):
                df = pd.read_csv(io.StringIO(response.text))
                signal = df.iloc[:, 1].values if df.shape[1] > 1 else df.iloc[:, 0].values
                
                # Limit duration
                max_samples = int(max_duration * info['sampling_rate'])
                if len(signal) > max_samples:
                    signal = signal[:max_samples]
                
            elif filename.endswith('.zip'):
                # Handle zip files
                with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                    csv_file = [f for f in z.namelist() if f.endswith('.csv')][0]
                    with z.open(csv_file) as f:
                        df = pd.read_csv(f)
                        signal = df.iloc[:, 1].values if df.shape[1] > 1 else df.iloc[:, 0].values
            else:
                # Assume text file with numbers
                signal = np.loadtxt(io.StringIO(response.text))
            
            metadata = {
                'name': info['name'],
                'source': info['url'],
                'duration': len(signal) / info['sampling_rate']
            }
            
            return signal, info['sampling_rate'], metadata
            
        except Exception as e:
            logger.error(f"Direct download failed: {e}")
            # Fallback to synthetic
            return self._generate_synthetic(info)
    
    def _generate_synthetic(self, info: Dict) -> Tuple[np.ndarray, float, Dict]:
        """Generate synthetic signal"""
        fs = info['sampling_rate']
        duration = 10  # 10 seconds
        t = np.arange(0, duration, 1/fs)
        
        if info['type'] == 'ECG':
            # Simple synthetic ECG
            signal = np.sin(2 * np.pi * 1.2 * t)  # Base rhythm
            for i in range(0, len(t), int(fs/1.2)):
                if i + 50 < len(t):
                    signal[i:i+50] += np.exp(-np.arange(50)/10) * 2
            signal += np.random.normal(0, 0.1, len(signal))
            
        elif info['type'] == 'EMG':
            # Simple synthetic EMG
            signal = np.random.normal(0, 0.1, len(t))
            for i in range(0, len(t), int(fs * 2)):
                if i + int(fs) < len(t):
                    signal[i:i+int(fs)] += np.random.normal(0, 0.5, int(fs))
                    
        elif info['type'] == 'EEG':
            # Simple synthetic EEG
            delta = 0.5 * np.sin(2 * np.pi * 2 * t)
            theta = 0.3 * np.sin(2 * np.pi * 6 * t)
            alpha = 0.8 * np.sin(2 * np.pi * 10 * t)
            signal = delta + theta + alpha
            signal += np.random.normal(0, 0.05, len(signal))
        else:
            signal = np.random.normal(0, 1, len(t))
        
        metadata = {
            'name': f"Synthetic {info['type']}",
            'source': 'generated',
            'duration': duration,
            'synthetic': True
        }
        
        return signal, fs, metadata
    
    def download_all_samples(self) -> Dict[str, Tuple[np.ndarray, float, Dict]]:
        """Download ALL tiny samples (total < 50 MB)"""
        results = {}
        total_size = sum(d['size_mb'] for d in self.datasets.values())
        
        logger.info(f"Downloading ALL samples (total {total_size:.1f} MB)...")
        
        for dataset_id in self.datasets:
            try:
                results[dataset_id] = self.download_dataset(dataset_id)
                logger.info(f"✅ Downloaded {dataset_id}")
            except Exception as e:
                logger.error(f"❌ Failed {dataset_id}: {e}")
        
        return results