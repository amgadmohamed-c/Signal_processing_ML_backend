"""
Machine learning analysis for bio-signals
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import logging
from typing import Dict, Any, Tuple, Optional
from pathlib import Path
from datetime import datetime
import os
import joblib

from .models import MLAnalysis, SignalData, SignalType

logger = logging.getLogger(__name__)

class MLAnalyzer:
    """Machine learning analysis for signal classification"""
    
    def __init__(self):
        self.models = {}  # Dictionary to store models for different signal types
        self.scalers = {}  # Dictionary to store scalers for different signal types
        self.is_trained = False
        self.current_signal_type = None
        self.feature_names = {
            SignalType.ECG: ['Heart Rate', 'HRV RMSSD', 'HRV SDNN'],
            SignalType.EMG: ['Mean RMS', 'Max RMS', 'Activation %', 'Mean Frequency'],
            SignalType.EEG: ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
        }
        
        # ===== Models directory for saving/loading =====
        self.models_dir = Path("saved_models")
        self.models_dir.mkdir(exist_ok=True)
        
    def create_synthetic_dataset(self, signal_type: SignalType, n_samples: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create synthetic dataset based on signal type
        
        Args:
            signal_type: Type of signal (ECG, EMG, EEG)
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (features, labels)
        """
        np.random.seed(42)
        
        if signal_type == SignalType.ECG:
            return self._create_ecg_dataset(n_samples)
        elif signal_type == SignalType.EMG:
            return self._create_emg_dataset(n_samples)
        elif signal_type == SignalType.EEG:
            return self._create_eeg_dataset(n_samples)
        else:
            raise ValueError(f"Unknown signal type: {signal_type}")
    
    def _create_ecg_dataset(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create synthetic ECG dataset with realistic overlap between classes"""
        X = []
        y = []
        
        for i in range(n_samples):
            if np.random.random() > 0.7:  # 30% abnormal
                # Abnormal: tachycardia / arrhythmia — overlaps with high-normal range
                heart_rate = np.random.normal(105, 25)   # was 120,20 — now overlaps normal
                hrv_rmssd  = np.random.normal(25, 18)    # was 20,10
                hrv_sdnn   = np.random.normal(35, 22)    # was 30,15
                label = 1
            else:
                # Normal — wider std so tails reach into abnormal territory
                heart_rate = np.random.normal(75, 18)    # was 75,10
                hrv_rmssd  = np.random.normal(42, 20)    # was 40,15
                hrv_sdnn   = np.random.normal(52, 24)    # was 50,20
                label = 0
            
            X.append([heart_rate, hrv_rmssd, hrv_sdnn])
            y.append(label)
        
        return np.array(X), np.array(y)
    
    def _create_emg_dataset(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create synthetic EMG dataset with realistic class overlap"""
        X = []
        y = []
        
        for i in range(n_samples):
            if np.random.random() > 0.7:  # 30% abnormal (fatigue, spasticity)
                # Abnormal: wider std so it bleeds into normal range
                mean_rms  = np.random.normal(1.2, 0.6)   # was 1.5, 0.5
                max_rms   = np.random.normal(2.0, 0.9)   # was 2.5, 0.8
                activation = np.random.normal(65, 22)    # was 80, 15
                mean_freq  = np.random.normal(50, 18)    # was 40, 10
                label = 1
            else:
                # Normal: wider std
                mean_rms  = np.random.normal(0.6, 0.35)  # was 0.5, 0.2
                max_rms   = np.random.normal(1.1, 0.45)  # was 1.0, 0.3
                activation = np.random.normal(35, 18)    # was 30, 10
                mean_freq  = np.random.normal(75, 22)    # was 80, 15
                label = 0
            
            X.append([mean_rms, max_rms, activation, mean_freq])
            y.append(label)
        
        return np.array(X), np.array(y)
    
    def _create_eeg_dataset(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create synthetic EEG dataset with realistic class overlap"""
        X = []
        y = []
        
        for i in range(n_samples):
            if np.random.random() > 0.7:  # 30% abnormal (seizure, epilepsy)
                # Abnormal: high delta dominance but overlapping with normal
                delta = np.random.normal(52, 18)   # was 60, 15
                theta = np.random.normal(20, 10)
                alpha = np.random.normal(14, 8)    # was 10, 5
                beta  = np.random.normal(10, 6)    # was 8, 4
                gamma = np.random.normal(4, 3)     # was 2, 1
                label = 1
            else:
                # Normal: alpha-dominant but with noise
                delta = np.random.normal(32, 14)   # was 30, 10
                theta = np.random.normal(20, 10)
                alpha = np.random.normal(23, 12)   # was 25, 10
                beta  = np.random.normal(15, 8)    # was 15, 6
                gamma = np.random.normal(10, 6)    # was 10, 4
                label = 0
            
            # Normalize to sum to 100
            total = max(delta + theta + alpha + beta + gamma, 1e-6)
            X.append([delta/total*100, theta/total*100, alpha/total*100, 
                      beta/total*100, gamma/total*100])
            y.append(label)
        
        return np.array(X), np.array(y)
    
    def train_model(self, signal_type: SignalType, X: np.ndarray = None, y: np.ndarray = None, 
                   model_type: str = 'random_forest') -> Dict[str, Any]:
        """
        Train machine learning model for specific signal type
        
        Args:
            signal_type: Type of signal being analyzed
            X: Features (if None, creates synthetic data)
            y: Labels (if None, creates synthetic data)
            model_type: Type of model to train
            
        Returns:
            Dictionary with training results
        """
        # Use synthetic data if none provided
        if X is None or y is None:
            X, y = self.create_synthetic_dataset(signal_type)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create scaler for this signal type
        if signal_type not in self.scalers:
            self.scalers[signal_type] = StandardScaler()
        
        # Scale features
        X_train_scaled = self.scalers[signal_type].fit_transform(X_train)
        X_test_scaled = self.scalers[signal_type].transform(X_test)
        
        # Create model for this signal type
        if signal_type not in self.models:
            if model_type == 'random_forest':
                self.models[signal_type] = RandomForestClassifier(
                    n_estimators=100, 
                    max_depth=10,
                    random_state=42
                )
            elif model_type == 'svm':
                self.models[signal_type] = SVC(kernel='rbf', probability=True, random_state=42)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        self.models[signal_type].fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.models[signal_type].predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # Get feature importance if available
        if hasattr(self.models[signal_type], 'feature_importances_'):
            feature_importance = self.models[signal_type].feature_importances_.tolist()
        else:
            feature_importance = []
        
        # Generate classification report
        report = classification_report(
            y_test, y_pred, 
            target_names=['Normal', 'Abnormal'],
            output_dict=True
        )
        
        self.current_signal_type = signal_type
        self.is_trained = True
        
        # Store results
        self.analysis = MLAnalysis(
            model_type=model_type,
            accuracy=float(accuracy),
            feature_importance=feature_importance,
            confusion_matrix=cm,
            classification_report=str(report)
        )
        
        return {
            'accuracy': float(accuracy),
            'confusion_matrix': cm,
            'feature_importance': feature_importance,
            'classification_report': report,
            'y_test': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'signal_type': signal_type.value,
            'feature_names': self.feature_names.get(signal_type, [])
        }
    
    def extract_features_from_signal(self, signal_data: SignalData) -> Optional[np.ndarray]:
        """
        Extract ML-ready features from signal data
        
        Args:
            signal_data: SignalData object containing analyzed signals
            
        Returns:
            Feature vector for ML prediction or None if insufficient data
        """
        signal_type = signal_data.info.signal_type
        
        if signal_type == SignalType.ECG:
            ecg = signal_data.ecg_analysis
            if ecg and ecg.heart_rate > 0:
                return np.array([ecg.heart_rate, ecg.hrv_rmssd, ecg.hrv_sdnn])
        
        elif signal_type == SignalType.EMG:
            emg = signal_data.emg_analysis
            if emg and hasattr(emg, 'mean_rms') and emg.mean_rms > 0:
                # Get all available EMG features
                features = [
                    emg.mean_rms,
                    emg.max_rms,
                    emg.activation_percentage
                ]
                # Add frequency features if available
                if hasattr(emg, 'mean_frequency') and emg.mean_frequency > 0:
                    features.append(emg.mean_frequency)
                else:
                    features.append(50.0)  # Default value
                return np.array(features)
            else:
                # Return default values if no EMG features
                logger.warning("No EMG features available, using defaults")
                return np.array([0.5, 1.0, 30.0, 50.0])  # Default values
        
        elif signal_type == SignalType.EEG:
            eeg = signal_data.eeg_analysis
            if eeg and eeg.normalized_bands:
                return np.array([
                    eeg.normalized_bands.get('Delta', 0),
                    eeg.normalized_bands.get('Theta', 0),
                    eeg.normalized_bands.get('Alpha', 0),
                    eeg.normalized_bands.get('Beta', 0),
                    eeg.normalized_bands.get('Gamma', 0)
                ])
            else:
                # Return default values if no EEG features
                logger.warning("No EEG features available, using defaults")
                return np.array([30.0, 20.0, 25.0, 15.0, 10.0])
        
        return None
    
    def predict(self, signal_type: SignalType, features: np.ndarray) -> Dict[str, Any]:
        """
        Predict class for new features
        
        Args:
            signal_type: Type of signal being analyzed
            features: Feature vector to classify
            
        Returns:
            Dictionary with prediction results
        """
        if signal_type not in self.models:
            logger.warning(f"No model trained for {signal_type.value}")
            return self._get_default_prediction(signal_type, features)
        
        try:
            # Ensure features is 2D
            if features.ndim == 1:
                features = features.reshape(1, -1)
            
            # Scale features using the appropriate scaler
            features_scaled = self.scalers[signal_type].transform(features)
            
            # Make prediction
            prediction = self.models[signal_type].predict(features_scaled)[0]
            
            # Get probabilities if available
            if hasattr(self.models[signal_type], 'predict_proba'):
                probabilities = self.models[signal_type].predict_proba(features_scaled)[0]
                confidence = float(max(probabilities))
            else:
                confidence = None
            
            return {
                'prediction': 'Abnormal' if prediction == 1 else 'Normal',
                'prediction_code': int(prediction),
                'confidence': confidence,
                'features': features.flatten().tolist()
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return self._get_default_prediction(signal_type, features)
    
    def _get_default_prediction(self, signal_type: SignalType, features: np.ndarray) -> Dict[str, Any]:
        """Get default prediction when model is not available"""
        if signal_type == SignalType.EMG:
            return {
                'prediction': 'Normal (default)',
                'prediction_code': 0,
                'confidence': 0.5,
                'features': features.flatten().tolist() if features is not None else []
            }
        elif signal_type == SignalType.EEG:
            return {
                'prediction': 'Normal (default)',
                'prediction_code': 0,
                'confidence': 0.5,
                'features': features.flatten().tolist() if features is not None else []
            }
        else:
            return {
                'prediction': 'Unknown',
                'prediction_code': -1,
                'confidence': None,
                'features': features.flatten().tolist() if features is not None else []
            }
    
    # ===== NEW: Save Model Method =====
    def save_model(self, signal_type: SignalType, custom_name: str = None) -> str:
        """
        Save trained model to disk
        
        Args:
            signal_type: Type of signal (ECG, EMG, EEG)
            custom_name: Optional custom filename
            
        Returns:
            Path to saved file or None if failed
        """
        if signal_type not in self.models:
            logger.warning(f"No model trained for {signal_type.value} to save")
            return None
        
        try:
            # Create filename
            if custom_name and custom_name.strip():
                # Sanitize filename
                safe_name = "".join(c for c in custom_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
                filename = f"{signal_type.value}_{safe_name}.joblib"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{signal_type.value}_model_{timestamp}.joblib"
            
            filepath = self.models_dir / filename
            
            # Package everything needed to recreate the model
            model_package = {
                'model': self.models[signal_type],
                'scaler': self.scalers[signal_type],
                'feature_names': self.feature_names.get(signal_type, []),
                'signal_type': signal_type.value,
                'metadata': {
                    'trained_date': datetime.now().isoformat(),
                    'scikit_version': joblib.__version__,
                    'n_features': len(self.feature_names.get(signal_type, [])),
                    'classes': ['Normal', 'Abnormal']
                }
            }
            
            # Save to disk
            joblib.dump(model_package, filepath)
            logger.info(f"✅ Model saved to {filepath}")
            
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return None
    
    # ===== NEW: Load Model Method =====
    def load_model(self, signal_type: SignalType, filepath: str = None) -> bool:
        """
        Load a trained model from disk
        
        Args:
            signal_type: Type of signal (ECG, EMG, EEG)
            filepath: Optional specific file to load (if None, loads latest)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if filepath is None:
                # Find latest model for this signal type
                pattern = f"{signal_type.value}_*.joblib"
                model_files = list(self.models_dir.glob(pattern))
                if not model_files:
                    logger.warning(f"No saved model found for {signal_type.value}")
                    return False
                
                # Get most recent
                filepath = max(model_files, key=os.path.getctime)
            else:
                filepath = Path(filepath)
            
            if not filepath.exists():
                logger.error(f"Model file not found: {filepath}")
                return False
            
            # Load from disk
            model_package = joblib.load(filepath)
            
            # Restore to memory
            self.models[signal_type] = model_package['model']
            self.scalers[signal_type] = model_package['scaler']
            
            # Update feature names if available
            if 'feature_names' in model_package:
                self.feature_names[signal_type] = model_package['feature_names']
            
            self.is_trained = True
            self.current_signal_type = signal_type
            
            logger.info(f"✅ Model loaded from {filepath}")
            if 'metadata' in model_package:
                logger.info(f"   Trained: {model_package['metadata'].get('trained_date', 'unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    # ===== NEW: List Saved Models Method =====
    def list_saved_models(self, signal_type: SignalType = None) -> list:
        """List all saved models"""
        if signal_type:
            pattern = f"{signal_type.value}_*.joblib"
            files = list(self.models_dir.glob(pattern))
        else:
            files = list(self.models_dir.glob("*.joblib"))
        
        model_list = []
        for f in sorted(files, key=os.path.getctime, reverse=True):
            size_kb = f.stat().st_size / 1024
            modified = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            model_list.append({
                'name': f.name,
                'path': str(f),
                'size': f"{size_kb:.1f} KB",
                'modified': modified
            })
        
        return model_list
    
    def get_model_info(self, signal_type: SignalType) -> Dict[str, Any]:
        """Get information about the trained model for a signal type"""
        if signal_type not in self.models:
            return {'status': 'not trained', 'signal_type': signal_type.value}
        
        return {
            'status': 'trained',
            'signal_type': signal_type.value,
            'model_type': type(self.models[signal_type]).__name__,
            'feature_names': self.feature_names.get(signal_type, []),
            'n_features': len(self.feature_names.get(signal_type, [])),
            'classes': ['Normal', 'Abnormal']
        }