"""
Feature extraction from parsed radar data.

Combines signal processing and track features into ML-ready format.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging
import uuid

from .signal_processing import SignalProcessor

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Extract and engineer features from radar data for ML/DL models.
    
    Features include:
    - IQ-based: amplitude, phase, power, SNR
    - Spectral: Doppler, frequency content, spectrograms
    - Track-based: position, velocity, acceleration, dwell count
    - Quality: coherence, detection confidence
    """
    
    def __init__(self, sample_rate: float = 1e6, window_size: int = 256):
        """
        Initialize feature extractor.
        
        Args:
            sample_rate: IQ sampling rate in Hz
            window_size: Default window size for segmentation
        """
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.signal_processor = SignalProcessor(sample_rate)
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def extract_iq_features(self, iq_samples: np.ndarray,
                           include_spectrogram: bool = True) -> Dict[str, Any]:
        """
        Extract features from IQ samples.
        
        Args:
            iq_samples: Complex IQ samples
            include_spectrogram: Whether to compute spectrogram
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Amplitude features
        amp_features = self.signal_processor.extract_amplitude_features(iq_samples)
        features.update(amp_features)
        
        # Phase features
        phase = np.angle(iq_samples)
        unwrapped_phase = self.signal_processor.unwrap_phase(iq_samples)
        features['mean_phase'] = float(np.mean(phase))
        features['phase_variance'] = float(np.var(phase))
        features['phase_range'] = float(np.ptp(unwrapped_phase))
        
        # Doppler features
        doppler_features = self.signal_processor.extract_doppler_features(iq_samples)
        features.update(doppler_features)
        
        # SNR estimation
        features['snr_est'] = self.signal_processor.estimate_snr(iq_samples)
        
        # Coherence
        features['coherence'] = self.signal_processor.compute_coherence(iq_samples)
        
        # Spectrogram (store reference, not full data)
        if include_spectrogram:
            f, t, Sxx = self.signal_processor.compute_spectrogram(iq_samples, nperseg=self.window_size)
            features['spectrogram_shape'] = Sxx.shape
            features['spectrogram_mean'] = float(np.mean(Sxx))
            features['spectrogram_max'] = float(np.max(Sxx))
        
        return features
    
    def extract_track_features(self, track_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract features from track data.
        
        Args:
            track_data: Track dictionary from TrackParser
            
        Returns:
            Dictionary of track features
        """
        features = {}
        
        # Basic track properties
        features['track_id'] = track_data['track_id']
        features['num_detections'] = track_data['num_detections']
        features['dwell_count'] = track_data['num_detections']  # Alias
        
        # Time features
        if 'start_time' in track_data and track_data['start_time'] is not None:
            features['start_time'] = track_data['start_time']
            features['end_time'] = track_data['end_time']
            features['track_duration'] = track_data['end_time'] - track_data['start_time']
        
        # Position features
        if 'position_history' in track_data:
            pos_history = track_data['position_history']
            features['mean_range'] = float(np.mean(pos_history[:, 0]))
            features['mean_azimuth'] = float(np.mean(pos_history[:, 1]))
            
            if pos_history.shape[1] >= 3:
                features['mean_elevation'] = float(np.mean(pos_history[:, 2]))
            
            # Position variance
            features['range_variance'] = float(np.var(pos_history[:, 0]))
            features['azimuth_variance'] = float(np.var(pos_history[:, 1]))
        
        # Velocity features
        if 'velocity_history' in track_data:
            vel_history = track_data['velocity_history']
            velocity_magnitude = np.linalg.norm(vel_history, axis=1)
            
            features['mean_velocity'] = float(np.mean(velocity_magnitude))
            features['max_velocity'] = float(np.max(velocity_magnitude))
            features['velocity_variance'] = float(np.var(velocity_magnitude))
            
            # Acceleration (derivative of velocity)
            if len(velocity_magnitude) > 1:
                acceleration = np.diff(velocity_magnitude)
                features['mean_acceleration'] = float(np.mean(np.abs(acceleration)))
                features['max_acceleration'] = float(np.max(np.abs(acceleration)))
        
        # Statistics from track
        if 'statistics' in track_data:
            stats = track_data['statistics']
            features.update({f'track_{k}': v for k, v in stats.items()})
        
        return features
    
    def create_ml_sample(self,
                        sample_id: Optional[str] = None,
                        sortie_id: str = "unknown",
                        timestamp: Optional[str] = None,
                        iq_features: Optional[Dict[str, Any]] = None,
                        track_features: Optional[Dict[str, Any]] = None,
                        label: Optional[str] = None,
                        label_source: str = "unknown",
                        metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create a unified ML sample in the standard schema.
        
        Args:
            sample_id: Unique sample identifier (auto-generated if None)
            sortie_id: Sortie file identifier
            timestamp: ISO8601 timestamp
            iq_features: Extracted IQ features
            track_features: Extracted track features
            label: Target label
            label_source: Source of label (synthetic/heuristic/human)
            metadata: Additional metadata
            
        Returns:
            Unified ML sample dictionary
        """
        if sample_id is None:
            sample_id = str(uuid.uuid4())
        
        sample = {
            'sample_id': sample_id,
            'sortie_id': sortie_id,
            'timestamp': timestamp or pd.Timestamp.now().isoformat(),
            'sensor_type': 'airborne_radar',
            'features': {},
            'label': label,
            'label_source': label_source,
            'metadata': metadata or {}
        }
        
        # Merge features
        if iq_features:
            sample['features'].update(iq_features)
        
        if track_features:
            sample['features'].update(track_features)
        
        return sample
    
    def segment_iq_data(self, iq_samples: np.ndarray,
                       window_size: Optional[int] = None,
                       overlap: float = 0.5) -> List[np.ndarray]:
        """
        Segment IQ data into windows for ML processing.
        
        Args:
            iq_samples: Full IQ sample array
            window_size: Size of each window (uses default if None)
            overlap: Overlap fraction (0 to 1)
            
        Returns:
            List of IQ windows
        """
        if window_size is None:
            window_size = self.window_size
        
        hop_size = int(window_size * (1 - overlap))
        
        windows = []
        start = 0
        
        while start + window_size <= len(iq_samples):
            window = iq_samples[start:start + window_size]
            windows.append(window)
            start += hop_size
        
        self.logger.info(f"Segmented {len(iq_samples)} samples into {len(windows)} windows")
        
        return windows
    
    def extract_features_from_windows(self, iq_windows: List[np.ndarray],
                                     sortie_id: str = "unknown") -> List[Dict[str, Any]]:
        """
        Extract features from multiple IQ windows.
        
        Args:
            iq_windows: List of IQ sample windows
            sortie_id: Sortie identifier
            
        Returns:
            List of ML samples with features
        """
        samples = []
        
        for idx, window in enumerate(iq_windows):
            # Extract features
            features = self.extract_iq_features(window, include_spectrogram=False)
            
            # Create ML sample
            sample = self.create_ml_sample(
                sortie_id=sortie_id,
                iq_features=features,
                metadata={'window_index': idx, 'window_size': len(window)}
            )
            
            samples.append(sample)
        
        return samples
    
    def normalize_features(self, samples: List[Dict[str, Any]],
                          feature_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Normalize features across samples.
        
        Args:
            samples: List of ML samples
            feature_names: Specific features to normalize (all numeric if None)
            
        Returns:
            Samples with normalized features
        """
        if not samples:
            return samples
        
        # Extract features into DataFrame
        features_list = [s['features'] for s in samples]
        df = pd.DataFrame(features_list)
        
        # Select numeric columns
        if feature_names is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        else:
            numeric_cols = [c for c in feature_names if c in df.columns]
        
        # Normalize (z-score)
        for col in numeric_cols:
            mean = df[col].mean()
            std = df[col].std()
            
            if std > 0:
                df[col] = (df[col] - mean) / std
        
        # Update samples
        normalized_samples = []
        for idx, sample in enumerate(samples):
            sample_copy = sample.copy()
            sample_copy['features'] = df.iloc[idx].to_dict()
            normalized_samples.append(sample_copy)
        
        self.logger.info(f"Normalized {len(numeric_cols)} features across {len(samples)} samples")
        
        return normalized_samples
