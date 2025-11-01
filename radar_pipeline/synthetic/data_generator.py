"""
Synthetic data generator for creating realistic radar sortie files.

Generates IQ data, SP metadata, and track tables for testing.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import json
import logging
from datetime import datetime, timedelta

from .target_simulator import TargetSimulator, TargetType

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """
    Generate synthetic radar sortie data for development and testing.
    
    Creates:
    - IQ binary files
    - SP metadata files
    - Track table files
    - Ground truth labels
    """
    
    def __init__(self, output_dir: Path, sample_rate: float = 1e6, carrier_freq: float = 10e9):
        """
        Initialize synthetic data generator.
        
        Args:
            output_dir: Directory to save generated files
            sample_rate: IQ sampling rate in Hz
            carrier_freq: Carrier frequency in Hz
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sample_rate = sample_rate
        self.carrier_freq = carrier_freq
        self.target_simulator = TargetSimulator(sample_rate, carrier_freq)
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def generate_sortie(self, sortie_id: str,
                       num_targets: int = 5,
                       duration_sec: float = 60.0,
                       target_mix: Optional[Dict[str, float]] = None) -> Dict[str, Path]:
        """
        Generate a complete sortie with IQ, SP, and track files.
        
        Args:
            sortie_id: Unique sortie identifier
            num_targets: Number of targets to simulate
            duration_sec: Duration of sortie in seconds
            target_mix: Distribution of target types (defaults to balanced mix)
            
        Returns:
            Dictionary of file paths
        """
        self.logger.info(f"Generating sortie {sortie_id} with {num_targets} targets")
        
        # Create sortie directory
        sortie_dir = self.output_dir / sortie_id
        sortie_dir.mkdir(exist_ok=True)
        
        # Default target mix
        if target_mix is None:
            target_mix = {
                'fighter': 0.25,
                'helicopter': 0.20,
                'airliner': 0.15,
                'drone': 0.15,
                'bird': 0.10,
                'clutter': 0.10,
                'false_alarm': 0.05
            }
        
        # Generate targets
        targets = self._generate_target_specifications(num_targets, target_mix)
        
        # Generate IQ data
        iq_path = self._generate_iq_file(sortie_dir, sortie_id, targets, duration_sec)
        
        # Generate SP metadata
        sp_path = self._generate_sp_file(sortie_dir, sortie_id, targets)
        
        # Generate track data
        track_path = self._generate_track_file(sortie_dir, sortie_id, targets, duration_sec)
        
        # Generate ground truth
        gt_path = self._generate_ground_truth(sortie_dir, sortie_id, targets)
        
        files = {
            'iq_file': iq_path,
            'sp_file': sp_path,
            'track_file': track_path,
            'ground_truth': gt_path,
            'sortie_dir': sortie_dir
        }
        
        self.logger.info(f"Generated sortie files in {sortie_dir}")
        return files
    
    def _generate_target_specifications(self, num_targets: int,
                                       target_mix: Dict[str, float]) -> List[Dict[str, Any]]:
        """Generate target specifications."""
        targets = []
        
        # Sample target types according to mix
        target_types = list(target_mix.keys())
        probabilities = list(target_mix.values())
        
        for i in range(num_targets):
            target_type = np.random.choice(target_types, p=probabilities)
            
            # Generate realistic parameters based on type
            if target_type == 'fighter':
                velocity = np.random.uniform(150, 300)  # m/s
                range_m = np.random.uniform(5000, 50000)
                snr_db = np.random.uniform(15, 30)
                rcs = np.random.uniform(3, 7)
            elif target_type == 'helicopter':
                velocity = np.random.uniform(30, 100)
                range_m = np.random.uniform(2000, 20000)
                snr_db = np.random.uniform(10, 25)
                rcs = np.random.uniform(1, 3)
            elif target_type == 'airliner':
                velocity = np.random.uniform(200, 250)
                range_m = np.random.uniform(10000, 100000)
                snr_db = np.random.uniform(20, 35)
                rcs = np.random.uniform(15, 25)
            elif target_type == 'drone':
                velocity = np.random.uniform(5, 30)
                range_m = np.random.uniform(500, 5000)
                snr_db = np.random.uniform(0, 15)
                rcs = np.random.uniform(0.001, 0.1)
            elif target_type == 'bird':
                velocity = np.random.uniform(5, 20)
                range_m = np.random.uniform(100, 2000)
                snr_db = np.random.uniform(-5, 10)
                rcs = np.random.uniform(0.0001, 0.01)
            elif target_type == 'clutter':
                velocity = np.random.uniform(-5, 5)
                range_m = np.random.uniform(1000, 30000)
                snr_db = np.random.uniform(5, 20)
                rcs = 1.0
            else:  # false_alarm
                velocity = np.random.uniform(-10, 10)
                range_m = np.random.uniform(1000, 50000)
                snr_db = np.random.uniform(-10, 5)
                rcs = 0.01
            
            # Azimuth and elevation
            azimuth = np.random.uniform(-180, 180)
            elevation = np.random.uniform(-20, 20)
            
            target = {
                'target_id': f"T{i:03d}",
                'type': target_type,
                'velocity': velocity,
                'range_m': range_m,
                'snr_db': snr_db,
                'rcs': rcs,
                'azimuth': azimuth,
                'elevation': elevation
            }
            
            targets.append(target)
        
        return targets
    
    def _generate_iq_file(self, sortie_dir: Path, sortie_id: str,
                         targets: List[Dict[str, Any]], duration_sec: float) -> Path:
        """Generate IQ binary file."""
        num_samples = int(duration_sec * self.sample_rate)
        
        # Initialize with noise
        iq_data = (np.random.randn(num_samples) + 1j * np.random.randn(num_samples)) / np.sqrt(2)
        iq_data *= 0.1  # Low background noise
        
        # Add target signals (distributed throughout duration)
        samples_per_target = num_samples // len(targets)
        
        for idx, target in enumerate(targets):
            start_idx = idx * samples_per_target
            end_idx = min(start_idx + samples_per_target, num_samples)
            segment_length = end_idx - start_idx
            
            # Generate target signal
            target_type = TargetType(target['type'])
            signal, _ = self.target_simulator.simulate_target(
                target_type=target_type,
                num_samples=segment_length,
                snr_db=target['snr_db'],
                velocity=target['velocity'],
                range_m=target['range_m']
            )
            
            iq_data[start_idx:end_idx] += signal
        
        # Save to binary file
        iq_path = sortie_dir / f"{sortie_id}_iq.bin"
        iq_data.astype(np.complex64).tofile(iq_path)
        
        self.logger.info(f"Generated IQ file: {iq_path} ({num_samples} samples)")
        return iq_path
    
    def _generate_sp_file(self, sortie_dir: Path, sortie_id: str,
                         targets: List[Dict[str, Any]]) -> Path:
        """Generate SP metadata file."""
        sp_data = {
            'sortie_id': sortie_id,
            'sensor_type': 'airborne_radar',
            'sample_rate': self.sample_rate,
            'carrier_freq': self.carrier_freq,
            'timestamp': datetime.now().isoformat(),
            'num_targets_detected': len(targets),
            'processing_parameters': {
                'fft_size': 1024,
                'window_type': 'hann',
                'cfar_threshold': 1.5,
                'detection_threshold_db': 10.0
            }
        }
        
        sp_path = sortie_dir / f"{sortie_id}_sp.json"
        with open(sp_path, 'w') as f:
            json.dump(sp_data, f, indent=2)
        
        self.logger.info(f"Generated SP file: {sp_path}")
        return sp_path
    
    def _generate_track_file(self, sortie_dir: Path, sortie_id: str,
                            targets: List[Dict[str, Any]], duration_sec: float) -> Path:
        """Generate track table file."""
        tracks = []
        
        base_time = datetime.now()
        
        for target in targets:
            # Generate track history (multiple detections per target)
            num_detections = np.random.randint(5, 20)
            
            for det_idx in range(num_detections):
                # Time progression
                time_offset = (det_idx / num_detections) * duration_sec
                timestamp = (base_time + timedelta(seconds=time_offset)).isoformat()
                
                # Position with some variation
                range_var = target['range_m'] + np.random.normal(0, target['range_m'] * 0.02)
                azimuth_var = target['azimuth'] + np.random.normal(0, 1.0)
                elevation_var = target['elevation'] + np.random.normal(0, 0.5)
                
                # Velocity with variation
                velocity_var = target['velocity'] + np.random.normal(0, target['velocity'] * 0.05)
                
                track_entry = {
                    'track_id': target['target_id'],
                    'timestamp': timestamp,
                    'range': range_var,
                    'azimuth': azimuth_var,
                    'elevation': elevation_var,
                    'range_rate': velocity_var,
                    'azimuth_rate': np.random.normal(0, 0.1),
                    'elevation_rate': np.random.normal(0, 0.05),
                    'snr': target['snr_db'] + np.random.normal(0, 2),
                    'rcs': target['rcs'],
                    'detection_confidence': min(0.99, max(0.5, (target['snr_db'] + 10) / 50))
                }
                
                tracks.append(track_entry)
        
        # Create DataFrame and save
        df = pd.DataFrame(tracks)
        df = df.sort_values(['track_id', 'timestamp'])
        
        track_path = sortie_dir / f"{sortie_id}_tracks.csv"
        df.to_csv(track_path, index=False)
        
        self.logger.info(f"Generated track file: {track_path} ({len(df)} detections)")
        return track_path
    
    def _generate_ground_truth(self, sortie_dir: Path, sortie_id: str,
                              targets: List[Dict[str, Any]]) -> Path:
        """Generate ground truth labels."""
        gt_data = {
            'sortie_id': sortie_id,
            'targets': targets,
            'num_targets': len(targets),
            'generated_at': datetime.now().isoformat()
        }
        
        gt_path = sortie_dir / f"{sortie_id}_ground_truth.json"
        with open(gt_path, 'w') as f:
            json.dump(gt_data, f, indent=2)
        
        return gt_path
    
    def generate_dataset(self, num_sorties: int = 10,
                        targets_per_sortie: int = 5) -> Path:
        """
        Generate a full dataset of multiple sorties.
        
        Args:
            num_sorties: Number of sorties to generate
            targets_per_sortie: Average targets per sortie
            
        Returns:
            Path to dataset directory
        """
        self.logger.info(f"Generating dataset with {num_sorties} sorties")
        
        dataset_manifest = []
        
        for i in range(num_sorties):
            sortie_id = f"SRT-{datetime.now().strftime('%Y%m%d')}-{i:04d}"
            num_targets = max(1, int(np.random.normal(targets_per_sortie, targets_per_sortie * 0.3)))
            
            files = self.generate_sortie(sortie_id, num_targets=num_targets)
            dataset_manifest.append({
                'sortie_id': sortie_id,
                'files': {k: str(v) for k, v in files.items()}
            })
        
        # Save manifest
        manifest_path = self.output_dir / 'dataset_manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump(dataset_manifest, f, indent=2)
        
        self.logger.info(f"Generated dataset manifest: {manifest_path}")
        return self.output_dir
