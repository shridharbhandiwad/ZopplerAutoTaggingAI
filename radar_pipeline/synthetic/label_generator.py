"""
Label generation strategies for radar data.

Provides synthetic, heuristic, and weak labeling approaches.
"""

import numpy as np
from typing import Dict, Any, List, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class LabelSource(Enum):
    """Label source types."""
    SYNTHETIC = "synthetic"
    HEURISTIC = "heuristic"
    HUMAN = "human"
    WEAK = "weak"
    UNKNOWN = "unknown"


class LabelGenerator:
    """
    Generate labels for radar targets using various strategies.
    
    Strategies:
    - Synthetic: From simulated ground truth
    - Heuristic: Rule-based from observable features
    - Weak: Probabilistic labels from weak supervisors
    """
    
    def __init__(self):
        """Initialize label generator."""
        self.logger = logging.getLogger(self.__class__.__name__)
        self.label_schema = [
            'fighter',
            'helicopter',
            'airliner',
            'drone',
            'bird',
            'clutter',
            'false_alarm',
            'unknown'
        ]
    
    def generate_synthetic_label(self, ground_truth: Dict[str, Any]) -> str:
        """
        Generate label from ground truth (for synthetic data).
        
        Args:
            ground_truth: Ground truth dictionary with target type
            
        Returns:
            Target label
        """
        return ground_truth.get('type', 'unknown')
    
    def generate_heuristic_label(self, features: Dict[str, Any]) -> tuple[str, float]:
        """
        Generate label using heuristic rules from features.
        
        Args:
            features: Extracted feature dictionary
            
        Returns:
            Tuple of (label, confidence)
        """
        # Extract key features
        velocity = features.get('mean_velocity', features.get('peak_doppler', 0))
        snr = features.get('snr_est', features.get('mean_snr', 0))
        rcs_proxy = features.get('mean_power', 0)
        doppler_spread = features.get('doppler_spread', 0)
        coherence = features.get('coherence', 1.0)
        
        # Convert velocity to m/s if it's Doppler
        if abs(velocity) < 100:  # Assume it's Doppler in Hz
            wavelength = 0.03  # Approximate for X-band
            velocity = abs(velocity) * wavelength / 2
        else:
            velocity = abs(velocity)
        
        # Heuristic rules
        confidence = 0.5  # Base confidence
        
        # Rule 1: Low SNR, likely clutter or false alarm
        if snr < 5:
            if velocity < 10:
                return 'clutter', 0.7
            else:
                return 'false_alarm', 0.6
        
        # Rule 2: Very low velocity, likely clutter
        if velocity < 5:
            return 'clutter', 0.8
        
        # Rule 3: Very low RCS and velocity, likely bird or drone
        if rcs_proxy < 0.1:
            if velocity < 20:
                if doppler_spread > 5:  # Flapping signature
                    return 'bird', 0.7
                else:
                    return 'drone', 0.6
            else:
                return 'bird', 0.6
        
        # Rule 4: High micro-Doppler spread, likely helicopter
        if doppler_spread > 20 and 30 < velocity < 120:
            return 'helicopter', 0.75
        
        # Rule 5: High velocity, likely fighter
        if velocity > 150:
            if snr > 15:
                return 'fighter', 0.8
            else:
                return 'fighter', 0.6
        
        # Rule 6: Very high RCS, likely airliner
        if rcs_proxy > 10 and 150 < velocity < 300:
            return 'airliner', 0.75
        
        # Rule 7: Moderate values, check other indicators
        if 50 < velocity < 150:
            if snr > 20:
                return 'helicopter', 0.6
            else:
                return 'fighter', 0.5
        
        # Default: unknown
        return 'unknown', 0.3
    
    def generate_weak_labels(self, features: Dict[str, Any],
                           num_labelers: int = 3) -> tuple[str, float]:
        """
        Generate weak labels from multiple weak supervisors.
        
        Args:
            features: Feature dictionary
            num_labelers: Number of weak labelers to simulate
            
        Returns:
            Tuple of (consensus label, confidence)
        """
        votes = []
        
        # Simulate multiple weak labelers with different strategies
        for i in range(num_labelers):
            # Add noise to features to simulate different perspectives
            noisy_features = features.copy()
            for key in noisy_features:
                if isinstance(noisy_features[key], (int, float)):
                    noise_factor = 1 + np.random.normal(0, 0.1)
                    noisy_features[key] = noisy_features[key] * noise_factor
            
            # Get heuristic label
            label, conf = self.generate_heuristic_label(noisy_features)
            votes.append((label, conf))
        
        # Aggregate votes
        label_counts = {}
        weighted_counts = {}
        
        for label, conf in votes:
            label_counts[label] = label_counts.get(label, 0) + 1
            weighted_counts[label] = weighted_counts.get(label, 0) + conf
        
        # Get consensus
        consensus_label = max(weighted_counts, key=weighted_counts.get)
        
        # Compute confidence based on agreement
        agreement = label_counts[consensus_label] / num_labelers
        avg_confidence = weighted_counts[consensus_label] / label_counts[consensus_label]
        
        final_confidence = agreement * avg_confidence
        
        return consensus_label, final_confidence
    
    def assign_labels_to_samples(self, samples: List[Dict[str, Any]],
                                 strategy: str = 'heuristic',
                                 ground_truth: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Assign labels to a list of samples.
        
        Args:
            samples: List of sample dictionaries
            strategy: Labeling strategy ('synthetic', 'heuristic', 'weak')
            ground_truth: Ground truth data (for synthetic strategy)
            
        Returns:
            Samples with labels added
        """
        labeled_samples = []
        
        for sample in samples:
            features = sample.get('features', {})
            
            if strategy == 'synthetic' and ground_truth:
                # Find matching ground truth
                sample_id = sample.get('sample_id')
                track_id = features.get('track_id')
                
                # Look up in ground truth
                label = self._lookup_ground_truth(track_id, ground_truth)
                label_source = LabelSource.SYNTHETIC.value
                confidence = 1.0
                
            elif strategy == 'heuristic':
                label, confidence = self.generate_heuristic_label(features)
                label_source = LabelSource.HEURISTIC.value
                
            elif strategy == 'weak':
                label, confidence = self.generate_weak_labels(features)
                label_source = LabelSource.WEAK.value
                
            else:
                label = 'unknown'
                label_source = LabelSource.UNKNOWN.value
                confidence = 0.0
            
            # Update sample
            sample['label'] = label
            sample['label_source'] = label_source
            sample['label_confidence'] = confidence
            
            labeled_samples.append(sample)
        
        self.logger.info(f"Assigned labels to {len(labeled_samples)} samples using {strategy} strategy")
        
        return labeled_samples
    
    def _lookup_ground_truth(self, track_id: Optional[str],
                            ground_truth: Dict[str, Any]) -> str:
        """Look up label from ground truth."""
        if not track_id or 'targets' not in ground_truth:
            return 'unknown'
        
        for target in ground_truth['targets']:
            if target.get('target_id') == track_id:
                return target.get('type', 'unknown')
        
        return 'unknown'
    
    def get_label_schema(self) -> List[str]:
        """Get the label schema."""
        return self.label_schema
    
    def compute_label_distribution(self, samples: List[Dict[str, Any]]) -> Dict[str, int]:
        """
        Compute label distribution across samples.
        
        Args:
            samples: List of labeled samples
            
        Returns:
            Dictionary of label counts
        """
        distribution = {label: 0 for label in self.label_schema}
        
        for sample in samples:
            label = sample.get('label', 'unknown')
            if label in distribution:
                distribution[label] += 1
            else:
                distribution['unknown'] += 1
        
        return distribution
