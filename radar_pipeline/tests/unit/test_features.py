"""
Unit tests for feature extraction.
"""

import unittest
import numpy as np
from radar_pipeline.features import FeatureExtractor, SignalProcessor


class TestSignalProcessor(unittest.TestCase):
    """Test signal processing functions."""
    
    def setUp(self):
        """Setup test fixtures."""
        self.processor = SignalProcessor(sample_rate=1e6)
    
    def test_compute_stft(self):
        """Test STFT computation."""
        # Generate test signal
        t = np.linspace(0, 1, 1000)
        signal = np.exp(2j * np.pi * 100 * t)
        
        f, t, Zxx = self.processor.compute_stft(signal, nperseg=64)
        
        self.assertEqual(Zxx.ndim, 2)
        self.assertGreater(len(f), 0)
        self.assertGreater(len(t), 0)
    
    def test_extract_doppler_features(self):
        """Test Doppler feature extraction."""
        # Generate signal with known Doppler
        t = np.linspace(0, 1, 1000)
        doppler_freq = 100  # Hz
        signal = np.exp(2j * np.pi * doppler_freq * t)
        
        features = self.processor.extract_doppler_features(signal)
        
        self.assertIn('peak_doppler', features)
        self.assertIn('doppler_spread', features)
        self.assertAlmostEqual(features['peak_doppler'], doppler_freq, delta=10)
    
    def test_estimate_snr(self):
        """Test SNR estimation."""
        # Generate signal with noise
        signal_power = 1.0
        noise_power = 0.1
        
        signal = np.sqrt(signal_power) * np.exp(2j * np.pi * 100 * np.linspace(0, 1, 1000))
        noise = np.sqrt(noise_power) * (np.random.randn(1000) + 1j * np.random.randn(1000)) / np.sqrt(2)
        
        noisy_signal = signal + noise
        
        snr = self.processor.estimate_snr(noisy_signal)
        expected_snr = 10 * np.log10(signal_power / noise_power)
        
        self.assertGreater(snr, 0)


class TestFeatureExtractor(unittest.TestCase):
    """Test feature extraction."""
    
    def setUp(self):
        """Setup test fixtures."""
        self.extractor = FeatureExtractor()
    
    def test_extract_iq_features(self):
        """Test IQ feature extraction."""
        iq_samples = np.random.randn(1000) + 1j * np.random.randn(1000)
        
        features = self.extractor.extract_iq_features(iq_samples, include_spectrogram=False)
        
        self.assertIn('mean_amplitude', features)
        self.assertIn('peak_doppler', features)
        self.assertIn('snr_est', features)
        self.assertIn('coherence', features)
    
    def test_segment_iq_data(self):
        """Test IQ data segmentation."""
        iq_samples = np.random.randn(10000) + 1j * np.random.randn(10000)
        
        windows = self.extractor.segment_iq_data(iq_samples, window_size=256, overlap=0.5)
        
        self.assertGreater(len(windows), 0)
        self.assertEqual(len(windows[0]), 256)
    
    def test_create_ml_sample(self):
        """Test ML sample creation."""
        iq_features = {'mean_amplitude': 1.0, 'snr_est': 10.0}
        
        sample = self.extractor.create_ml_sample(
            sortie_id='TEST-001',
            iq_features=iq_features,
            label='fighter'
        )
        
        self.assertIn('sample_id', sample)
        self.assertIn('features', sample)
        self.assertEqual(sample['label'], 'fighter')


if __name__ == '__main__':
    unittest.main()
