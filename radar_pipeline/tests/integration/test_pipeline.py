"""
Integration tests for end-to-end pipeline.
"""

import unittest
import tempfile
from pathlib import Path
import numpy as np

from radar_pipeline.synthetic import SyntheticDataGenerator
from radar_pipeline.parsers import IQParser, TrackParser
from radar_pipeline.features import FeatureExtractor, FeatureStore
from radar_pipeline.synthetic import LabelGenerator


class TestEndToEndPipeline(unittest.TestCase):
    """Test complete pipeline from data generation to features."""
    
    def setUp(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.data_dir = self.temp_dir / "data"
        self.data_dir.mkdir()
    
    def test_synthetic_to_features(self):
        """Test: Generate synthetic data -> Parse -> Extract features -> Store."""
        
        # Step 1: Generate synthetic sortie
        generator = SyntheticDataGenerator(self.data_dir)
        files = generator.generate_sortie("TEST-001", num_targets=3, duration_sec=10.0)
        
        self.assertTrue(files['iq_file'].exists())
        self.assertTrue(files['track_file'].exists())
        
        # Step 2: Parse IQ data
        iq_parser = IQParser()
        iq_data = iq_parser.parse(files['iq_file'])
        
        self.assertIn('iq_samples', iq_data)
        self.assertGreater(len(iq_data['iq_samples']), 0)
        
        # Step 3: Parse track data
        track_parser = TrackParser()
        track_data = track_parser.parse(files['track_file'])
        
        self.assertGreater(track_data['num_tracks'], 0)
        
        # Step 4: Extract features
        feature_extractor = FeatureExtractor()
        
        # Extract from IQ windows
        windows = feature_extractor.segment_iq_data(iq_data['iq_samples'], window_size=256)
        samples = feature_extractor.extract_features_from_windows(windows[:10], sortie_id="TEST-001")
        
        self.assertGreater(len(samples), 0)
        
        # Step 5: Add labels
        import json
        with open(files['ground_truth'], 'r') as f:
            ground_truth = json.load(f)
        
        label_generator = LabelGenerator()
        labeled_samples = label_generator.assign_labels_to_samples(
            samples, strategy='synthetic', ground_truth=ground_truth
        )
        
        self.assertEqual(len(labeled_samples), len(samples))
        
        # Step 6: Store features
        feature_store = FeatureStore(self.temp_dir / "feature_store")
        saved_path = feature_store.save_features(labeled_samples, dataset_name="test_dataset")
        
        self.assertIsNotNone(saved_path)
        
        # Step 7: Load features
        loaded_df = feature_store.load_features("test_dataset")
        
        self.assertGreater(len(loaded_df), 0)


class TestAPIIntegration(unittest.TestCase):
    """Test API client integration."""
    
    def test_mock_api_client(self):
        """Test API client with mock server."""
        from radar_pipeline.api_client import AlgorithmAPIClient
        
        # Note: This requires mock server to be running
        # In practice, would use pytest fixtures to start/stop server
        
        client = AlgorithmAPIClient(base_url='http://localhost:8080')
        
        # Check if mock server is available
        is_healthy = client.health_check()
        
        if is_healthy:
            # Test compute intermediate
            response = client.compute_intermediate(
                sortie_id='TEST-001',
                sample_id='sample-001',
                input_type='iq_window',
                input_reference='/data/test',
                parameters={'stft_nfft': 1024}
            )
            
            self.assertEqual(response['sample_id'], 'sample-001')
            self.assertIn('detections', response)


if __name__ == '__main__':
    unittest.main()
