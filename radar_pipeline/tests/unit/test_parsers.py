"""
Unit tests for data parsers.
"""

import unittest
import numpy as np
import tempfile
from pathlib import Path
import json
import pandas as pd

from radar_pipeline.parsers import IQParser, SPParser, TrackParser
from radar_pipeline.parsers.base_parser import ParserConfig


class TestIQParser(unittest.TestCase):
    """Test IQ parser."""
    
    def setUp(self):
        """Setup test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config = ParserConfig(byte_order='little')
        self.parser = IQParser(self.config)
    
    def test_parse_complex64(self):
        """Test parsing complex64 IQ data."""
        # Create synthetic IQ data
        iq_data = np.random.randn(1000) + 1j * np.random.randn(1000)
        iq_file = self.temp_dir / "test_iq.bin"
        iq_data.astype(np.complex64).tofile(iq_file)
        
        # Parse
        result = self.parser.parse(iq_file)
        
        # Assertions
        self.assertIn('iq_samples', result)
        self.assertEqual(len(result['iq_samples']), 1000)
        self.assertTrue(np.iscomplexobj(result['iq_samples']))
    
    def test_validate(self):
        """Test data validation."""
        valid_data = {
            'iq_samples': np.array([1+1j, 2+2j]),
            'sample_rate': 1e6,
            'num_samples': 2
        }
        
        self.assertTrue(self.parser.validate(valid_data))


class TestSPParser(unittest.TestCase):
    """Test SP metadata parser."""
    
    def setUp(self):
        """Setup test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.parser = SPParser()
    
    def test_parse_json(self):
        """Test parsing JSON SP file."""
        sp_data = {
            'sample_rate': 1e6,
            'carrier_freq': 10e9,
            'processing_params': {
                'fft_size': 1024
            }
        }
        
        sp_file = self.temp_dir / "test_sp.json"
        with open(sp_file, 'w') as f:
            json.dump(sp_data, f)
        
        result = self.parser.parse(sp_file)
        
        self.assertIn('sp_data', result)
        self.assertEqual(result['format'], 'json')
    
    def test_parse_csv(self):
        """Test parsing CSV SP file."""
        df = pd.DataFrame({
            'param1': [1, 2, 3],
            'param2': [4, 5, 6]
        })
        
        csv_file = self.temp_dir / "test_sp.csv"
        df.to_csv(csv_file, index=False)
        
        result = self.parser.parse(csv_file)
        
        self.assertIn('sp_data', result)
        self.assertEqual(len(result['sp_data']), 3)


class TestTrackParser(unittest.TestCase):
    """Test track data parser."""
    
    def setUp(self):
        """Setup test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.parser = TrackParser()
    
    def test_parse_tracks(self):
        """Test parsing track CSV file."""
        track_data = {
            'track_id': ['T001', 'T001', 'T002'],
            'timestamp': ['2025-01-01T00:00:00', '2025-01-01T00:00:01', '2025-01-01T00:00:00'],
            'range': [10000, 10100, 15000],
            'azimuth': [45, 46, 90],
            'elevation': [10, 11, 5],
            'range_rate': [100, 100, 150],
            'azimuth_rate': [0.1, 0.1, 0.2],
            'elevation_rate': [0.0, 0.0, 0.0],
            'snr': [15, 16, 12]
        }
        
        df = pd.DataFrame(track_data)
        track_file = self.temp_dir / "test_tracks.csv"
        df.to_csv(track_file, index=False)
        
        result = self.parser.parse(track_file)
        
        self.assertIn('tracks', result)
        self.assertEqual(result['num_tracks'], 2)
        self.assertIn('T001', result['tracks'])
        self.assertIn('T002', result['tracks'])


if __name__ == '__main__':
    unittest.main()
