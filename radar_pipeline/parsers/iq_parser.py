"""
IQ (In-phase/Quadrature) data parser for radar signal processing.

Handles binary IQ sample files with configurable formats.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import struct
import logging

from .base_parser import BaseParser, ParserConfig

logger = logging.getLogger(__name__)


class IQParser(BaseParser):
    """
    Parser for IQ radar data files.
    
    Supports various binary formats with configurable:
    - Data types (int16, float32, complex64, etc.)
    - Byte ordering (little/big endian)
    - Header structures
    - Interleaved vs separate I/Q channels
    """
    
    def __init__(self, config: Optional[ParserConfig] = None):
        super().__init__(config)
        self.sample_rate = self.config.custom_params.get('sample_rate', 1e6)
        self.center_freq = self.config.custom_params.get('center_freq', 10e9)
        self.dtype = self.config.custom_params.get('dtype', 'complex64')
        self.interleaved = self.config.custom_params.get('interleaved', True)
        self.samples_per_pulse = self.config.custom_params.get('samples_per_pulse', 1024)
    
    def parse(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse IQ binary file.
        
        Args:
            file_path: Path to IQ data file
            
        Returns:
            Dictionary with IQ samples, metadata, and format info
        """
        if not file_path.exists():
            raise FileNotFoundError(f"IQ file not found: {file_path}")
        
        file_size = file_path.stat().st_size
        self.logger.info(f"Parsing IQ file: {file_path.name} ({file_size} bytes)")
        
        # Read binary data
        with open(file_path, 'rb') as f:
            # Skip header if specified
            if self.config.header_size > 0:
                header_bytes = f.read(self.config.header_size)
                self._metadata['header'] = self._parse_header(header_bytes)
            
            # Read IQ samples
            raw_data = f.read()
        
        # Parse IQ samples based on format
        iq_samples = self._parse_iq_samples(raw_data)
        
        # Extract metadata
        num_samples = len(iq_samples)
        duration = num_samples / self.sample_rate
        
        parsed_data = {
            'iq_samples': iq_samples,
            'sample_rate': self.sample_rate,
            'center_freq': self.center_freq,
            'num_samples': num_samples,
            'duration': duration,
            'dtype': str(iq_samples.dtype),
            'file_path': str(file_path),
            'file_size': file_size,
            'metadata': self._metadata
        }
        
        self._parsed_data = parsed_data
        self._log_parse_info(file_path, num_samples)
        
        return parsed_data
    
    def _parse_iq_samples(self, raw_data: bytes) -> np.ndarray:
        """
        Convert raw bytes to IQ samples.
        
        Args:
            raw_data: Raw binary data
            
        Returns:
            Complex-valued IQ samples as numpy array
        """
        # Determine numpy dtype
        dtype_map = {
            'complex64': np.complex64,
            'complex128': np.complex128,
            'int16': np.int16,
            'int32': np.int32,
            'float32': np.float32,
            'float64': np.float64
        }
        
        np_dtype = dtype_map.get(self.dtype, np.complex64)
        
        # Parse based on format
        if 'complex' in self.dtype:
            # Already complex format
            samples = np.frombuffer(raw_data, dtype=np_dtype)
        else:
            # Separate I/Q channels
            real_samples = np.frombuffer(raw_data, dtype=np_dtype)
            
            if self.interleaved:
                # Interleaved: IQIQIQ...
                i_samples = real_samples[0::2]
                q_samples = real_samples[1::2]
            else:
                # Separate: III...QQQ...
                mid = len(real_samples) // 2
                i_samples = real_samples[:mid]
                q_samples = real_samples[mid:]
            
            # Combine to complex
            samples = i_samples + 1j * q_samples
        
        # Handle byte order if needed
        if self.config.byte_order == 'big':
            samples = samples.byteswap().newbyteorder()
        
        return samples
    
    def _parse_header(self, header_bytes: bytes) -> Dict[str, Any]:
        """
        Parse binary header (format-specific).
        
        Args:
            header_bytes: Raw header bytes
            
        Returns:
            Dictionary of header fields
        """
        # Simple header parsing - can be extended for specific formats
        header = {}
        
        if len(header_bytes) >= 8:
            # Example: first 4 bytes = magic number, next 4 = version
            try:
                magic = struct.unpack('<I', header_bytes[0:4])[0]
                version = struct.unpack('<I', header_bytes[4:8])[0]
                header['magic'] = hex(magic)
                header['version'] = version
            except struct.error:
                self.logger.warning("Failed to parse header")
        
        return header
    
    def validate(self, data: Dict[str, Any]) -> bool:
        """
        Validate parsed IQ data.
        
        Args:
            data: Parsed IQ data dictionary
            
        Returns:
            True if valid, False otherwise
        """
        required_fields = ['iq_samples', 'sample_rate', 'num_samples']
        
        for field in required_fields:
            if field not in data:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        # Check IQ samples are complex
        if not np.iscomplexobj(data['iq_samples']):
            self.logger.error("IQ samples are not complex-valued")
            return False
        
        # Check for NaN or Inf
        if np.any(np.isnan(data['iq_samples'])) or np.any(np.isinf(data['iq_samples'])):
            self.logger.warning("IQ samples contain NaN or Inf values")
            return False
        
        return True
    
    def get_power_spectrum(self, iq_samples: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute power spectrum from IQ samples.
        
        Args:
            iq_samples: IQ samples array (uses last parsed if None)
            
        Returns:
            Tuple of (frequencies, power_spectrum)
        """
        if iq_samples is None:
            if self._parsed_data is None:
                raise ValueError("No IQ data available")
            iq_samples = self._parsed_data['iq_samples']
        
        # Compute FFT
        fft_result = np.fft.fftshift(np.fft.fft(iq_samples))
        power = np.abs(fft_result) ** 2
        
        # Frequency bins
        freqs = np.fft.fftshift(np.fft.fftfreq(len(iq_samples), 1/self.sample_rate))
        
        return freqs, power
