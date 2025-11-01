"""
Base parser interface for radar data files.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ParserConfig:
    """Configuration for parsers."""
    
    def __init__(self, **kwargs):
        self.byte_order = kwargs.get('byte_order', 'little')  # 'little' or 'big'
        self.header_size = kwargs.get('header_size', 0)
        self.skip_bytes = kwargs.get('skip_bytes', 0)
        self.metadata_format = kwargs.get('metadata_format', 'json')
        self.validate_checksum = kwargs.get('validate_checksum', False)
        self.custom_params = kwargs.get('custom_params', {})
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'byte_order': self.byte_order,
            'header_size': self.header_size,
            'skip_bytes': self.skip_bytes,
            'metadata_format': self.metadata_format,
            'validate_checksum': self.validate_checksum,
            'custom_params': self.custom_params
        }


class BaseParser(ABC):
    """
    Abstract base class for all radar data parsers.
    
    Provides a plugin interface for extending to new formats.
    """
    
    def __init__(self, config: Optional[ParserConfig] = None):
        """
        Initialize parser with configuration.
        
        Args:
            config: Parser configuration object
        """
        self.config = config or ParserConfig()
        self.logger = logging.getLogger(self.__class__.__name__)
        self._parsed_data = None
        self._metadata = {}
    
    @abstractmethod
    def parse(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse radar data file.
        
        Args:
            file_path: Path to the file to parse
            
        Returns:
            Dictionary containing parsed data and metadata
        """
        pass
    
    @abstractmethod
    def validate(self, data: Dict[str, Any]) -> bool:
        """
        Validate parsed data.
        
        Args:
            data: Parsed data to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get metadata from last parse operation."""
        return self._metadata
    
    def set_config(self, config: ParserConfig):
        """Update parser configuration."""
        self.config = config
        self.logger.info(f"Updated parser config: {config.to_dict()}")
    
    def _log_parse_info(self, file_path: Path, data_size: int):
        """Log parsing information."""
        self.logger.info(
            f"Parsed {file_path.name}: "
            f"size={file_path.stat().st_size} bytes, "
            f"extracted={data_size} samples"
        )
