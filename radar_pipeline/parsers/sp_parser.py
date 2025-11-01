"""
Signal Processing (SP) data parser for radar metadata and processed outputs.

Handles CSV, JSON, and text-based SP parameter files.
"""

import pandas as pd
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

from .base_parser import BaseParser, ParserConfig

logger = logging.getLogger(__name__)


class SPParser(BaseParser):
    """
    Parser for Signal Processing (SP) metadata files.
    
    Supports:
    - CSV format with configurable delimiters
    - JSON format (single object or array)
    - Text format with key-value pairs
    """
    
    def __init__(self, config: Optional[ParserConfig] = None):
        super().__init__(config)
        self.format = self.config.custom_params.get('format', 'csv')  # csv, json, text
        self.delimiter = self.config.custom_params.get('delimiter', ',')
        self.has_header = self.config.custom_params.get('has_header', True)
    
    def parse(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse SP metadata file.
        
        Args:
            file_path: Path to SP data file
            
        Returns:
            Dictionary containing parsed SP parameters and metadata
        """
        if not file_path.exists():
            raise FileNotFoundError(f"SP file not found: {file_path}")
        
        self.logger.info(f"Parsing SP file: {file_path.name}")
        
        # Auto-detect format if not specified
        if self.format == 'auto':
            self.format = self._detect_format(file_path)
        
        # Parse based on format
        if self.format == 'csv':
            data = self._parse_csv(file_path)
        elif self.format == 'json':
            data = self._parse_json(file_path)
        elif self.format == 'text':
            data = self._parse_text(file_path)
        else:
            raise ValueError(f"Unsupported format: {self.format}")
        
        parsed_data = {
            'sp_data': data,
            'format': self.format,
            'file_path': str(file_path),
            'num_records': len(data) if isinstance(data, list) else 1,
            'metadata': self._metadata
        }
        
        self._parsed_data = parsed_data
        self._log_parse_info(file_path, parsed_data['num_records'])
        
        return parsed_data
    
    def _detect_format(self, file_path: Path) -> str:
        """Auto-detect file format from extension."""
        ext = file_path.suffix.lower()
        
        if ext in ['.csv', '.tsv']:
            return 'csv'
        elif ext == '.json':
            return 'json'
        else:
            return 'text'
    
    def _parse_csv(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse CSV format SP file."""
        try:
            df = pd.read_csv(
                file_path,
                delimiter=self.delimiter,
                header=0 if self.has_header else None
            )
            
            # Store column metadata
            self._metadata['columns'] = list(df.columns)
            self._metadata['num_columns'] = len(df.columns)
            
            # Convert to list of dicts
            return df.to_dict(orient='records')
        
        except Exception as e:
            self.logger.error(f"CSV parsing error: {e}")
            raise
    
    def _parse_json(self, file_path: Path) -> Any:
        """Parse JSON format SP file."""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Normalize to list if single object
            if isinstance(data, dict):
                data = [data]
            
            return data
        
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON parsing error: {e}")
            raise
    
    def _parse_text(self, file_path: Path) -> Dict[str, Any]:
        """Parse text format with key-value pairs."""
        data = {}
        
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # Parse key-value pairs (key: value or key=value)
                if ':' in line:
                    key, value = line.split(':', 1)
                elif '=' in line:
                    key, value = line.split('=', 1)
                else:
                    continue
                
                key = key.strip()
                value = value.strip()
                
                # Try to convert to appropriate type
                try:
                    value = float(value)
                    if value.is_integer():
                        value = int(value)
                except ValueError:
                    pass
                
                data[key] = value
        
        return data
    
    def validate(self, data: Dict[str, Any]) -> bool:
        """
        Validate parsed SP data.
        
        Args:
            data: Parsed SP data dictionary
            
        Returns:
            True if valid, False otherwise
        """
        if 'sp_data' not in data:
            self.logger.error("Missing 'sp_data' field")
            return False
        
        sp_data = data['sp_data']
        
        if not sp_data:
            self.logger.warning("Empty SP data")
            return False
        
        return True
    
    def extract_parameters(self, parameter_names: List[str]) -> Dict[str, List[Any]]:
        """
        Extract specific parameters from parsed data.
        
        Args:
            parameter_names: List of parameter names to extract
            
        Returns:
            Dictionary mapping parameter names to their values
        """
        if self._parsed_data is None:
            raise ValueError("No parsed data available")
        
        sp_data = self._parsed_data['sp_data']
        extracted = {name: [] for name in parameter_names}
        
        if isinstance(sp_data, list):
            for record in sp_data:
                for name in parameter_names:
                    if name in record:
                        extracted[name].append(record[name])
        elif isinstance(sp_data, dict):
            for name in parameter_names:
                if name in sp_data:
                    extracted[name] = sp_data[name]
        
        return extracted
