"""
Client for calling external algorithm API for intermediate outputs.

Supports batch/streaming calls, retries, authentication, and rate limiting.
"""

import requests
from typing import Dict, Any, Optional, List
import time
import logging
from pathlib import Path
import json
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class AlgorithmAPIClient:
    """
    Client for external algorithm API integration.
    
    Features:
    - HTTP/REST communication
    - Retry logic with exponential backoff
    - Authentication support
    - Rate limiting
    - Batch and streaming modes
    - Response caching
    """
    
    def __init__(self, 
                 base_url: str,
                 api_key: Optional[str] = None,
                 timeout: int = 30,
                 max_retries: int = 3,
                 rate_limit: Optional[float] = None):
        """
        Initialize API client.
        
        Args:
            base_url: Base URL of the API
            api_key: API authentication key
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries
            rate_limit: Minimum seconds between requests
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.last_request_time = 0
        
        # Setup session with retry strategy
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            status_forcelist=[429, 500, 502, 503, 504],
            method_whitelist=["HEAD", "GET", "OPTIONS", "POST"],
            backoff_factor=1
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Setup headers
        self.headers = {
            'Content-Type': 'application/json',
            'User-Agent': 'RadarPipeline/1.0'
        }
        
        if self.api_key:
            self.headers['Authorization'] = f'Bearer {self.api_key}'
        
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initialized API client for {base_url}")
    
    def compute_intermediate(self,
                           sortie_id: str,
                           sample_id: str,
                           input_type: str,
                           input_reference: str,
                           parameters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Call the compute-intermediate endpoint.
        
        Args:
            sortie_id: Sortie identifier
            sample_id: Sample identifier
            input_type: Type of input data ('iq_window', 'spectrogram', etc.)
            input_reference: Reference to input data
            parameters: Algorithm parameters
            
        Returns:
            API response dictionary
        """
        # Rate limiting
        self._apply_rate_limit()
        
        # Prepare request
        endpoint = f"{self.base_url}/v1/compute-intermediate"
        
        payload = {
            'sortie_id': sortie_id,
            'sample_id': sample_id,
            'input_type': input_type,
            'input_reference': input_reference,
            'parameters': parameters or {}
        }
        
        self.logger.debug(f"Calling {endpoint} for sample {sample_id}")
        
        try:
            response = self.session.post(
                endpoint,
                json=payload,
                headers=self.headers,
                timeout=self.timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            self.logger.info(f"Successfully processed sample {sample_id}")
            return result
        
        except requests.exceptions.RequestException as e:
            self.logger.error(f"API request failed: {e}")
            return self._create_error_response(sample_id, str(e))
    
    def compute_batch(self,
                     batch_requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process multiple samples in batch.
        
        Args:
            batch_requests: List of request dictionaries
            
        Returns:
            List of response dictionaries
        """
        self.logger.info(f"Processing batch of {len(batch_requests)} requests")
        
        # Check if API supports batch endpoint
        endpoint = f"{self.base_url}/v1/compute-batch"
        
        try:
            # Try batch endpoint first
            self._apply_rate_limit()
            
            response = self.session.post(
                endpoint,
                json={'requests': batch_requests},
                headers=self.headers,
                timeout=self.timeout * 2  # Longer timeout for batch
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('results', [])
            
        except requests.exceptions.RequestException:
            self.logger.warning("Batch endpoint not available, falling back to sequential")
        
        # Fall back to sequential processing
        results = []
        for req in batch_requests:
            result = self.compute_intermediate(**req)
            results.append(result)
            time.sleep(0.1)  # Small delay between requests
        
        return results
    
    def stream_process(self,
                      requests_generator,
                      callback=None) -> List[Dict[str, Any]]:
        """
        Process requests in streaming mode with callback.
        
        Args:
            requests_generator: Generator yielding request dictionaries
            callback: Optional callback function for each result
            
        Returns:
            List of all results
        """
        results = []
        
        for req in requests_generator:
            result = self.compute_intermediate(**req)
            results.append(result)
            
            if callback:
                callback(result)
        
        return results
    
    def _apply_rate_limit(self):
        """Apply rate limiting between requests."""
        if self.rate_limit:
            elapsed = time.time() - self.last_request_time
            if elapsed < self.rate_limit:
                time.sleep(self.rate_limit - elapsed)
        
        self.last_request_time = time.time()
    
    def _create_error_response(self, sample_id: str, error_msg: str) -> Dict[str, Any]:
        """Create an error response."""
        return {
            'sample_id': sample_id,
            'status': 'error',
            'error_message': error_msg,
            'detections': [],
            'metadata': {}
        }
    
    def health_check(self) -> bool:
        """
        Check if API is healthy.
        
        Returns:
            True if API is reachable and healthy
        """
        try:
            endpoint = f"{self.base_url}/health"
            response = self.session.get(endpoint, timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def get_api_info(self) -> Dict[str, Any]:
        """
        Get API information and capabilities.
        
        Returns:
            API info dictionary
        """
        try:
            endpoint = f"{self.base_url}/info"
            response = self.session.get(endpoint, timeout=5)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        
        return {'status': 'unknown'}


class APIClientConfig:
    """Configuration for API client."""
    
    def __init__(self, config_file: Optional[Path] = None):
        """
        Initialize from config file or defaults.
        
        Args:
            config_file: Path to JSON config file
        """
        if config_file and config_file.exists():
            with open(config_file, 'r') as f:
                config = json.load(f)
        else:
            config = {}
        
        self.base_url = config.get('base_url', 'http://localhost:8080')
        self.api_key = config.get('api_key', None)
        self.timeout = config.get('timeout', 30)
        self.max_retries = config.get('max_retries', 3)
        self.rate_limit = config.get('rate_limit', None)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'base_url': self.base_url,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'rate_limit': self.rate_limit
        }
    
    @classmethod
    def create_client(cls, config_file: Optional[Path] = None) -> AlgorithmAPIClient:
        """
        Factory method to create client from config.
        
        Args:
            config_file: Path to config file
            
        Returns:
            Configured AlgorithmAPIClient
        """
        config = cls(config_file)
        return AlgorithmAPIClient(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
            max_retries=config.max_retries,
            rate_limit=config.rate_limit
        )
