"""
Mock API server for testing and development.

Simulates the external algorithm API for integration testing.
"""

from flask import Flask, request, jsonify
import numpy as np
from typing import Dict, Any
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class MockAlgorithmServer:
    """
    Mock implementation of external algorithm API.
    
    Provides realistic responses for development and testing.
    """
    
    def __init__(self, host: str = '0.0.0.0', port: int = 8080):
        """
        Initialize mock server.
        
        Args:
            host: Host address
            port: Port number
        """
        self.app = Flask(__name__)
        self.host = host
        self.port = port
        self.request_count = 0
        
        # Setup routes
        self._setup_routes()
        
        # Disable Flask logging for cleaner output
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
    
    def _setup_routes(self):
        """Setup API routes."""
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})
        
        @self.app.route('/info', methods=['GET'])
        def info():
            """API info endpoint."""
            return jsonify({
                'name': 'Mock Algorithm API',
                'version': '1.0.0',
                'capabilities': ['cfar', 'detection', 'tracking'],
                'endpoints': ['/v1/compute-intermediate', '/v1/compute-batch']
            })
        
        @self.app.route('/v1/compute-intermediate', methods=['POST'])
        def compute_intermediate():
            """Process single sample."""
            self.request_count += 1
            
            try:
                data = request.get_json()
                
                if not data:
                    return jsonify({'error': 'No data provided'}), 400
                
                # Extract parameters
                sample_id = data.get('sample_id', 'unknown')
                sortie_id = data.get('sortie_id', 'unknown')
                parameters = data.get('parameters', {})
                
                # Simulate processing
                response = self._simulate_processing(sample_id, sortie_id, parameters)
                
                return jsonify(response)
            
            except Exception as e:
                logger.error(f"Error processing request: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/v1/compute-batch', methods=['POST'])
        def compute_batch():
            """Process batch of samples."""
            try:
                data = request.get_json()
                requests_list = data.get('requests', [])
                
                results = []
                for req in requests_list:
                    sample_id = req.get('sample_id', 'unknown')
                    sortie_id = req.get('sortie_id', 'unknown')
                    parameters = req.get('parameters', {})
                    
                    response = self._simulate_processing(sample_id, sortie_id, parameters)
                    results.append(response)
                
                return jsonify({'results': results, 'count': len(results)})
            
            except Exception as e:
                logger.error(f"Error processing batch: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/stats', methods=['GET'])
        def stats():
            """Get server statistics."""
            return jsonify({
                'total_requests': self.request_count,
                'uptime': 'N/A'
            })
    
    def _simulate_processing(self, sample_id: str, sortie_id: str, 
                           parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Simulate algorithm processing.
        
        Args:
            sample_id: Sample identifier
            sortie_id: Sortie identifier
            parameters: Processing parameters
            
        Returns:
            Simulated response dictionary
        """
        # Simulate CFAR detection
        num_detections = np.random.randint(0, 10)
        
        detections = []
        for i in range(num_detections):
            detection = {
                'range_bin': int(np.random.randint(50, 500)),
                'doppler_bin': int(np.random.randint(-50, 50)),
                'amplitude': float(np.random.uniform(5, 30)),
                'snr': float(np.random.uniform(5, 25)),
                'confidence': float(np.random.uniform(0.5, 0.99))
            }
            detections.append(detection)
        
        # Simulate Range-Doppler map reference
        rd_map_ref = f"/data/intermediate/rdmaps/{sortie_id}/{sample_id}.npy"
        
        # Processing time simulation
        processing_time_ms = int(np.random.uniform(50, 200))
        
        response = {
            'sample_id': sample_id,
            'status': 'ok',
            'detections': detections,
            'rd_map_ref': rd_map_ref,
            'metadata': {
                'processing_time_ms': processing_time_ms,
                'num_detections': num_detections,
                'algorithm_version': '1.0.0',
                'parameters_used': parameters
            }
        }
        
        return response
    
    def run(self, debug: bool = False):
        """
        Run the mock server.
        
        Args:
            debug: Enable debug mode
        """
        logger.info(f"Starting mock API server on {self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=debug)
    
    def get_app(self):
        """Get Flask app for testing."""
        return self.app


def start_mock_server(host: str = '0.0.0.0', port: int = 8080):
    """
    Convenience function to start mock server.
    
    Args:
        host: Host address
        port: Port number
    """
    server = MockAlgorithmServer(host, port)
    server.run()


if __name__ == '__main__':
    start_mock_server()
