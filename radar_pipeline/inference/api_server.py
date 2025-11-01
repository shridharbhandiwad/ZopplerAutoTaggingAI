"""
REST API server for model inference.

Provides HTTP endpoints for radar target classification.
"""

from flask import Flask, request, jsonify
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path
import logging
import json

from .predictor import ModelPredictor

logger = logging.getLogger(__name__)


class InferenceAPIServer:
    """
    REST API server for model inference.
    
    Endpoints:
    - POST /predict: Single prediction
    - POST /predict_batch: Batch prediction
    - GET /health: Health check
    - GET /info: Model information
    """
    
    def __init__(self, predictor: ModelPredictor, host: str = '0.0.0.0', port: int = 5000):
        """
        Initialize API server.
        
        Args:
            predictor: ModelPredictor instance
            host: Host address
            port: Port number
        """
        self.app = Flask(__name__)
        self.predictor = predictor
        self.host = host
        self.port = port
        
        self._setup_routes()
        
        # Disable Flask logging for cleaner output
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def _setup_routes(self):
        """Setup API routes."""
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'model_loaded': self.predictor is not None
            })
        
        @self.app.route('/info', methods=['GET'])
        def info():
            """Model information endpoint."""
            return jsonify({
                'model_type': 'pytorch' if self.predictor.is_pytorch else 'sklearn',
                'num_classes': len(self.predictor.class_names),
                'class_names': self.predictor.class_names,
                'device': self.predictor.device if self.predictor.is_pytorch else 'cpu'
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Single sample prediction endpoint."""
            try:
                data = request.get_json()
                
                if 'features' not in data:
                    return jsonify({'error': 'Missing features field'}), 400
                
                # Parse features
                features = np.array(data['features'])
                return_proba = data.get('return_proba', True)
                
                # Predict
                result = self.predictor.predict_single(features, return_proba)
                
                return jsonify(result)
            
            except Exception as e:
                self.logger.error(f"Prediction error: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict_batch', methods=['POST'])
        def predict_batch():
            """Batch prediction endpoint."""
            try:
                data = request.get_json()
                
                if 'features' not in data:
                    return jsonify({'error': 'Missing features field'}), 400
                
                # Parse features
                features = np.array(data['features'])
                return_proba = data.get('return_proba', True)
                
                # Predict
                result = self.predictor.predict(features, return_proba)
                
                return jsonify(result)
            
            except Exception as e:
                self.logger.error(f"Batch prediction error: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/predict_sample', methods=['POST'])
        def predict_sample():
            """
            Predict from sample ID (lookup features from feature store).
            
            Request: {"sample_id": "uuid"}
            """
            try:
                data = request.get_json()
                
                if 'sample_id' not in data:
                    return jsonify({'error': 'Missing sample_id field'}), 400
                
                # This would integrate with feature store
                return jsonify({'error': 'Feature store integration not implemented'}), 501
            
            except Exception as e:
                return jsonify({'error': str(e)}), 500
    
    def run(self, debug: bool = False):
        """
        Run the API server.
        
        Args:
            debug: Enable debug mode
        """
        self.logger.info(f"Starting inference API server on {self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=debug)
    
    def get_app(self):
        """Get Flask app for testing."""
        return self.app


def create_inference_server(model_path: Path,
                           model_type: str = 'pytorch',
                           class_names: Optional[list] = None,
                           host: str = '0.0.0.0',
                           port: int = 5000):
    """
    Factory function to create inference server.
    
    Args:
        model_path: Path to trained model
        model_type: Type of model ('pytorch' or 'sklearn')
        class_names: List of class names
        host: Host address
        port: Port number
        
    Returns:
        InferenceAPIServer instance
    """
    # Load model (simplified - would need proper model loading)
    if model_type == 'pytorch':
        # Would load PyTorch model
        raise NotImplementedError("PyTorch model loading not implemented in factory")
    else:
        # Load sklearn model
        import joblib
        model = joblib.load(model_path)
    
    predictor = ModelPredictor(model, class_names=class_names)
    server = InferenceAPIServer(predictor, host, port)
    
    return server


if __name__ == '__main__':
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python api_server.py <model_path>")
        sys.exit(1)
    
    model_path = Path(sys.argv[1])
    server = create_inference_server(model_path)
    server.run()
