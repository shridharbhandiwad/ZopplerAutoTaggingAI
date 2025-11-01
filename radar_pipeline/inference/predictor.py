"""
Model predictor for inference.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging
import time

logger = logging.getLogger(__name__)


class ModelPredictor:
    """
    Universal predictor for trained models.
    
    Supports both classical ML and deep learning models.
    """
    
    def __init__(self, model: Any, device: str = 'cpu', class_names: Optional[List[str]] = None):
        """
        Initialize predictor.
        
        Args:
            model: Trained model
            device: Device for PyTorch models
            class_names: List of class names
        """
        self.model = model
        self.device = device
        self.class_names = class_names or []
        
        self.is_pytorch = isinstance(model, torch.nn.Module)
        
        if self.is_pytorch:
            self.model.to(device)
            self.model.eval()
        
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def predict(self, X: np.ndarray, return_proba: bool = False) -> Dict[str, Any]:
        """
        Perform inference.
        
        Args:
            X: Input features
            return_proba: Return class probabilities
            
        Returns:
            Dictionary with predictions and metadata
        """
        start_time = time.time()
        
        if self.is_pytorch:
            result = self._predict_pytorch(X, return_proba)
        else:
            result = self._predict_sklearn(X, return_proba)
        
        latency_ms = (time.time() - start_time) * 1000
        result['latency_ms'] = latency_ms
        result['throughput_samples_per_sec'] = len(X) / (latency_ms / 1000) if latency_ms > 0 else 0
        
        return result
    
    def _predict_sklearn(self, X: np.ndarray, return_proba: bool) -> Dict[str, Any]:
        """Predict with sklearn model."""
        predictions = self.model.predict(X)
        
        result = {
            'predictions': predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            'num_samples': len(X)
        }
        
        if return_proba and hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X)
            result['probabilities'] = probabilities.tolist()
            result['confidence'] = np.max(probabilities, axis=1).tolist()
        
        # Map to class names if available
        if self.class_names:
            if isinstance(predictions, np.ndarray):
                result['class_names'] = [self.class_names[int(p)] if int(p) < len(self.class_names) else 'unknown' 
                                        for p in predictions]
            else:
                result['class_names'] = predictions
        
        return result
    
    def _predict_pytorch(self, X: np.ndarray, return_proba: bool) -> Dict[str, Any]:
        """Predict with PyTorch model."""
        # Convert to tensor
        if not isinstance(X, torch.Tensor):
            X = torch.FloatTensor(X)
        
        X = X.to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(X)
            
            if return_proba:
                probabilities = torch.softmax(logits, dim=-1)
                probs = probabilities.cpu().numpy()
                confidence = np.max(probs, axis=-1)
            
            predictions = torch.argmax(logits, dim=-1)
            preds = predictions.cpu().numpy()
        
        result = {
            'predictions': preds.tolist(),
            'num_samples': len(X)
        }
        
        if return_proba:
            result['probabilities'] = probs.tolist()
            result['confidence'] = confidence.tolist()
        
        # Map to class names
        if self.class_names:
            result['class_names'] = [self.class_names[int(p)] if int(p) < len(self.class_names) else 'unknown' 
                                    for p in preds]
        
        return result
    
    def predict_single(self, x: np.ndarray, return_proba: bool = True) -> Dict[str, Any]:
        """
        Predict single sample.
        
        Args:
            x: Single input sample
            return_proba: Return probabilities
            
        Returns:
            Prediction result
        """
        # Ensure 2D array
        if x.ndim == 1:
            x = x.reshape(1, -1)
        elif x.ndim > 2:
            x = x.reshape(1, -1)
        
        result = self.predict(x, return_proba)
        
        # Extract single prediction
        single_result = {
            'prediction': result['predictions'][0],
            'latency_ms': result['latency_ms']
        }
        
        if 'class_names' in result:
            single_result['class_name'] = result['class_names'][0]
        
        if return_proba and 'probabilities' in result:
            single_result['probabilities'] = result['probabilities'][0]
            single_result['confidence'] = result['confidence'][0]
        
        return single_result
    
    @classmethod
    def load_pytorch_model(cls, model_path: Path, model_class, 
                          device: str = 'cpu', **model_kwargs):
        """
        Load PyTorch model from checkpoint.
        
        Args:
            model_path: Path to checkpoint
            model_class: Model class
            device: Device
            **model_kwargs: Model initialization arguments
            
        Returns:
            ModelPredictor instance
        """
        model = model_class(**model_kwargs)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return cls(model, device)
