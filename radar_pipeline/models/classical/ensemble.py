"""
Ensemble classifier combining multiple models.
"""

import numpy as np
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class EnsembleClassifier:
    """
    Ensemble classifier combining classical and deep learning models.
    
    Supports:
    - Voting (hard/soft)
    - Weighted averaging
    - Stacking
    """
    
    def __init__(self, models: List[Any], weights: List[float] = None, method: str = 'soft_vote'):
        """
        Initialize ensemble classifier.
        
        Args:
            models: List of trained models
            weights: Optional weights for each model
            method: Ensemble method ('hard_vote', 'soft_vote', 'weighted')
        """
        self.models = models
        self.weights = weights if weights else [1.0 / len(models)] * len(models)
        self.method = method
        self.logger = logging.getLogger(self.__class__.__name__)
        
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
        
        # Normalize weights
        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels using ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        if self.method == 'hard_vote':
            return self._hard_vote(X)
        elif self.method == 'soft_vote':
            return self._soft_vote(X)
        elif self.method == 'weighted':
            return self._weighted_vote(X)
        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities using ensemble.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        # Collect probabilities from all models
        probas = []
        
        for model, weight in zip(self.models, self.weights):
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
            else:
                # Convert hard predictions to one-hot
                preds = model.predict(X)
                classes = np.unique(preds)
                proba = np.zeros((len(X), len(classes)))
                for i, pred in enumerate(preds):
                    proba[i, np.where(classes == pred)[0][0]] = 1.0
            
            probas.append(proba * weight)
        
        # Average probabilities
        ensemble_proba = np.sum(probas, axis=0)
        
        return ensemble_proba
    
    def _hard_vote(self, X: np.ndarray) -> np.ndarray:
        """Hard voting: majority vote."""
        predictions = []
        
        for model in self.models:
            preds = model.predict(X)
            predictions.append(preds)
        
        predictions = np.array(predictions).T
        
        # Majority vote
        ensemble_preds = []
        for row in predictions:
            unique, counts = np.unique(row, return_counts=True)
            ensemble_preds.append(unique[np.argmax(counts)])
        
        return np.array(ensemble_preds)
    
    def _soft_vote(self, X: np.ndarray) -> np.ndarray:
        """Soft voting: average probabilities then predict."""
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)
    
    def _weighted_vote(self, X: np.ndarray) -> np.ndarray:
        """Weighted voting using model weights."""
        return self._soft_vote(X)
    
    def get_params(self) -> Dict[str, Any]:
        """Get ensemble parameters."""
        return {
            'num_models': len(self.models),
            'weights': self.weights,
            'method': self.method
        }
