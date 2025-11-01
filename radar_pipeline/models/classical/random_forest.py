"""
Random Forest classifier for radar target classification.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier as SKLearnRF
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Any, Optional, Tuple
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class RandomForestClassifier:
    """
    Random Forest classifier for radar targets.
    
    Provides fast, interpretable baseline classification with
    feature importance analysis.
    """
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: Optional[int] = None,
                 min_samples_split: int = 2,
                 min_samples_leaf: int = 1,
                 random_state: int = 42):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split node
            min_samples_leaf: Minimum samples in leaf
            random_state: Random seed
        """
        self.model = SKLearnRF(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.class_names = None
        self.is_fitted = False
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[list] = None):
        """
        Train the model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            feature_names: Optional list of feature names
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.class_names = self.label_encoder.classes_.tolist()
        
        # Store feature names
        if feature_names:
            self.feature_names = feature_names
        else:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Train model
        self.logger.info(f"Training Random Forest with {X.shape[0]} samples, {X.shape[1]} features")
        self.model.fit(X, y_encoded)
        
        self.is_fitted = True
        self.logger.info(f"Training complete. Classes: {self.class_names}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        y_pred_encoded = self.model.predict(X)
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        
        return y_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importances.
        
        Returns:
            DataFrame with feature names and importances
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        importances = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save(self, path: Path):
        """
        Save model to disk.
        
        Args:
            path: Save path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, path)
        self.logger.info(f"Model saved to {path}")
    
    def load(self, path: Path):
        """
        Load model from disk.
        
        Args:
            path: Load path
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.class_names = model_data['class_names']
        self.is_fitted = model_data['is_fitted']
        
        self.logger.info(f"Model loaded from {path}")
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'min_samples_split': self.model.min_samples_split,
            'min_samples_leaf': self.model.min_samples_leaf,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'n_classes': len(self.class_names) if self.class_names else 0
        }
