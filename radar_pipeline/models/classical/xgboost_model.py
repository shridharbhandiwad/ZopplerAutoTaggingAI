"""
XGBoost classifier for radar target classification.
"""

import numpy as np
import pandas as pd
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    
from sklearn.preprocessing import LabelEncoder
from typing import Dict, Any, Optional
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class XGBoostClassifier:
    """
    XGBoost gradient boosting classifier for radar targets.
    
    High-performance gradient boosting with regularization
    and early stopping support.
    """
    
    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 random_state: int = 42):
        """
        Initialize XGBoost classifier.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            subsample: Subsample ratio of training data
            colsample_bytree: Subsample ratio of features
            random_state: Random seed
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
        
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': random_state,
            'objective': 'multi:softprob',
            'tree_method': 'hist',
            'n_jobs': -1
        }
        
        self.model = None
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.class_names = None
        self.is_fitted = False
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def fit(self, X: np.ndarray, y: np.ndarray,
            eval_set: Optional[tuple] = None,
            early_stopping_rounds: Optional[int] = 10,
            feature_names: Optional[list] = None):
        """
        Train the model.
        
        Args:
            X: Feature matrix
            y: Labels
            eval_set: Optional (X_val, y_val) for validation
            early_stopping_rounds: Early stopping patience
            feature_names: Optional feature names
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.class_names = self.label_encoder.classes_.tolist()
        
        # Store feature names
        if feature_names:
            self.feature_names = feature_names
        else:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Update params with number of classes
        self.params['num_class'] = len(self.class_names)
        
        # Prepare eval set if provided
        eval_set_encoded = None
        if eval_set is not None:
            X_val, y_val = eval_set
            y_val_encoded = self.label_encoder.transform(y_val)
            eval_set_encoded = [(X_val, y_val_encoded)]
        
        # Train model
        self.logger.info(f"Training XGBoost with {X.shape[0]} samples, {X.shape[1]} features")
        
        self.model = xgb.XGBClassifier(**self.params)
        
        if eval_set_encoded:
            self.model.fit(
                X, y_encoded,
                eval_set=eval_set_encoded,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )
        else:
            self.model.fit(X, y_encoded)
        
        self.is_fitted = True
        self.logger.info(f"Training complete. Classes: {self.class_names}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        y_pred_encoded = self.model.predict(X)
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        
        return y_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importances."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        importances = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save(self, path: Path):
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'params': self.params,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, path)
        self.logger.info(f"Model saved to {path}")
    
    def load(self, path: Path):
        """Load model from disk."""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.class_names = model_data['class_names']
        self.params = model_data['params']
        self.is_fitted = model_data['is_fitted']
        
        self.logger.info(f"Model loaded from {path}")
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return self.params.copy()
