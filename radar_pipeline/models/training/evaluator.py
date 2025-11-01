"""
Model evaluation with comprehensive metrics and explainability.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score, classification_report
)
from typing import Dict, Any, Optional, List
import logging
import json
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and explainability.
    
    Metrics:
    - Accuracy, Precision, Recall, F1
    - Per-class metrics
    - Confusion matrix
    - ROC/AUC
    - Latency measurements
    """
    
    def __init__(self, class_names: List[str]):
        """
        Initialize evaluator.
        
        Args:
            class_names: List of class names
        """
        self.class_names = class_names
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def evaluate(self,
                y_true: np.ndarray,
                y_pred: np.ndarray,
                y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Compute evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (for ROC/AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Overall accuracy
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(len(self.class_names)), zero_division=0
        )
        
        metrics['per_class'] = {}
        for idx, class_name in enumerate(self.class_names):
            metrics['per_class'][class_name] = {
                'precision': float(precision[idx]),
                'recall': float(recall[idx]),
                'f1': float(f1[idx]),
                'support': int(support[idx])
            }
        
        # Macro and weighted averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        metrics['macro'] = {
            'precision': float(precision_macro),
            'recall': float(recall_macro),
            'f1': float(f1_macro)
        }
        
        metrics['weighted'] = {
            'precision': float(precision_weighted),
            'recall': float(recall_weighted),
            'f1': float(f1_weighted)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=range(len(self.class_names)))
        metrics['confusion_matrix'] = cm.tolist()
        
        # ROC/AUC if probabilities provided
        if y_prob is not None:
            try:
                # One-vs-rest AUC
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(y_true, classes=range(len(self.class_names)))
                
                if len(self.class_names) == 2:
                    auc = roc_auc_score(y_true, y_prob[:, 1])
                    metrics['auc'] = float(auc)
                else:
                    auc = roc_auc_score(y_true_bin, y_prob, average='macro', multi_class='ovr')
                    metrics['auc_macro'] = float(auc)
                    
                    # Per-class AUC
                    auc_per_class = roc_auc_score(y_true_bin, y_prob, average=None, multi_class='ovr')
                    for idx, class_name in enumerate(self.class_names):
                        metrics['per_class'][class_name]['auc'] = float(auc_per_class[idx])
            except Exception as e:
                self.logger.warning(f"Could not compute AUC: {e}")
        
        # Classification report
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        metrics['classification_report'] = report
        
        return metrics
    
    def save_metrics(self, metrics: Dict[str, Any], output_path: Path):
        """
        Save metrics to file.
        
        Args:
            metrics: Metrics dictionary
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        self.logger.info(f"Saved metrics to {output_path}")
    
    def print_summary(self, metrics: Dict[str, Any]):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("MODEL EVALUATION SUMMARY")
        print("="*60)
        print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
        print(f"\nMacro Averages:")
        print(f"  Precision: {metrics['macro']['precision']:.4f}")
        print(f"  Recall:    {metrics['macro']['recall']:.4f}")
        print(f"  F1 Score:  {metrics['macro']['f1']:.4f}")
        
        if 'auc_macro' in metrics:
            print(f"  AUC:       {metrics['auc_macro']:.4f}")
        
        print(f"\nPer-Class Performance:")
        print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-" * 65)
        
        for class_name in self.class_names:
            pc = metrics['per_class'][class_name]
            print(f"{class_name:<15} {pc['precision']:<12.4f} {pc['recall']:<12.4f} "
                  f"{pc['f1']:<12.4f} {pc['support']:<10}")
        
        print("="*60 + "\n")
