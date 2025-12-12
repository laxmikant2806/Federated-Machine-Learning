"""
Metrics Calculator for Federated Learning Evaluation
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from typing import Dict, List, Optional
import torch


class MetricsCalculator:
    """Calculate various evaluation metrics for classification tasks."""
    
    def __init__(self):
        self.metrics_history = []
    
    def calculate_metrics(
        self,
        y_true: List[int],
        y_pred: List[int],
        y_proba: Optional[np.ndarray] = None,
        prefix: str = ''
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (for AUC)
            prefix: Prefix for metric names
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics[f'{prefix}accuracy'] = accuracy_score(y_true, y_pred) * 100
        
        # Multi-class metrics (weighted average)
        metrics[f'{prefix}precision'] = precision_score(
            y_true, y_pred, average='weighted', zero_division=0
        ) * 100
        
        metrics[f'{prefix}recall'] = recall_score(
            y_true, y_pred, average='weighted', zero_division=0
        ) * 100
        
        metrics[f'{prefix}f1_score'] = f1_score(
            y_true, y_pred, average='weighted', zero_division=0
        ) * 100
        
        # AUC-ROC (if probabilities provided)
        if y_proba is not None:
            try:
                num_classes = y_proba.shape[1]
                if num_classes == 2:
                    metrics[f'{prefix}auc_roc'] = roc_auc_score(
                        y_true, y_proba[:, 1]
                    )
                else:
                    metrics[f'{prefix}auc_roc'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average='weighted'
                    )
            except:
                pass
        
        return metrics
    
    def get_confusion_matrix(
        self,
        y_true: List[int],
        y_pred: List[int]
    ) -> np.ndarray:
        """
        Get confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix
        """
        return confusion_matrix(y_true, y_pred)
    
    def get_classification_report(
        self,
        y_true: List[int],
        y_pred: List[int],
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Class names
            
        Returns:
            Classification report string
        """
        return classification_report(y_true, y_pred, target_names=target_names)