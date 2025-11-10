import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from typing import Dict, Tuple

class ModelEvaluator:
    def __init__(self, y_true: np.ndarray, y_pred_proba: np.ndarray):
        self.y_true = y_true
        self.y_pred_proba = y_pred_proba
        self.y_pred = (y_pred_proba >= 0.5).astype(int)
        
    def calculate_all_metrics(self) -> Dict[str, float]:
        """Calculate all evaluation metrics."""
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(self.y_true, self.y_pred)
        metrics['precision'] = precision_score(self.y_true, self.y_pred, zero_division=0)
        metrics['recall'] = recall_score(self.y_true, self.y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(self.y_true, self.y_pred, zero_division=0)
        
        try:
            metrics['roc_auc'] = roc_auc_score(self.y_true, self.y_pred_proba)
        except ValueError:
            metrics['roc_auc'] = 0.0
        
        try:
            metrics['pr_auc'] = average_precision_score(self.y_true, self.y_pred_proba)
        except ValueError:
            metrics['pr_auc'] = 0.0
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def get_metrics_summary(self) -> str:
        """Get formatted metrics summary."""
        metrics = self.calculate_all_metrics()
        
        summary = f"""
Evaluation Metrics:
===================
Accuracy:  {metrics['accuracy']:.4f}
Precision: {metrics['precision']:.4f}
Recall:    {metrics['recall']:.4f}
F1-Score:  {metrics['f1_score']:.4f}
ROC-AUC:   {metrics['roc_auc']:.4f}
PR-AUC:    {metrics['pr_auc']:.4f}

Confusion Matrix:
{metrics['confusion_matrix']}
"""
        return summary
    
    def find_examples(self, pairs: list, threshold: float = 0.5, 
                     num_examples: int = 5) -> Dict[str, list]:
        """Find examples of correctly and incorrectly classified pairs."""
        examples = {
            'correct_similar': [],
            'correct_different': [],
            'incorrect_similar': [],
            'incorrect_different': []
        }
        
        for i, (pair, true_label, pred_proba) in enumerate(
            zip(pairs, self.y_true, self.y_pred_proba)
        ):
            pred_label = int(pred_proba >= threshold)
            
            if true_label == 1 and pred_label == 1:
                if len(examples['correct_similar']) < num_examples:
                    examples['correct_similar'].append({
                        'pair': pair,
                        'true_label': true_label,
                        'pred_proba': pred_proba,
                        'pred_label': pred_label
                    })
            elif true_label == 0 and pred_label == 0:
                if len(examples['correct_different']) < num_examples:
                    examples['correct_different'].append({
                        'pair': pair,
                        'true_label': true_label,
                        'pred_proba': pred_proba,
                        'pred_label': pred_label
                    })
            elif true_label == 1 and pred_label == 0:
                if len(examples['incorrect_similar']) < num_examples:
                    examples['incorrect_similar'].append({
                        'pair': pair,
                        'true_label': true_label,
                        'pred_proba': pred_proba,
                        'pred_label': pred_label
                    })
            elif true_label == 0 and pred_label == 1:
                if len(examples['incorrect_different']) < num_examples:
                    examples['incorrect_different'].append({
                        'pair': pair,
                        'true_label': true_label,
                        'pred_proba': pred_proba,
                        'pred_label': pred_label
                    })
            
            if all(len(v) >= num_examples for v in examples.values()):
                break
        
        return examples

