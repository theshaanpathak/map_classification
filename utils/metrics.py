from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
import numpy as np

def calculate_metrics(y_true, y_pred):
    """
    Calculates standard classification metrics.
    """
    accuracy = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    
    return {
        'accuracy': accuracy,
        'kappa': kappa,
        'confusion_matrix': cm.tolist(),
        'report': report
    }
