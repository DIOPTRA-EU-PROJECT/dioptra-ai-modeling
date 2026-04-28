import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def model_evaluation(model, X: np.ndarray, y: np.ndarray, dataset_name: str = "Dataset") -> None:
    """
    Evaluate model performance and print metrics.
    
    Parameters
    ----------
    model : RandomForestClassifier
        Trained model
    X : np.ndarray
        Features to evaluate
    y : np.ndarray
        True labels
    dataset_name : str, default="Dataset"
        Name of dataset being evaluated (for printing)
    """
    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)
    
    print(f"\n=== {dataset_name} Performance ===")
    print(classification_report(y_true=y, y_pred=y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true=y, y_pred=y_pred))
    print(f"{dataset_name} Accuracy: {100 * accuracy:.2f}%")
    
    
