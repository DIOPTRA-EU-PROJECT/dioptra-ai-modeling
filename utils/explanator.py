import re
import numpy as np
from lime import lime_tabular
    
def parse_lime_condition(item: str) -> str:
    """
    Parse LIME condition string into natural language.
    
    Parameters
    ----------
    item : str
        LIME condition string (e.g., "feature <= 0.5" or "0.1 < feature <= 0.5")
        
    Returns
    -------
    str
        Natural language description
    """
    import re
    
    # Check for range condition first (e.g., "0.10 < BZ26 <= 0.83")
    range_match = re.match(r'(.+?)\s*<\s*(.+?)\s*<=\s*(.+)', item)
    if range_match:
        lower, feature, upper = range_match.groups()
        return f"- {feature.strip()} has value between {lower.strip()} and {upper.strip()}"
    
    # Check for <= 
    if "<=" in item:
        parts = item.split("<=", 1)
        left = parts[0].strip()
        right = parts[1].strip()
        
        # Determine which side is the feature (text) vs value (number)
        try:
            # If left side is a number, then format is: value <= feature
            float(left)
            return f"- {right} is greater than or equal to {left}"
        except ValueError:
            # Left side is the feature
            return f"- {left} is less than or equal to {right}"
    
    # Check for >= 
    elif ">=" in item:
        parts = item.split(">=", 1)
        left = parts[0].strip()
        right = parts[1].strip()
        
        try:
            float(left)
            return f"- {right} is less than or equal to {left}"
        except ValueError:
            return f"- {left} is greater than or equal to {right}"
    
    # Check for simple 
    elif "<" in item:
        parts = item.split("<", 1)
        left = parts[0].strip()
        right = parts[1].strip()
        
        try:
            float(left)
            return f"- {right} is greater than {left}"
        except ValueError:
            return f"- {left} is less than {right}"
    
    # Check for simple >
    elif ">" in item:
        parts = item.split(">", 1)
        left = parts[0].strip()
        right = parts[1].strip()
        
        try:
            float(left)
            return f"- {right} is less than {left}"
        except ValueError:
            return f"- {left} is greater than {right}"
    
    # Categorical feature (e.g., "sex=male")
    elif "=" in item:
        feature, value = item.split("=", 1)
        return f"- {feature.strip()} is {value.strip()}"
    
    # Fallback
    return f"- {item}"



def generate_explanation(model, explainer: lime_tabular.LimeTabularExplainer, instance: np.ndarray, num_features: int = 50) -> str:
    """
    Generate natural language explanation for a prediction.
    
    Parameters
    ----------
    model : RandomForestClassifier
        Trained model
    explainer : lime_tabular.LimeTabularExplainer
        LIME explainer
    instance : np.ndarray
        Instance to explain
    num_features : int, default=50
        Number of features to include in explanation
        
    Returns
    -------
    str
        Natural language explanation
    """
    prediction = model.predict(instance.reshape(1, -1))[0]
    probability = np.max(model.predict_proba(instance.reshape(1, -1))) * 100
    
    exp = explainer.explain_instance(
        data_row=instance,
        predict_fn=model.predict_proba,
        num_features=num_features
    )
    
    explanation_list = exp.as_list()
    
    explanation = (f"The model predicts that the patient has a {probability:.0f}% "
                  f"probability of '{prediction}', based on the following factors:\n")
    
    for item, score in explanation_list:
        if score < 0.0:
            continue
        explanation += parse_lime_condition(item) + "\n"
    
    return explanation