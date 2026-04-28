import pandas as pd
from sklearn.linear_model import LinearRegression

def interpretationVIF(x):
    """Interpret VIF values for multicollinearity assessment."""
    if x <= 1:
        return 'Not correlated'
    elif x < 5:
        return 'Moderately correlated'
    elif x < 10:
        return 'Highly correlated'
    else:
        return 'Extremely highly correlated'

def calculateVIF(df, features):   
    '''
    Calculate VIF for each feature to detect multicollinearity.
    
    Interpretation:
    1       — features are not correlated
    1<VIF<5 — features are moderately correlated
    5≤VIF<10 — features are highly correlated
    VIF≥10  — high correlation between features and is cause for concern
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataframe containing the features
    features : list
        List of feature column names to calculate VIF for
    
    Returns:
    --------
    pandas.DataFrame with VIF, Tolerance, and Status columns
    '''
    
    vif, tolerance = {}, {}    
    
    for feature in features:
        # Extract all the other features for regression
        X = [f for f in features if f != feature]        
        
        # Prepare data
        X_data, y = df[X], df[feature]     
        
        # Calculate R²
        r2 = LinearRegression().fit(X_data, y).score(X_data, y)                
        
        # Calculate tolerance (with floor to avoid division by zero)
        tolerance[feature] = max(1 - r2, 1e-10)
        
        # Calculate VIF
        vif[feature] = 1 / tolerance[feature]    

    # Create result DataFrame
    R = pd.DataFrame({
        'VIF': vif, 
        'Tolerance': tolerance
    }).sort_values('VIF', ascending=False)
    
    # Add interpretation
    R['Status'] = R['VIF'].apply(interpretationVIF)
    
    return R