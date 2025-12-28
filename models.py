"""
Model definitions and configurations for Future Location Prediction System
"""

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor


def get_model_configs(random_state=42):
    """
    Get configured models for training.
    
    Parameters:
    random_state: Random seed for reproducibility
    
    Returns:
    Dictionary of model configurations
    """
    return {
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        ),
        'Gradient Boosting': MultiOutputRegressor(
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=random_state
            )
        ),
        'Linear Regression': LinearRegression()
    }


def get_model_hyperparameters():
    """
    Get hyperparameter search spaces for model tuning.
    
    Returns:
    Dictionary of hyperparameter grids
    """
    return {
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5, 10]
        },
        'Gradient Boosting': {
            'estimator__n_estimators': [50, 100, 200],
            'estimator__max_depth': [3, 5, 7],
            'estimator__learning_rate': [0.01, 0.1, 0.2]
        },
        'Linear Regression': {}
    }

