"""
Utility functions for Future Location Prediction System
Includes feature engineering, model training, and distance calculations
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from math import radians, sin, cos, sqrt, atan2
import joblib


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points on Earth (in kilometers)
    using the Haversine formula.
    
    Parameters:
    lat1, lon1: Latitude and longitude of first point (in decimal degrees)
    lat2, lon2: Latitude and longitude of second point (in decimal degrees)
    
    Returns:
    Distance in kilometers
    """
    # Earth radius in kilometers
    R = 6371.0
    
    # Convert to radians
    lat1_rad = radians(lat1)
    lon1_rad = radians(lon1)
    lat2_rad = radians(lat2)
    lon2_rad = radians(lon2)
    
    # Calculate differences
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    # Haversine formula
    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    
    distance = R * c
    return distance


def engineer_features(df):
    """
    Engineer temporal and spatial features from location data.
    
    Parameters:
    df: DataFrame with columns including timestamp, latitude, longitude
        Also supports: eventTimeStart, latStart, lonStart, latEnd, lonEnd format
    
    Returns:
    DataFrame with engineered features
    """
    if df is None or len(df) == 0:
        raise ValueError("DataFrame is empty or None")
    
    df = df.copy()
    
    # Handle different dataset formats
    # Format 1: eventTimeStart, latStart, lonStart, latEnd, lonEnd
    if 'eventTimeStart' in df.columns:
        # Convert to standard format
        df['timestamp'] = pd.to_datetime(df['eventTimeStart'], errors='coerce')
        # Use start location as primary, end location for distance calculation
        if 'latStart' in df.columns:
            df['latitude'] = pd.to_numeric(df['latStart'], errors='coerce')
        if 'lonStart' in df.columns:
            df['longitude'] = pd.to_numeric(df['lonStart'], errors='coerce')
        # Calculate distance from start to end
        if all(col in df.columns for col in ['latStart', 'lonStart', 'latEnd', 'lonEnd']):
            try:
                df['distance'] = df.apply(
                    lambda row: haversine_distance(
                        row['latStart'], row['lonStart'],
                        row['latEnd'], row['lonEnd']
                    ) if pd.notna(row['latStart']) and pd.notna(row['lonStart']) 
                       and pd.notna(row['latEnd']) and pd.notna(row['lonEnd']) else 0.0,
                    axis=1
                )
            except Exception as e:
                df['distance'] = 0.0
    # Format 2: Standard timestamp, latitude, longitude
    else:
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        elif 'time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['time'], errors='coerce')
        elif 'date' in df.columns:
            df['timestamp'] = pd.to_datetime(df['date'], errors='coerce')
        else:
            # If no timestamp column, create one from index
            df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(df), freq='1H')
        
        # Ensure latitude and longitude are numeric
        if 'latitude' in df.columns:
            df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
        if 'longitude' in df.columns:
            df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    
    # Check if we have required columns
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns (or latStart/lonStart)")
    
    # Remove rows with missing critical values before processing
    initial_len = len(df)
    df = df.dropna(subset=['latitude', 'longitude'])
    if len(df) == 0:
        raise ValueError("No valid rows with latitude and longitude after removing missing values")
    
    # Sort by timestamp (handle NaT values)
    if 'timestamp' in df.columns:
        # Sort, putting NaT values at the end
        df = df.sort_values('timestamp', na_position='last').reset_index(drop=True)
        # Fill NaT with a default timestamp if all are NaT
        if df['timestamp'].isna().all():
            df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(df), freq='1H')
    
    # Extract temporal features (handle NaT)
    if 'timestamp' in df.columns:
        df['hour'] = df['timestamp'].dt.hour.fillna(12)  # Default to noon if NaT
        df['day_of_week'] = df['timestamp'].dt.dayofweek.fillna(0)  # Default to Monday
        df['day_of_month'] = df['timestamp'].dt.day.fillna(1)  # Default to 1st
        df['month'] = df['timestamp'].dt.month.fillna(1)  # Default to January
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Time differences (in hours)
        time_diffs = df['timestamp'].diff().dt.total_seconds() / 3600
        df['time_diff'] = time_diffs.fillna(0)
    else:
        # If no timestamp, create default temporal features
        df['hour'] = 12
        df['day_of_week'] = 0
        df['day_of_month'] = 1
        df['month'] = 1
        df['is_weekend'] = 0
        df['time_diff'] = 1.0  # Default 1 hour
    
    # Calculate distances between consecutive points (if not already calculated)
    if 'distance' not in df.columns or df['distance'].isna().all() or (df['distance'] == 0).all():
        df['distance'] = 0.0
        for i in range(1, len(df)):
            try:
                lat1 = df.loc[i-1, 'latitude']
                lon1 = df.loc[i-1, 'longitude']
                lat2 = df.loc[i, 'latitude']
                lon2 = df.loc[i, 'longitude']
                
                if pd.notna(lat1) and pd.notna(lon1) and pd.notna(lat2) and pd.notna(lon2):
                    df.loc[i, 'distance'] = haversine_distance(float(lat1), float(lon1), float(lat2), float(lon2))
            except (ValueError, TypeError, KeyError) as e:
                df.loc[i, 'distance'] = 0.0
                continue
    
    # Ensure distance is numeric
    df['distance'] = pd.to_numeric(df['distance'], errors='coerce').fillna(0.0)
    df['time_diff'] = pd.to_numeric(df['time_diff'], errors='coerce').fillna(1.0)
    
    # Calculate speed (km/h) - avoid division by zero
    df['speed'] = df['distance'] / (df['time_diff'].replace(0, 0.001) + 0.001)
    df['speed'] = pd.to_numeric(df['speed'], errors='coerce').fillna(0.0)
    
    # Lag features (previous location)
    df['prev_lat'] = df['latitude'].shift(1)
    df['prev_lon'] = df['longitude'].shift(1)
    
    # Fill first row's previous location with its own location
    if len(df) > 0:
        df.loc[0, 'prev_lat'] = df.loc[0, 'latitude']
        df.loc[0, 'prev_lon'] = df.loc[0, 'longitude']
    
    # Fill any remaining NaN in prev_lat/prev_lon
    df['prev_lat'] = df['prev_lat'].fillna(df['latitude'])
    df['prev_lon'] = df['prev_lon'].fillna(df['longitude'])
    
    # Rolling statistics
    if len(df) > 0:
        window = min(5, max(1, len(df)))
        df['rolling_mean_lat'] = df['latitude'].rolling(window=window, min_periods=1).mean()
        df['rolling_mean_lon'] = df['longitude'].rolling(window=window, min_periods=1).mean()
        # Fill any remaining NaN
        df['rolling_mean_lat'] = df['rolling_mean_lat'].fillna(df['latitude'])
        df['rolling_mean_lon'] = df['rolling_mean_lon'].fillna(df['longitude'])
    else:
        df['rolling_mean_lat'] = df['latitude']
        df['rolling_mean_lon'] = df['longitude']
    
    # Final cleanup - remove any rows that still have NaN in critical columns
    df = df.dropna(subset=['latitude', 'longitude', 'prev_lat', 'prev_lon'])
    
    if len(df) == 0:
        raise ValueError("No valid rows remaining after feature engineering")
    
    return df


def prepare_features(df):
    """
    Prepare feature matrix for model training.
    
    Parameters:
    df: DataFrame with engineered features
    
    Returns:
    X: Feature matrix
    y: Target variables (latitude, longitude)
    """
    if df is None or len(df) == 0:
        raise ValueError("DataFrame is empty or None")
    
    if 'latitude' not in df.columns or 'longitude' not in df.columns:
        raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns")
    
    feature_columns = [
        'hour', 'day_of_week', 'day_of_month', 'month', 'is_weekend',
        'time_diff', 'distance', 'speed',
        'prev_lat', 'prev_lon',
        'rolling_mean_lat', 'rolling_mean_lon'
    ]
    
    # Select only columns that exist
    available_features = [col for col in feature_columns if col in df.columns]
    
    if len(available_features) == 0:
        raise ValueError("No valid feature columns found in DataFrame")
    
    X = df[available_features].copy()
    
    # Fill any remaining NaN values
    for col in X.columns:
        if X[col].dtype in ['object', 'category']:
            mode_val = X[col].mode()
            X[col] = X[col].fillna(mode_val[0] if len(mode_val) > 0 else 0)
        else:
            median_val = X[col].median()
            if pd.isna(median_val):
                X[col] = X[col].fillna(0)
            else:
                X[col] = X[col].fillna(median_val)
    
    # Ensure all values are numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    
    # Prepare target variables
    y = df[['latitude', 'longitude']].values
    
    # Ensure y is numeric
    y = pd.DataFrame(y, columns=['latitude', 'longitude'])
    y['latitude'] = pd.to_numeric(y['latitude'], errors='coerce')
    y['longitude'] = pd.to_numeric(y['longitude'], errors='coerce')
    y = y.values
    
    # Remove any rows with NaN in X or y
    valid_mask = ~(np.isnan(X.values).any(axis=1) | np.isnan(y).any(axis=1))
    X = X[valid_mask]
    y = y[valid_mask]
    
    if len(X) == 0 or len(y) == 0:
        raise ValueError("No valid rows after preparing features")
    
    return X, y


def train_models(X, y, test_size=0.2, random_state=42):
    """
    Train multiple ML models and return their performance metrics.
    
    Parameters:
    X: Feature matrix
    y: Target variables (latitude, longitude)
    test_size: Proportion of data for testing
    random_state: Random seed
    
    Returns:
    models: Dictionary of trained models
    metrics: Dictionary of performance metrics
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    models = {}
    metrics = {}
    
    # Define models - use MultiOutputRegressor for models that don't support multi-output natively
    model_configs = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1),
        'Gradient Boosting': MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, random_state=random_state)),
        'Linear Regression': LinearRegression()
    }
    
    # Train each model
    for name, model in model_configs.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics for latitude
        mae_lat = mean_absolute_error(y_test[:, 0], y_pred[:, 0])
        rmse_lat = np.sqrt(mean_squared_error(y_test[:, 0], y_pred[:, 0]))
        r2_lat = r2_score(y_test[:, 0], y_pred[:, 0])
        
        # Calculate metrics for longitude
        mae_lon = mean_absolute_error(y_test[:, 1], y_pred[:, 1])
        rmse_lon = np.sqrt(mean_squared_error(y_test[:, 1], y_pred[:, 1]))
        r2_lon = r2_score(y_test[:, 1], y_pred[:, 1])
        
        # Calculate distance-based error (in kilometers)
        distances = []
        for i in range(len(y_test)):
            dist = haversine_distance(
                y_test[i, 0], y_test[i, 1],
                y_pred[i, 0], y_pred[i, 1]
            )
            distances.append(dist)
        
        mean_distance_error = np.mean(distances)
        median_distance_error = np.median(distances)
        
        metrics[name] = {
            'MAE_Latitude': mae_lat,
            'RMSE_Latitude': rmse_lat,
            'R2_Latitude': r2_lat,
            'MAE_Longitude': mae_lon,
            'RMSE_Longitude': rmse_lon,
            'R2_Longitude': r2_lon,
            'Mean_Distance_Error_km': mean_distance_error,
            'Median_Distance_Error_km': median_distance_error
        }
        
        models[name] = model
    
    return models, metrics, X_test, y_test


def get_feature_importance(models, feature_names):
    """
    Extract feature importance from trained models.
    
    Parameters:
    models: Dictionary of trained models
    feature_names: List of feature names
    
    Returns:
    Dictionary of feature importances for each model
    """
    importances = {}
    
    for name, model in models.items():
        # Handle MultiOutputRegressor wrapper
        actual_model = model.estimators_[0] if hasattr(model, 'estimators_') else model
        
        if hasattr(actual_model, 'feature_importances_'):
            # For MultiOutputRegressor, average importances across outputs
            if hasattr(model, 'estimators_'):
                # Average feature importances across all estimators (outputs)
                avg_importance = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
                importances[name] = dict(zip(feature_names, avg_importance))
            else:
                importances[name] = dict(zip(feature_names, actual_model.feature_importances_))
        elif hasattr(actual_model, 'coef_'):
            # For linear regression, use absolute coefficients
            coef = np.abs(actual_model.coef_)
            # Average across both outputs (lat and lon)
            if coef.ndim > 1:
                coef = np.mean(coef, axis=0)
            importances[name] = dict(zip(feature_names, coef))
        else:
            importances[name] = {feat: 0 for feat in feature_names}
    
    return importances


def predict_future_location(model, last_location, features_df, feature_names, hours_ahead=1):
    """
    Predict future location given a trained model and current location.
    
    Parameters:
    model: Trained model
    last_location: Dictionary with 'latitude', 'longitude', 'timestamp'
    features_df: DataFrame with engineered features (for reference)
    feature_names: List of feature names used during training (in correct order)
    hours_ahead: Number of hours to predict ahead
    
    Returns:
    Predicted latitude and longitude
    """
    # Create feature vector for prediction
    timestamp = pd.to_datetime(last_location['timestamp'])
    future_timestamp = timestamp + pd.Timedelta(hours=hours_ahead)
    
    # Get feature template from the last row of features_df
    if len(features_df) > 0:
        feature_row = features_df.iloc[-1].copy()
        # Convert to dict for easier manipulation
        feature_dict = feature_row.to_dict()
    else:
        # Create default feature row
        feature_dict = {
            'hour': future_timestamp.hour,
            'day_of_week': future_timestamp.dayofweek,
            'day_of_month': future_timestamp.day,
            'month': future_timestamp.month,
            'is_weekend': 1 if future_timestamp.dayofweek >= 5 else 0,
            'time_diff': hours_ahead,
            'distance': 0,
            'speed': 0,
            'prev_lat': last_location['latitude'],
            'prev_lon': last_location['longitude'],
            'rolling_mean_lat': last_location['latitude'],
            'rolling_mean_lon': last_location['longitude']
        }
    
    # Update temporal features
    feature_dict['hour'] = future_timestamp.hour
    feature_dict['day_of_week'] = future_timestamp.dayofweek
    feature_dict['day_of_month'] = future_timestamp.day
    feature_dict['month'] = future_timestamp.month
    feature_dict['is_weekend'] = 1 if future_timestamp.dayofweek >= 5 else 0
    feature_dict['time_diff'] = hours_ahead
    feature_dict['prev_lat'] = last_location['latitude']
    feature_dict['prev_lon'] = last_location['longitude']
    
    # Update rolling means if they exist
    if 'rolling_mean_lat' in feature_dict:
        feature_dict['rolling_mean_lat'] = last_location['latitude']
    if 'rolling_mean_lon' in feature_dict:
        feature_dict['rolling_mean_lon'] = last_location['longitude']
    
    # Create feature vector using the exact same feature names and order as training
    X_pred = []
    for feat_name in feature_names:
        if feat_name in feature_dict:
            val = feature_dict[feat_name]
            # Handle NaN values
            if pd.isna(val):
                # Fill NaN with appropriate defaults
                if 'lat' in feat_name.lower():
                    val = last_location['latitude']
                elif 'lon' in feat_name.lower():
                    val = last_location['longitude']
                else:
                    val = 0
            try:
                X_pred.append(float(val))
            except (ValueError, TypeError):
                # If conversion fails, use default
                if 'lat' in feat_name.lower():
                    X_pred.append(float(last_location['latitude']))
                elif 'lon' in feat_name.lower():
                    X_pred.append(float(last_location['longitude']))
                else:
                    X_pred.append(0.0)
        else:
            # Fill missing features with default values
            if 'lat' in feat_name.lower():
                X_pred.append(float(last_location['latitude']))
            elif 'lon' in feat_name.lower():
                X_pred.append(float(last_location['longitude']))
            else:
                X_pred.append(0.0)
    
    X_pred = np.array(X_pred, dtype=np.float64).reshape(1, -1)
    
    # Ensure no NaN or inf values
    if np.any(np.isnan(X_pred)) or np.any(np.isinf(X_pred)):
        # Replace NaN/Inf with 0
        X_pred = np.nan_to_num(X_pred, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Make prediction
    try:
        prediction = model.predict(X_pred)
        
        # Debug: print prediction shape
        # print(f"Prediction shape: {prediction.shape}, type: {type(prediction)}")
        
        # Handle different prediction output shapes
        if isinstance(prediction, np.ndarray):
            if prediction.ndim == 1:
                # Single output array
                if len(prediction) >= 2:
                    pred_lat, pred_lon = float(prediction[0]), float(prediction[1])
                elif len(prediction) == 1:
                    # Only one value, duplicate it
                    pred_lat = pred_lon = float(prediction[0])
                else:
                    raise ValueError(f"Unexpected prediction shape: {prediction.shape}")
            elif prediction.ndim == 2:
                # 2D array - should be (1, 2) for single prediction
                if prediction.shape[0] == 1 and prediction.shape[1] >= 2:
                    pred_lat, pred_lon = float(prediction[0, 0]), float(prediction[0, 1])
                elif prediction.shape[0] >= 2 and prediction.shape[1] == 1:
                    # Transposed: (2, 1)
                    pred_lat, pred_lon = float(prediction[0, 0]), float(prediction[1, 0])
                else:
                    raise ValueError(f"Unexpected 2D prediction shape: {prediction.shape}")
            else:
                raise ValueError(f"Unexpected prediction dimensions: {prediction.ndim}")
        elif isinstance(prediction, (list, tuple)):
            # List or tuple
            if len(prediction) >= 2:
                pred_lat, pred_lon = float(prediction[0]), float(prediction[1])
            else:
                raise ValueError(f"Prediction list/tuple too short: {len(prediction)}")
        else:
            # Try to convert to array
            pred_array = np.array(prediction)
            if pred_array.ndim == 1 and len(pred_array) >= 2:
                pred_lat, pred_lon = float(pred_array[0]), float(pred_array[1])
            elif pred_array.ndim == 2:
                pred_lat, pred_lon = float(pred_array[0, 0]), float(pred_array[0, 1])
            else:
                raise ValueError(f"Cannot handle prediction type: {type(prediction)}, shape: {pred_array.shape}")
        
        # Validate the predictions
        if np.isnan(pred_lat) or np.isnan(pred_lon):
            raise ValueError(f"Prediction resulted in NaN values: lat={pred_lat}, lon={pred_lon}")
        if np.isinf(pred_lat) or np.isinf(pred_lon):
            raise ValueError(f"Prediction resulted in Inf values: lat={pred_lat}, lon={pred_lon}")
            
    except Exception as e:
        error_msg = f"Prediction failed: {str(e)}. "
        error_msg += f"Feature shape: {X_pred.shape}, "
        error_msg += f"Feature names count: {len(feature_names)}, "
        error_msg += f"Model type: {type(model)}"
        raise ValueError(error_msg) from e
    
    return float(pred_lat), float(pred_lon)  # latitude, longitude

