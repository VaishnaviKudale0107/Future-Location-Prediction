# Future Location Prediction System

A comprehensive machine learning web application for predicting future locations based on temporal movement patterns. Built with Streamlit, this system provides an interactive interface for data exploration, model training, and location predictions.

## Features

- 📊 **Data Upload & Exploration**: Upload CSV datasets, visualize location data, and explore statistics
- 🔧 **Feature Engineering**: Automatic extraction of temporal patterns (hour, day, time differences, distances, speeds)
- 🤖 **Multiple ML Models**: Train and compare Random Forest, Gradient Boosting, and Linear Regression models
- 🔮 **Future Location Predictions**: Predict future latitude/longitude given a start location and time horizon
- 📈 **Performance Dashboard**: Comprehensive metrics (MAE, RMSE, R²) and feature importance visualizations
- 🗺️ **Interactive Maps**: Visualize actual vs predicted locations using Folium maps

## Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Start the Streamlit application:
```bash
streamlit run app.py
```

2. The application will open in your browser at `http://localhost:8501`

3. Follow these steps:
   - **Data Upload & Exploration**: Upload your location dataset (CSV format)
   - **Model Training**: Engineer features and train ML models
   - **Predictions**: Make future location predictions
   - **Performance Dashboard**: View detailed metrics and feature importance

## Dataset Format

Your CSV file should contain the following columns:
- `latitude` (or column with "lat" in name): Latitude values
- `longitude` (or column with "lon" in name): Longitude values
- `timestamp` (or `time`/`date`): Timestamp column (optional, will be generated if missing)

Example:
```csv
timestamp,latitude,longitude
2024-01-01 00:00:00,40.7128,-74.0060
2024-01-01 01:00:00,40.7130,-74.0062
...
```

**Alternative Format (Event-based):**
The system also supports datasets with start/end locations:
```csv
ID,eventTimeStart,eventTimeEnd,latStart,lonStart,latEnd,lonEnd
162,2017-03-22 16:50:25,2017-03-22 17:14:26,38.7735368,-9.168737,38.76522,-9.098054
...
```

## Model Performance Metrics

The system calculates:
- **Mean Absolute Error (MAE)**: Average prediction error
- **Root Mean Squared Error (RMSE)**: Penalizes larger errors
- **R² Score**: Coefficient of determination
- **Distance Error (km)**: Haversine distance between predicted and actual locations

## Features Engineered

- Temporal features: hour, day of week, day of month, month, is_weekend
- Movement features: time difference, distance between points, speed
- Spatial features: previous location, rolling mean location

## Technologies Used

- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning models
- **Pandas**: Data manipulation
- **Plotly**: Interactive visualizations
- **Folium**: Map visualizations
- **NumPy**: Numerical computations

## Project Structure

```
Future-Location-Prediction/
├── app.py              # Main Streamlit application
├── utils.py            # Feature engineering and ML utilities
├── models.py           # Model configurations
├── main.py             # Alternative entry point
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── pyproject.toml      # Project metadata
├── .streamlit/         # Streamlit configuration
│   └── config.toml
└── .replit             # Replit configuration
```

## Notes

- The system uses the Haversine formula to calculate distances in kilometers
- Models are trained on temporal and spatial patterns
- Feature engineering automatically handles missing values and creates lag features
- The application supports datasets of various sizes (samples large datasets for visualization)
- Results persist across page navigation using Streamlit session state

## License

This project is open source and available for educational and research purposes.
