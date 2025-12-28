"""
Future Location Prediction System
A Streamlit-based ML application for predicting future locations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta
import time
import utils

# Page configuration
st.set_page_config(
    page_title="Future Location Prediction System",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📍 Future Location Prediction System</h1>', unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'features_df' not in st.session_state:
    st.session_state.features_df = None
if 'models' not in st.session_state:
    st.session_state.models = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'features_engineered' not in st.session_state:
    st.session_state.features_engineered = False
if 'prediction_results' not in st.session_state:
    st.session_state.prediction_results = None

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["📊 Data Upload & Exploration", "🤖 Model Training", "🔮 Predictions", "📈 Performance Dashboard"]
)

# Page 1: Data Upload & Exploration
if page == "📊 Data Upload & Exploration":
    st.header("Data Upload & Exploration")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Location Dataset (CSV)",
        type=['csv'],
        help="Upload a CSV file with columns: timestamp, latitude, longitude"
    )
    
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            
            st.success(f"✅ Dataset loaded successfully! ({len(df)} rows, {len(df.columns)} columns)")
            
            # Display basic info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                missing = df.isnull().sum().sum()
                st.metric("Missing Values", missing)
            
            # Show data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Show column info
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes.astype(str),
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values
            })
            st.dataframe(col_info, use_container_width=True)
            
            # Check for required columns
            required_cols = ['latitude', 'longitude']
            has_lat = any('lat' in col.lower() for col in df.columns)
            has_lon = any('lon' in col.lower() for col in df.columns)
            
            if not (has_lat and has_lon):
                st.warning("⚠️ Warning: Could not find 'latitude' and 'longitude' columns. Please ensure your dataset has location data.")
            else:
                # Find actual column names
                lat_col = [col for col in df.columns if 'lat' in col.lower()][0]
                lon_col = [col for col in df.columns if 'lon' in col.lower()][0]
                
                # Rename for consistency
                df = df.rename(columns={lat_col: 'latitude', lon_col: 'longitude'})
                st.session_state.df = df
                
                # Statistics
                st.subheader("Location Statistics")
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Latitude**")
                    st.write(f"Min: {df['latitude'].min():.6f}")
                    st.write(f"Max: {df['latitude'].max():.6f}")
                    st.write(f"Mean: {df['latitude'].mean():.6f}")
                    st.write(f"Std: {df['latitude'].std():.6f}")
                
                with col2:
                    st.write("**Longitude**")
                    st.write(f"Min: {df['longitude'].min():.6f}")
                    st.write(f"Max: {df['longitude'].max():.6f}")
                    st.write(f"Mean: {df['longitude'].mean():.6f}")
                    st.write(f"Std: {df['longitude'].std():.6f}")
                
                # Visualizations
                st.subheader("Data Visualizations")
                
                # Distribution plots
                fig = make_subplots(
                    rows=1, cols=2,
                    subplot_titles=('Latitude Distribution', 'Longitude Distribution')
                )
                fig.add_trace(go.Histogram(x=df['latitude'], name='Latitude'), row=1, col=1)
                fig.add_trace(go.Histogram(x=df['longitude'], name='Longitude'), row=1, col=2)
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                # Map visualization
                st.subheader("Location Map")
                if len(df) > 0:
                    center_lat = df['latitude'].mean()
                    center_lon = df['longitude'].mean()
                    
                    # Create map
                    m = folium.Map(location=[center_lat, center_lon], zoom_start=10)
                    
                    # Sample points if too many
                    sample_size = min(1000, len(df))
                    sample_df = df.sample(n=sample_size) if len(df) > sample_size else df
                    
                    # Add markers
                    for idx, row in sample_df.iterrows():
                        folium.CircleMarker(
                            location=[row['latitude'], row['longitude']],
                            radius=3,
                            popup=f"Lat: {row['latitude']:.4f}, Lon: {row['longitude']:.4f}",
                            color='blue',
                            fill=True
                        ).add_to(m)
                    
                    st_folium(m, width=700, height=500)
                
                # Feature engineering button
                st.subheader("Feature Engineering")
                
                # Show existing results if available
                if st.session_state.features_engineered and st.session_state.features_df is not None:
                    features_df = st.session_state.features_df
                    st.success(f"✅ Features already engineered! ({len(features_df)} rows, {len(features_df.columns)} columns)")
                    
                    # Show feature summary
                    st.write("**Engineered Features:**")
                    feature_cols = [col for col in features_df.columns 
                                   if col not in ['latitude', 'longitude', 'timestamp']]
                    st.write(", ".join(feature_cols))
                    
                    # Show data info
                    with st.expander("📊 Feature Engineering Details", expanded=True):
                        st.write(f"**Original rows:** {len(df)}")
                        st.write(f"**Rows after engineering:** {len(features_df)}")
                        st.write(f"**Total features:** {len(features_df.columns)}")
                        st.write(f"**Feature columns:** {', '.join(feature_cols)}")
                        
                        # Show sample of engineered data
                        st.write("**Sample of engineered data:**")
                        display_cols = ['latitude', 'longitude', 'hour', 'day_of_week', 'distance', 'speed']
                        available_cols = [col for col in display_cols if col in features_df.columns]
                        st.dataframe(features_df[available_cols].head(10))
                
                if st.button("🔧 Engineer Features", type="primary"):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    try:
                        status_text.text("🔄 Starting feature engineering...")
                        progress_bar.progress(10)
                        
                        status_text.text("🔄 Processing timestamps...")
                        progress_bar.progress(20)
                        
                        status_text.text("🔄 Calculating temporal features...")
                        progress_bar.progress(40)
                        
                        status_text.text("🔄 Computing distances and speeds...")
                        progress_bar.progress(60)
                        
                        status_text.text("🔄 Creating lag features...")
                        progress_bar.progress(80)
                        
                        features_df = utils.engineer_features(df)
                        progress_bar.progress(90)
                        
                        status_text.text("🔄 Finalizing features...")
                        st.session_state.features_df = features_df
                        st.session_state.features_engineered = True
                        progress_bar.progress(100)
                        
                        status_text.text("✅ Complete!")
                        time.sleep(0.5)  # Brief pause to show completion
                        progress_bar.empty()
                        status_text.empty()
                        
                        # Force rerun to show results
                        st.rerun()
                        
                    except Exception as e:
                        progress_bar.empty()
                        status_text.empty()
                        st.error(f"❌ Error engineering features: {str(e)}")
                        st.exception(e)
                        st.info("💡 **Tips to fix:**\n"
                               "- Ensure your dataset has 'latitude' and 'longitude' columns (or 'latStart'/'lonStart')\n"
                               "- Check that location values are numeric\n"
                               "- Remove any rows with completely missing location data")
        
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
    
    else:
        st.info("👆 Please upload a CSV file to get started")

# Page 2: Model Training
elif page == "🤖 Model Training":
    st.header("Model Training")
    
    if st.session_state.features_df is None:
        st.warning("⚠️ Please upload data and engineer features first!")
        st.info("Go to 'Data Upload & Exploration' page to upload your dataset.")
    else:
        features_df = st.session_state.features_df
        
        st.subheader("Training Configuration")
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        with col2:
            random_state = st.number_input("Random State", 0, 1000, 42)
        
        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Training models... This may take a few moments."):
                try:
                    # Validate features_df
                    if features_df is None or len(features_df) == 0:
                        st.error("❌ No features available. Please engineer features first.")
                        st.stop()
                    
                    # Prepare features
                    X, y = utils.prepare_features(features_df)
                    st.session_state.feature_names = list(X.columns)
                    
                    # Validate prepared features
                    if len(X) == 0 or len(y) == 0:
                        st.error("❌ No valid data for training. Please check your dataset.")
                        st.stop()
                    
                    if len(X.columns) == 0:
                        st.error("❌ No valid features found. Please check feature engineering.")
                        st.stop()
                    
                    # Train models
                    models, metrics, X_test, y_test = utils.train_models(
                        X, y, test_size=test_size, random_state=random_state
                    )
                    
                    st.session_state.models = models
                    st.session_state.metrics = metrics
                    
                    st.success("✅ Models trained successfully!")
                    
                    # Display metrics
                    st.subheader("Model Performance")
                    
                    # Create metrics dataframe
                    metrics_df = pd.DataFrame(metrics).T
                    st.dataframe(metrics_df, use_container_width=True)
                    
                    # Visualize metrics
                    st.subheader("Performance Comparison")
                    
                    # Distance error comparison
                    fig = go.Figure()
                    model_names = list(metrics.keys())
                    mean_errors = [metrics[m]['Mean_Distance_Error_km'] for m in model_names]
                    median_errors = [metrics[m]['Median_Distance_Error_km'] for m in model_names]
                    
                    fig.add_trace(go.Bar(
                        x=model_names,
                        y=mean_errors,
                        name='Mean Distance Error (km)',
                        marker_color='lightblue'
                    ))
                    fig.add_trace(go.Bar(
                        x=model_names,
                        y=median_errors,
                        name='Median Distance Error (km)',
                        marker_color='lightcoral'
                    ))
                    
                    fig.update_layout(
                        title="Distance Error Comparison (km)",
                        xaxis_title="Model",
                        yaxis_title="Error (km)",
                        barmode='group',
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # R² scores
                    fig2 = go.Figure()
                    r2_lat = [metrics[m]['R2_Latitude'] for m in model_names]
                    r2_lon = [metrics[m]['R2_Longitude'] for m in model_names]
                    
                    fig2.add_trace(go.Bar(
                        x=model_names,
                        y=r2_lat,
                        name='R² Latitude',
                        marker_color='lightgreen'
                    ))
                    fig2.add_trace(go.Bar(
                        x=model_names,
                        y=r2_lon,
                        name='R² Longitude',
                        marker_color='lightyellow'
                    ))
                    
                    fig2.update_layout(
                        title="R² Score Comparison",
                        xaxis_title="Model",
                        yaxis_title="R² Score",
                        barmode='group',
                        height=400
                    )
                    st.plotly_chart(fig2, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error training models: {str(e)}")
                    st.exception(e)

# Page 3: Predictions
elif page == "🔮 Predictions":
    st.header("Future Location Predictions")
    
    if st.session_state.models is None:
        st.warning("⚠️ Please train models first!")
        st.info("Go to 'Model Training' page to train your models.")
    elif st.session_state.features_df is None:
        st.warning("⚠️ Please engineer features first!")
        st.info("Go to 'Data Upload & Exploration' page to engineer features.")
    else:
        models = st.session_state.models
        features_df = st.session_state.features_df
        
        st.subheader("Prediction Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            selected_model = st.selectbox("Select Model", list(models.keys()))
        with col2:
            hours_ahead = st.number_input("Hours Ahead", 1, 168, 1, 1)
        
        st.subheader("Input Location")
        col1, col2, col3 = st.columns(3)
        with col1:
            start_lat = st.number_input("Start Latitude", -90.0, 90.0, 
                                       features_df['latitude'].iloc[-1] if len(features_df) > 0 else 0.0, 
                                       0.0001)
        with col2:
            start_lon = st.number_input("Start Longitude", -180.0, 180.0, 
                                        features_df['longitude'].iloc[-1] if len(features_df) > 0 else 0.0, 
                                        0.0001)
        with col3:
            # Get default datetime
            if len(features_df) == 0:
                default_dt = datetime.now()
            else:
                default_dt = pd.to_datetime(features_df['timestamp'].iloc[-1])
            
            start_date = st.date_input("Start Date", value=default_dt.date())
            start_time_input = st.time_input("Start Time", value=default_dt.time())
            start_time = datetime.combine(start_date, start_time_input)
        
        # Add validation before button
        validation_errors = []
        if st.session_state.feature_names is None or len(st.session_state.feature_names) == 0:
            validation_errors.append("Feature names not available. Please retrain models.")
        if features_df is None or len(features_df) == 0:
            validation_errors.append("Features dataframe not available. Please engineer features.")
        if models is None or len(models) == 0:
            validation_errors.append("Models not trained. Please train models first.")
        
        if validation_errors:
            st.warning("⚠️ **Cannot make predictions:**")
            for error in validation_errors:
                st.write(f"- {error}")
        
        # Display previous prediction results if available
        if st.session_state.prediction_results is not None:
            result = st.session_state.prediction_results
            st.success("✅ Previous prediction results:")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Predicted Latitude", f"{result['pred_lat']:.6f}°")
            with col2:
                st.metric("Predicted Longitude", f"{result['pred_lon']:.6f}°")
            with col3:
                st.metric("Distance from Start", f"{result['distance']:.2f} km")
            
            # Show prediction details
            with st.expander("📋 Prediction Details", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Start Location:**")
                    st.write(f"- Latitude: {result['start_lat']:.6f}°")
                    st.write(f"- Longitude: {result['start_lon']:.6f}°")
                    st.write(f"- Time: {result['start_time']}")
                with col2:
                    st.write("**Predicted Location:**")
                    st.write(f"- Latitude: {result['pred_lat']:.6f}°")
                    st.write(f"- Longitude: {result['pred_lon']:.6f}°")
                    st.write(f"- Prediction Time: {result['pred_time']}")
                st.write(f"**Distance:** {result['distance']:.2f} km")
                st.write(f"**Time Horizon:** {result['hours_ahead']} hour(s) ahead")
                st.write(f"**Model Used:** {result['model_name']}")
            
            # Map visualization
            st.subheader("🗺️ Prediction Map")
            try:
                center_lat = (result['start_lat'] + result['pred_lat']) / 2
                center_lon = (result['start_lon'] + result['pred_lon']) / 2
                
                # Determine zoom level based on distance
                if result['distance'] > 100:
                    zoom = 5
                elif result['distance'] > 50:
                    zoom = 7
                elif result['distance'] > 10:
                    zoom = 9
                else:
                    zoom = 11
                
                m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom)
                
                # Start location
                folium.Marker(
                    location=[result['start_lat'], result['start_lon']],
                    popup=f"Start Location<br>Lat: {result['start_lat']:.6f}°<br>Lon: {result['start_lon']:.6f}°<br>Time: {result['start_time']}",
                    tooltip="Start Location",
                    icon=folium.Icon(color='green', icon='play', prefix='fa')
                ).add_to(m)
                
                # Predicted location
                folium.Marker(
                    location=[result['pred_lat'], result['pred_lon']],
                    popup=f"Predicted Location<br>Lat: {result['pred_lat']:.6f}°<br>Lon: {result['pred_lon']:.6f}°<br>Distance: {result['distance']:.2f} km<br>Time: {result['pred_time']}",
                    tooltip=f"Predicted ({result['distance']:.2f} km away)",
                    icon=folium.Icon(color='red', icon='flag', prefix='fa')
                ).add_to(m)
                
                # Draw line
                folium.PolyLine(
                    locations=[[result['start_lat'], result['start_lon']], [result['pred_lat'], result['pred_lon']]],
                    color='blue',
                    weight=3,
                    opacity=0.7,
                    popup=f"Distance: {result['distance']:.2f} km"
                ).add_to(m)
                
                # Add distance circle
                folium.Circle(
                    location=[result['start_lat'], result['start_lon']],
                    radius=result['distance'] * 1000,  # Convert km to meters
                    popup=f"Prediction radius: {result['distance']:.2f} km",
                    color='blue',
                    fill=False,
                    opacity=0.3
                ).add_to(m)
                
                st_folium(m, width=700, height=500)
            except Exception as map_error:
                st.warning(f"⚠️ Could not display map: {str(map_error)}")
                st.write("**Location coordinates:**")
                st.write(f"Start: ({result['start_lat']:.6f}, {result['start_lon']:.6f})")
                st.write(f"Predicted: ({result['pred_lat']:.6f}, {result['pred_lon']:.6f})")
            
            st.markdown("---")
        
        if st.button("🔮 Predict Location", type="primary", disabled=len(validation_errors) > 0):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("🔄 Preparing prediction...")
                progress_bar.progress(10)
                
                # Validate inputs
                if not (-90 <= start_lat <= 90):
                    raise ValueError(f"Invalid latitude: {start_lat}. Must be between -90 and 90.")
                if not (-180 <= start_lon <= 180):
                    raise ValueError(f"Invalid longitude: {start_lon}. Must be between -180 and 180.")
                
                model = models[selected_model]
                
                last_location = {
                    'latitude': float(start_lat),
                    'longitude': float(start_lon),
                    'timestamp': start_time
                }
                
                # Predict - need to pass feature_names
                feature_names = st.session_state.feature_names
                if feature_names is None or len(feature_names) == 0:
                    progress_bar.empty()
                    status_text.empty()
                    st.error("❌ Feature names not available. Please retrain models.")
                    st.stop()
                
                status_text.text("🔄 Building feature vector...")
                progress_bar.progress(30)
                
                # Debug info (can be removed later)
                with st.expander("🔍 Debug Info", expanded=False):
                    st.write(f"Feature names ({len(feature_names)}): {feature_names}")
                    st.write(f"Model type: {type(model)}")
                    st.write(f"Features DF shape: {features_df.shape if features_df is not None else 'None'}")
                    st.write(f"Input location: Lat={start_lat}, Lon={start_lon}")
                    st.write(f"Hours ahead: {hours_ahead}")
                
                status_text.text("🔄 Making prediction...")
                progress_bar.progress(60)
                
                try:
                    pred_lat, pred_lon = utils.predict_future_location(
                        model, last_location, features_df, feature_names, hours_ahead
                    )
                except Exception as pred_error:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Prediction failed: {str(pred_error)}")
                    st.exception(pred_error)
                    st.info("💡 **Try:**\n"
                           "- Check that all required features are available\n"
                           "- Verify the model was trained successfully\n"
                           "- Ensure input coordinates are valid")
                    st.stop()
                
                progress_bar.progress(80)
                
                # Validate predictions
                if np.isnan(pred_lat) or np.isnan(pred_lon) or np.isinf(pred_lat) or np.isinf(pred_lon):
                    progress_bar.empty()
                    status_text.empty()
                    st.error("❌ Prediction resulted in invalid values (NaN or Inf). Please check your input data.")
                    st.write(f"Predicted values: Lat={pred_lat}, Lon={pred_lon}")
                    st.stop()
                
                status_text.text("🔄 Calculating distance...")
                progress_bar.progress(90)
                
                # Calculate distance
                distance = utils.haversine_distance(start_lat, start_lon, pred_lat, pred_lon)
                
                progress_bar.progress(100)
                status_text.text("✅ Complete!")
                time.sleep(0.5)  # Brief pause to show completion
                
                # Store results in session state
                st.session_state.prediction_results = {
                    'pred_lat': pred_lat,
                    'pred_lon': pred_lon,
                    'start_lat': start_lat,
                    'start_lon': start_lon,
                    'distance': distance,
                    'start_time': start_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'pred_time': (start_time + timedelta(hours=hours_ahead)).strftime('%Y-%m-%d %H:%M:%S'),
                    'hours_ahead': hours_ahead,
                    'model_name': selected_model
                }
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                # Force rerun to display results
                st.rerun()
                
            except Exception as e:
                progress_bar.empty()
                status_text.empty()
                st.error(f"❌ Error making prediction: {str(e)}")
                st.exception(e)
                
                # Show helpful information even on error
                st.info("💡 **Troubleshooting:**\n"
                       "- Ensure models are trained\n"
                       "- Check that feature names are available\n"
                       "- Verify input coordinates are valid (latitude: -90 to 90, longitude: -180 to 180)\n"
                       "- Try retraining models if the error persists")

# Page 4: Performance Dashboard
elif page == "📈 Performance Dashboard":
    st.header("Performance Dashboard")
    
    if st.session_state.metrics is None:
        st.warning("⚠️ Please train models first!")
        st.info("Go to 'Model Training' page to train your models.")
    else:
        metrics = st.session_state.metrics
        models = st.session_state.models
        feature_names = st.session_state.feature_names
        
        # Overall metrics table
        st.subheader("Model Performance Metrics")
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.highlight_min(axis=0, subset=['Mean_Distance_Error_km', 'Median_Distance_Error_km']), 
                    use_container_width=True)
        
        # Feature importance
        st.subheader("Feature Importance")
        
        if feature_names:
            importances = utils.get_feature_importance(models, feature_names)
            
            selected_model = st.selectbox("Select Model for Feature Importance", list(models.keys()))
            
            if selected_model in importances:
                imp_dict = importances[selected_model]
                imp_df = pd.DataFrame({
                    'Feature': list(imp_dict.keys()),
                    'Importance': list(imp_dict.values())
                }).sort_values('Importance', ascending=False)
                
                # Bar chart
                fig = px.bar(
                    imp_df.head(10),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title=f"Top 10 Feature Importances - {selected_model}",
                    labels={'Importance': 'Importance Score', 'Feature': 'Feature Name'}
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
        
        # Detailed metrics visualization
        st.subheader("Detailed Metrics Visualization")
        
        model_names = list(metrics.keys())
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Mean Distance Error (km)', 'R² Scores', 
                          'MAE Latitude', 'MAE Longitude'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        # Mean distance error
        fig.add_trace(
            go.Bar(x=model_names, 
                  y=[metrics[m]['Mean_Distance_Error_km'] for m in model_names],
                  name='Mean Distance Error',
                  marker_color='coral'),
            row=1, col=1
        )
        
        # R² scores
        fig.add_trace(
            go.Bar(x=model_names,
                  y=[metrics[m]['R2_Latitude'] for m in model_names],
                  name='R² Latitude',
                  marker_color='lightblue'),
            row=1, col=2
        )
        fig.add_trace(
            go.Bar(x=model_names,
                  y=[metrics[m]['R2_Longitude'] for m in model_names],
                  name='R² Longitude',
                  marker_color='lightgreen'),
            row=1, col=2
        )
        
        # MAE Latitude
        fig.add_trace(
            go.Bar(x=model_names,
                  y=[metrics[m]['MAE_Latitude'] for m in model_names],
                  name='MAE Latitude',
                  marker_color='orange'),
            row=2, col=1
        )
        
        # MAE Longitude
        fig.add_trace(
            go.Bar(x=model_names,
                  y=[metrics[m]['MAE_Longitude'] for m in model_names],
                  name='MAE Longitude',
                  marker_color='purple'),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=True, title_text="Comprehensive Performance Metrics")
        fig.update_xaxes(title_text="Model", row=2, col=1)
        fig.update_xaxes(title_text="Model", row=2, col=2)
        fig.update_yaxes(title_text="Error (km)", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=1, col=2)
        fig.update_yaxes(title_text="Error (degrees)", row=2, col=1)
        fig.update_yaxes(title_text="Error (degrees)", row=2, col=2)
        
        st.plotly_chart(fig, use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("""
This application predicts future locations based on temporal movement patterns using machine learning.

**Features:**
- 📊 Data exploration and visualization
- 🤖 Multiple ML models (RF, GB, LR)
- 🔮 Future location predictions
- 📈 Performance metrics dashboard
""")

