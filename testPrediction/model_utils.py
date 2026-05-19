import joblib
import pandas as pd
import numpy as np
from datetime import timedelta
import logging

# Import the FullPredictor class from the new file
from preprocessor import enhance_features

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model(filename='traffic_model_final.pkl'):
    try:
        model_dict = joblib.load(filename)
        logger.info(f"✅ Model loaded successfully from {filename}")
        return model_dict
    except FileNotFoundError:
        logger.error(f"❌ Model file not found: {filename}")
        return None
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        return None


def predict_time(model_dict, df):
    if model_dict is None:
        logger.error("No model loaded.")
        return 0, None

    df_start = df[df['is_start']].copy()
    if df_start.empty:
        logger.info("No NEW/UPDATED incidents found.")
        return 0, None

    # Feature engineering
    df_enhanced = enhance_features(df_start)

    predictor = model_dict.get('predictor')
    feature_cols = model_dict.get('feature_cols')

    if predictor is None or feature_cols is None:
        logger.error("Invalid model format.")
        return 0, None

    # Safety: make sure all required features exist (AFTER getting feature_cols)
    for col in feature_cols:
        if col not in df_enhanced.columns:
            if col in ['road_bound_nearby_encoded', 'number_of_lanes_closed',
                       'heavy_vehicle', 'is_weekend', 'is_peak_hour',
                       'is_night', 'is_tunnel', 'peak_and_major_road',
                       'is_emergency_repair']:
                df_enhanced[col] = 0
            else:
                df_enhanced[col] = 2   # safe default for numeric features

    X = df_enhanced[feature_cols]

    try:
        predictions = predictor.predict(X)
        predictions = np.clip(predictions, 10, 720)

        results = []
        for idx, row in df_enhanced.iterrows():
            clearance_time = row['time'] + timedelta(minutes=float(predictions[idx]))

            result = {
                'incident_number': row.get('incident_number', 'N/A'),
                'location': row.get('location', 'Unknown'),
                'incident_type': row.get('incident_type', 'Unknown'),
                'severity': int(row.get('severity_numeric', 2)),
                'traffic_density': row.get('traffic_density', 'Medium'),
                'reporting_time': row['time'],
                'predicted_duration_minutes': round(float(predictions[idx]), 1),
                'predicted_clearance_time': clearance_time
            }
            results.append(result)

        return 1, results

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return 0, None