import os
import importlib

import traffic_prediction
from traffic_prediction.data_parser import parse_xml
from traffic_prediction.preprocessor import clean_time, enhance_features
from traffic_prediction.model_utils import load_model, predict_time
from traffic_prediction.predictor import FullPredictor
from dotenv import load_dotenv
from pathlib import Path
import sys

sys.modules['__main__'].FullPredictor = FullPredictor
load_dotenv()
importlib.reload(traffic_prediction.preprocessor)

LATEST_XML_PATH = Path(os.getenv("LATEST_XML_PATH", "trafficnews.xml"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", "traffic_model_final.pkl"))


def main():
    print("=" * 80)
    print("   HONG KONG TRAFFIC CLEARANCE TIME PREDICTION")
    print("=" * 80)
    print(f"XML File : {LATEST_XML_PATH}")
    print(f"Model    : {MODEL_PATH}")
    print("-" * 80)

    df = parse_xml(str(LATEST_XML_PATH))
    if df.empty:
        print("No valid messages parsed from XML.")
        return

    df = clean_time(df)
    print(f"Total messages parsed : {len(df)}")
    print(f"Start incidents       : {df['is_start'].sum()}\n")

    model = load_model(str(MODEL_PATH))
    if model is None:
        print("Failed to load model.")
        return

    # ==================== DEBUG: road_bound_nearby_encoded ====================
    print("\n" + "=" * 80)
    print("🔍 road_bound_nearby_encoded VALUES (after enhance_features)")
    print("=" * 80)

    df_start = df[df['is_start']].copy()
    df_enhanced = enhance_features(df_start)

    # Safe print - only print columns that actually exist
    if 'road_bound_nearby_encoded' in df_enhanced.columns:
        print(df_enhanced[['road_bound_nearby_encoded']].to_string(index=False))

        print("\nSummary of road_bound_nearby_encoded:")
        print(df_enhanced['road_bound_nearby_encoded'].describe())
    else:
        print("Column 'road_bound_nearby_encoded' not found!")

    print("=" * 80)
    # =======================================================================

    status, results = predict_time(model, df)

    if status == 1 and results:
        print("=" * 80)
        print("PREDICTION RESULTS")
        print("=" * 80)
        for i, res in enumerate(results, 1):
            print(f"\n{i}. Incident #{res['incident_number']}")
            print(f"   Location          : {res['location']}")
            print(f"   Type              : {res['incident_type'].replace('_', ' ').title()}")
            print(f"   Traffic Density   : {res['traffic_density']}")
            print(f"   Severity          : {res['severity']}")
            print(f"   Reported          : {res['reporting_time'].strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   Predicted Duration: {res['predicted_duration_minutes']:.1f} minutes")
            print(f"   Expected Clear    : {res['predicted_clearance_time'].strftime('%Y-%m-%d %H:%M:%S')}")
            print("-" * 70)
    else:
        print("No start incidents to predict.")


if __name__ == "__main__":
    main()