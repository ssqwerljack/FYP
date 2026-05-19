import pandas as pd
import re
import requests
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, SafetySetting, HarmCategory, HarmBlockThreshold
import numpy as np
import category_encoders as ce

# ====================== GEMINI SETUP ======================
vertexai.init(project="plenary-utility-463205-b7", location="us-west1")

model = GenerativeModel(
    model_name="gemini-2.5-flash",
    safety_settings=[
        SafetySetting(category=HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH),
        SafetySetting(category=HarmCategory.HARM_CATEGORY_HARASSMENT, threshold=HarmBlockThreshold.BLOCK_ONLY_HIGH),
    ]
)

generation_config = GenerationConfig(temperature=0.1, max_output_tokens=200)


def get_severity_from_gemini(eng_text):
    if not eng_text or str(eng_text).strip() == "":
        return 2

    prompt = f"""
You are a Hong Kong traffic expert. Classify this incident severity as a number only:

Incident: {eng_text}

Rules:
1 = Low (minor disruption)
2 = Medium (normal lane blockage, busy traffic)
3 = High (multiple lanes blocked, serious accident)
4 = Extreme (all lanes closed, major danger)

Return **only** one number: 1, 2, 3 or 4.
"""

    try:
        response = model.generate_content(prompt, generation_config=generation_config)
        text = response.text.strip() if response and response.text else ""
        for char in text:
            if char in ['1', '2', '3', '4']:
                return int(char)
        return 2
    except Exception as e:
        print(f"[DEBUG] Gemini severity error: {e} → default 2")
        return 2


def add_weather_from_api(df):
    """Fetch latest rainfall and use Gemini to match nearest weather station"""
    print("[DEBUG] Fetching latest hourly rainfall from HKO API...")

    try:
        url = "https://data.weather.gov.hk/weatherAPI/opendata/hourlyRainfall.php?lang=en"
        response = requests.get(url, timeout=15)
        data = response.json()

        rainfall_dict = {}
        for station in data.get("hourlyRainfall", []):
            station_name = station.get("automaticWeatherStation", "").strip()
            value = float(station.get("value", 0))
            rainfall_dict[station_name.lower()] = value

        print(f"[DEBUG] Fetched rainfall from {len(rainfall_dict)} stations.")

        def get_weather_numeric(row):
            location_text = f"{row.get('location', '')} {row.get('eng_text', '')}".strip()
            print(f"[DEBUG] Incident location: {location_text[:100]}...")

            prompt = f"""
You are a Hong Kong geography expert.
Given this incident: "{location_text}"

From the list below, return **ONLY** the exact name of the closest weather station.

List: {list(rainfall_dict.keys())}

Answer with only the station name.
"""

            try:
                response = model.generate_content(prompt, generation_config=generation_config)
                station_name_raw = response.text.strip()
                station_name = station_name_raw.lower()

                # Improved matching: try exact, then partial match
                rainfall_value = 0
                matched_station = "Unknown"

                if station_name in rainfall_dict:
                    rainfall_value = rainfall_dict[station_name]
                    matched_station = station_name_raw
                else:
                    # Fallback: find best partial match
                    for real_station in rainfall_dict.keys():
                        if real_station in station_name or station_name in real_station:
                            rainfall_value = rainfall_dict[real_station]
                            matched_station = real_station
                            break

                weather_numeric = 2 if rainfall_value > 0 else 1

                print(f"[DEBUG] Gemini suggested: '{station_name_raw}' → Best match: '{matched_station}' | Rain: {rainfall_value}mm → {'Rainy' if weather_numeric==2 else 'Normal'}")

                return weather_numeric

            except Exception as e:
                print(f"[DEBUG] Gemini failed: {e} → default Normal")
                return 1

        df['weather_numeric'] = df.apply(get_weather_numeric, axis=1)
        df['weather'] = df['weather_numeric'].map({1: 'normal', 2: 'rainy'})

        print("[DEBUG] Weather assignment completed.")

    except Exception as e:
        print(f"[DEBUG] Weather API error: {e} → All set to Normal")
        df['weather_numeric'] = 1
        df['weather'] = 'normal'

    return df


def enhance_features(df):
    df = df.copy()

    print("[DEBUG] Starting feature engineering...")

    # Time features
    df['hour'] = df['time'].dt.hour
    df['day_of_week'] = df['time'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_peak_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df['is_night'] = df['hour'].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df['season'] = ((df['time'].dt.month % 12 + 3) // 3).astype(int)

    # Text features
    text_lower = df['eng_text'].str.lower().fillna('')

    df['is_emergency_repair'] = text_lower.str.contains('emergency|urgent', na=False).astype(int)
    df['heavy_vehicle'] = text_lower.str.contains('heavy traffic', na=False).astype(int) + 1
    df['number_of_lanes_closed'] = df['eng_text'].apply(count_lanes_closed)

    df['road_type'] = df['location'].apply(extract_road_type)
    df['direction_type'] = df.apply(extract_direction, axis=1)
    df['location_direction'] = df.apply(
        lambda row: extract_bound_nearby(row['eng_text'], row['location']), axis=1
    )

    # ==================== Road Bound Nearby Target Encoding ====================
    # 1. Create road_bound_nearby from live XML
    df['road_bound_nearby'] = df.apply(
        lambda row: extract_bound_nearby(row['eng_text'], row['location']),
        axis=1
    ).astype(str)

    print(f"[DEBUG] Live road_bound_nearby: {df['road_bound_nearby'].tolist()}")

    # 2. Load historical training data to get real encoded values
    try:
        df_historical = pd.read_csv('df_training.csv')
        print(f"[DEBUG] Loaded {len(df_historical)} historical cases from df_training.csv")

        # Create lookup dictionary: road_bound_nearby → road_bound_nearby_encoded
        historical_map = dict(zip(
            df_historical['road_bound_nearby'].astype(str),
            df_historical['road_bound_nearby_encoded']
        ))

        # Apply lookup to live data
        df['road_bound_nearby_encoded'] = df['road_bound_nearby'].map(historical_map)

        # Fill missing values with safe default
        df['road_bound_nearby_encoded'] = df['road_bound_nearby_encoded'].fillna(1.0)

        print("[DEBUG] ✅ Used historical encoding from df_training.csv")

    except Exception as e:
        print(f"[DEBUG] Could not load df_training.csv: {e} → using default 1.0")
        df['road_bound_nearby_encoded'] = 1.0

    print(f"[DEBUG] Final road_bound_nearby_encoded: {df['road_bound_nearby_encoded'].tolist()}")
    # ==========================================================================

    # Severity using Gemini
    print("[DEBUG] Calling Gemini for severity classification...")
    df['severity_numeric'] = df['eng_text'].apply(get_severity_from_gemini)

    # Weather using HKO API + Gemini
    print("[DEBUG] Starting weather assignment using HKO API + Gemini...")
    df = add_weather_from_api(df)

    # Other numeric features
    df['traffic_density_numeric'] = df['traffic_density'].map({
        'Low': 1, 'Medium': 2, 'High': 3
    }).fillna(2).astype(int)

    df['incident_type_numeric'] = df['incident_type'].map({
        'road_and_infrastructure_maintenance': 1,
        'road_incidents_and_hazards': 2,
        'environmental_and_safety_incidents': 3
    }).fillna(2).astype(int)

    df['is_tunnel'] = df['location'].str.contains('tunnel', case=False, na=False).astype(int)
    df['peak_and_major_road'] = (df['is_peak_hour'] * (df['road_type'] == 'major').astype(int)).astype(int)

    print("[DEBUG] Feature engineering completed.")
    return df

def clean_time(df):
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    df = df.dropna(subset=['time'])
    return df

# Helper functions (unchanged)
def extract_road_type(location):
    loc = str(location).lower()
    if any(x in loc for x in ['tunnel', 'bridge', 'highway', 'expressway', 'bypass']):
        return 'major'
    elif any(x in loc for x in ['road', 'street']):
        return 'local'
    return 'other'


def extract_direction(row):
    text = f"{str(row.get('location', ''))} {str(row.get('eng_text', ''))}".lower()
    if re.search(r'\bboth\s+(bounds?|directions?|ways?)\b', text):
        return 'both_ways'
    elif re.search(r'\b(north|south|east|west|bound|inbound|outbound|towards|to)\b', text):
        return 'one_way'
    return 'unknown'


def count_lanes_closed(text):
    text = str(text).lower()
    if 'all lanes' in text or 'whole carriageway' in text:
        return 4
    elif any(x in text for x in ['single lane', 'one lane', 'slow lane']):
        return 1
    elif any(x in text for x in ['three lanes', '3 lanes']):
        return 3
    elif 'two lanes' in text or 'part of the lanes' in text:
        return 2
    return 0


def extract_bound_nearby(text, location):
    text_lower = str(text).lower()
    loc = str(location).strip()
    near = re.search(r'near\s+([^.,;]+)', text_lower)
    if near:
        return f"{loc} near {near.group(1).strip()}"
    between = re.search(r'between\s+([^and]+?)\s+and\s+([^.,;]+)', text_lower)
    if between:
        return f"{loc} between {between.group(1).strip()} and {between.group(2).strip()}"
    return loc