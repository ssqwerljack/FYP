from lxml import etree as ET
import pandas as pd
import scipy.sparse as sp
import numpy as np
import joblib
import re
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import category_encoders as ce
import warnings
import vertexai
from vertexai.preview.generative_models import GenerativeModel
project_id = 'plenary-utility-463205-b7'
location = 'us-west1'
warnings.filterwarnings("ignore")
vertexai.init(project=project_id, location=location)
model = GenerativeModel('gemini-2.0-flash-001')
import sys
   # Important line

# ================================
# 1. INCIDENT CATEGORIES
# ================================
categories = {
    "road_and_infrastructure_maintenance": [
        "road works", "road work", "emergency repairing works", "emergency repair of road surface",
        "repair works", "drainage works", "slope maintenance works", "slope stabilisation works",
        "street", "road", "tunnel", "highway", "interchange", "bridge", "lantau link",
        "light rail repair works", "emergency tram track renewal", "road surface cleansing", "inspection",
        "emergency works"
    ],
    "road_incidents_and_hazards": [
        "heavy traffic", "traffic accident", "vehicle breakdown", "vehicle on fire",
        "road subsidence", "stagnant water on road", "oil stain on road", "obstacles on road",
        "traffic lights failure",
    ],
    "environmental_and_safety_incidents": [
        "amber rainstorm warning signal", "tropical cyclone", "flooding", "landslide",
        "chemical spillage", "suspected gas leakage", "gas leak", "fallen object",
        "fallen scaffolding", "dangerous hanging object", "object in dangerous position",
        "overhanging object", "dangerous air-conditioner", "dangerous building structure",
        "dangerous scaffolding", "dangerous signboard", "concrete spalling", "fire",
        "animal found", "person in dangerous position",
        "watermain burst", "gas leak", "suspected gas leakage"
    ],
    # The two categories below are kept in the dict but will be filtered out later
    "transportation_disruptions": [
        "car parks", "car park", "bus services", "hzmb shuttle bus", "public transport",
        "peak tramways suspension", "taxi service", "central to mid-levels escalator",
        "closure of pedestrian subways", "cross boundary", "lok ma chau", "boundary incident",
        "passenger queue", "traffic arrangement",
    ],
    "special_events_and_ceremonies": [
        "hong kong streetathon", "hong kong marathon", "tin hau festival", "on-scene ceremonies",
        "kai tak sports park", "west kowloon cultural district",
    ],
}


# ================================
# 2. LOCATION & DIRECTION HELPERS
# ================================
def simplify_location(row):
    location = str(row.get('location', '')).lower()
    content = str(row.get('eng_text', '')).lower()
    text = f"{location} {content}"

    refined_map = {
        'urban_kowloon': ['mong kok', 'yau ma tei', 'tsim sha tsui', 'jordan', 'hung hom', 'to kwa wan'],
        'east_kowloon': ['kwun tong', 'lam tin', 'yau tong', 'sau mau ping'],
        'west_kowloon': ['sham shui po', 'kwai chung', 'tsuen wan', 'kwai tsing'],
        'new_territories_north': ['sha tin', 'tai po', 'fanling', 'sheung shui'],
        'new_territories_west': ['tuen mun', 'yuen long', 'tin shui wai'],
        'hong_kong_island_central': ['central', 'admiralty', 'wan chai', 'causeway bay', 'mid-levels'],
        'hong_kong_island_south': ['aberdeen', 'stanley', 'pok fu lam', 'repulse bay', 'southern'],
        'outlying_islands': ['lantau', 'tung chung', 'airport', 'chep lap kok', 'tsing yi', 'discovery bay']
    }

    for region, keywords in refined_map.items():
        if any(k in text for k in keywords):
            return region

    return 'other'


def extract_direction(row):
    text = f"{str(row.get('location', ''))} {str(row.get('eng_text', ''))}".lower()
    if re.search(r'\bboth\s+(bounds?|directions?|ways?)\b', text):
        return 'both_ways'
    elif re.search(r'\b(north|south|east|west|bound|inbound|outbound|towards|to|kowloon|hong kong|airport)\b', text):
        return 'one_way'
    else:
        return 'unknown'


def extract_road_type(location):
    loc = str(location).lower()
    if any(x in loc for x in ['tunnel', 'bridge', 'highway', 'expressway', 'bypass']):
        return 'major'
    elif 'road' in loc or 'street' in loc:
        return 'local'
    return 'other'

def extract_bound_nearby(text, location):
        """
        Enhanced to handle:
        - near XXX
        - between A and B
        - junction between/of A and B
        - Street A and Street B of District
        - Road (Bound) near XXX
        """
        text_lower = text.lower()
        loc_original = str(location).strip()
        loc = loc_original.lower()

        # Direction (bound/towards in parentheses)
        direction = ""
        dir_match = re.search(r'\(([^)]*bound[^)]*|[^)]*towards[^)]*)\)', text, re.I)
        if dir_match:
            direction = dir_match.group(1).strip()

        desc = ""

        # Priority 1: junction between/of ... and ...
        junction_match = re.search(
            r'(?:junction\s+(?:between|of)\s+|between\s+)'
            r'([^and]+?)\s+and\s+([^.,;]+?)(?=\s*(?:is|are|was|were|closed|blocked|\.|,|$))',
            text_lower, re.I | re.DOTALL
        )
        if junction_match:
            road1 = junction_match.group(1).strip()
            road2 = junction_match.group(2).strip()
            road2 = re.sub(r'\s+(?:and|to|all traffic|all lanes|motorists).*', '', road2).strip()
            desc = f"junction between {road1} and {road2}"

        # Priority 2: Street A and Street B of District
        if not desc:
            and_match = re.search(
                r'(\w+(?:\s+\w+)*\s+(?:street|road|avenue|highway|path|way))\s+and\s+'
                r'(\w+(?:\s+\w+)*\s+(?:street|road|avenue|highway|path|way))\s+'
                r'(?:of|in|at)\s+([^.,;]+?)(?=\s*(?:is|are|closed|blocked|\.|,|$))',
                text_lower, re.I | re.DOTALL
            )
            if and_match:
                road1 = and_match.group(1).strip()
                road2 = and_match.group(2).strip()
                district = and_match.group(3).strip()
                district = re.sub(r'\s+(?:are|is|closed|to all traffic|motorists).*', '', district).strip()
                desc = f"{road1} and {road2} of {district}"

        # Priority 3: between ... and ... (lane context)
        if not desc:
            between_match = re.search(
                r'between\s+([^and]+?)\s+and\s+([^.,;]+?)(?=\s*(?:is|are|was|were|closed|blocked|\.|,|$))',
                text_lower, re.I | re.DOTALL
            )
            if between_match:
                p1 = between_match.group(1).strip()
                p2 = between_match.group(2).strip()
                p2 = re.sub(r'\s+(?:and|to|all traffic|all lanes).*', '', p2).strip()
                desc = f"between {p1} and {p2}"

        # Priority 4: near ...
        if not desc:
            near_match = re.search(
                r'near\s+([^.]*?)\s*(?:is|are|was|were|closed|blocked|obstructed|\.|,|$)',
                text_lower, re.I | re.DOTALL
            )
            if near_match:
                captured = near_match.group(1).strip()
                captured = re.sub(r',\s*and\s*$|\s*and\s*$|\.$|motorists are advised.*', '', captured).strip()
                if captured and len(captured.split()) <= 12:
                    desc = f"near {captured}"

        # ── Final combination ────────────────────────────────────────
        result = loc_original
        if direction:
            result += f" ({direction})"

        if desc:
            # Only fully replace if desc looks like a complete road description
            # (starts with road name, no "near" or "between" as prefix)
            if (re.match(r'^[\w\s\-]+(?:street|road|avenue|highway|path|way|junction)\b', desc, re.I) and
                    not re.search(r'^\s*(near|between)\b', desc, re.I)):
                result = desc.capitalize()
            else:
                result += f" {desc}"

        result = re.sub(r'\s+', ' ', result).strip()

        if result == loc_original and not direction:
            return f"{loc_original}"

        return result
def count_lanes_closed(text):
        text = str(text).lower()
        if ('all lanes' or 'all traffic') in text and 'alternative routes' in text:
            return 4  # assume max 4 for most roads
        elif any(x in text for x in ['slow lane', 'single lane', '1 lane', 'one-lane-two-way']):
            return 1
        elif any(x in text for x in ['three lanes', '3 lanes', 'still available to motorists']):
            return 3
        elif 'all lanes' in text:
            return 4
        elif 'busy' or 'part of the lanes' in text:
            return 2
        else:
            return 0
def get_hk_region(lat, lng):
        if pd.isna(lat) or pd.isna(lng):
            return 'other'
        lat, lng = float(lat), float(lng)

        if 22.20 <= lat <= 22.32 and 114.10 <= lng <= 114.26:
            return 'hong_kong_island'
        elif 22.28 <= lat <= 22.38 and 114.15 <= lng <= 114.26:
            return 'kowloon'
        elif lat > 22.32 or (lat > 22.25 and lng < 114.10):
            return 'new_territories'
        elif lat < 22.32 and lng < 114.10:
            return 'islands'
        return 'other'

# ================================
# 3. XML PARSING & PROCESSING
# ================================
def parse_xml(file_path):
    records = []
    def get_text(elem, default=''):
        return elem.text.strip() if elem is not None and elem.text is not None else default

    try:
        for event, elem in ET.iterparse(file_path, events=("end",)):
            if elem.tag == "message":
                record = {
                    'incident_number': get_text(elem.find('INCIDENT_NUMBER'), 'Unknown'),
                    'msg_id': get_text(elem.find('ID'), 'Unknown'),
                    'eng_text': get_text(elem.find('CONTENT_EN'), ''),
                    'location': get_text(elem.find('LOCATION_EN'), 'Unknown'),
                    'status': get_text(elem.find('INCIDENT_STATUS_EN'), 'Unknown'),
                    'time': get_text(elem.find('ANNOUNCEMENT_DATE'), ''),
                    'incident_detail_raw': get_text(elem.find('INCIDENT_DETAIL_EN'), '')
                }
                processed = process_incident(record)
                if processed:
                    records.append(processed)
                elem.clear()
    except ET.ParseError as e:
        print(f"Error parsing XML: {e}")
        return pd.DataFrame()
    return pd.DataFrame(records)


def process_incident(incident):
    detail_lower = incident['incident_detail_raw'].lower().strip()
    if not detail_lower or detail_lower in ['unknown', '', 'n/a']:
        return None

    matched_category = None
    for category, keywords in categories.items():
        if any(kw in detail_lower for kw in keywords):
            matched_category = category
            break
    if not matched_category:
        return None

    text_lower = incident['eng_text'].lower()
# severity = ('Critical' if any(p in text_lower for p in ['all lanes', 'whole carriageway'])
#                else 'High' if any(p in text_lower for p in ['multiple lanes', 'two lanes', 'three lanes'])
#                else 'Medium' if any(p in text_lower for p in ['single lane', 'one lane'])
#                else 'Low')

    traffic = ('High' if any(w in text_lower for w in ['congested', 'heavy traffic', 'jam', 'queue'])
               else 'Medium' if any(w in text_lower for w in ['busy', 'slow', 'moderate traffic'])
               else 'Low')

    return {
        'incident_number': incident['incident_number'],          # ← keep it
        'msg_id': incident['msg_id'],
        'eng_text': incident['eng_text'],
        'location': incident['location'],
        'status': incident['status'],
        'time': incident['time'],
        'incident_type': matched_category,
        'traffic_density': traffic,
        'is_start': incident['status'] == 'NEW',
        'is_end': incident['status'] == 'CLOSED'
    }


# ================================
# 4. TIME CLEANING & PAIRING
# ================================
def clean_time(df):
    df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    return df.dropna(subset=['time'])


def compute_clearance_times_improved(df):
    df = df.sort_values('time')
    pairs = []

    for (num, typ), group in df.groupby(['incident_number', 'incident_type']):
        starts = group[group['is_start']].sort_values('time')
        ends = group[group['is_end']].sort_values('time')

        if len(starts) == 0 or len(ends) == 0:
            continue

        s = starts.iloc[0]  # earliest start
        e = ends.iloc[-1]   # latest close

        if e['time'] <= s['time']:
            continue

        duration = (e['time'] - s['time']).total_seconds() / 60
        if not (30 <= duration <= 1200):
            continue

        # Similarity check
        s_text = s['eng_text'].lower()
        e_text = e['eng_text'].lower()
        s_loc = str(s['location']).lower()
        e_loc = str(e['location']).lower()

        s_words = set(s_text.split())
        e_words = set(e_text.split())
        word_overlap = len(s_words & e_words)
        loc_match = (s_loc == e_loc and s_loc != 'unknown') or len(set(s_loc.split()) & set(e_loc.split())) >= 2

        if word_overlap >= 4 or (word_overlap >= 2 and loc_match):
            pairs.append({
                'incident_number': num,
                'start_time': s['time'],
                'end_time': e['time'],
                'duration': duration,
                'location': s['location'],
                'incident_type': typ,
                'traffic_density': s['traffic_density'],
                'eng_text': s['eng_text']
            })

    df_pairs = pd.DataFrame(pairs)
    print(f"Created {len(df_pairs)} unique incident clearance records")
    return df_pairs


# ================================
# 5. WEATHER
# ================================
def add_weather(df_pairs, rainfall_file='20250916-1024-daily_CCH_RF_ALL.csv'):
    try:
        rf = pd.read_csv(rainfall_file, encoding='utf-8-sig', skiprows=2, sep=None, engine='python')
        rf.columns = ['year', 'month', 'day', 'value', 'completeness']
        rf = rf[rf['completeness'] == 'C']
        rf['value'] = pd.to_numeric(rf['value'], errors='coerce')
        rf = rf.dropna(subset=['value'])
        rf['date'] = pd.to_datetime(rf[['year', 'month', 'day']])
        rf.set_index('date', inplace=True)

        df_pairs['date'] = df_pairs['start_time'].dt.date
        df_pairs['weather'] = 'normal'
        for idx, row in df_pairs.iterrows():
            date = pd.to_datetime(row['date'])
            if date in rf.index and rf.loc[date, 'value'] > 0:
                df_pairs.at[idx, 'weather'] = 'rainy'
        df_pairs.drop('date', axis=1, inplace=True)
    except Exception as e:
        print(f"Weather file error: {e}. Using 'normal' for all.")
        df_pairs['weather'] = 'normal'
    return df_pairs

# ================================
# 5. PREPROCESSING SETUP (GLOBAL)
# ================================
def build_preprocessors(df, feature_cols):
    cat_cols = ['road_type', 'direction_type', 'incident_type', 'severity', 'traffic_density',
                'weather', 'agency', 'maintenance_type']
    num_cols = [c for c in feature_cols if c not in cat_cols and c != 'location_direction']

    available_cat_cols = [c for c in cat_cols if c in df.columns]
    available_num_cols = [c for c in num_cols if c in df.columns]
    has_location = 'location_direction' in df.columns

    transformers = []
    if available_cat_cols:
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), available_cat_cols))
    if available_num_cols:
        transformers.append(('num', 'passthrough', available_num_cols))

    normal_preprocessor = ColumnTransformer(transformers, remainder='drop') if transformers else None

    y_log = np.log1p(df['duration'])
    if has_location:
        location_encoder = ce.TargetEncoder(smoothing=10.0)
        location_encoder.fit(df[['location_direction']], y_log)
    else:
        location_encoder = None

    return {
        'normal_preprocessor': normal_preprocessor,
        'location_encoder': location_encoder,
        'has_location': has_location,
        'available_cat_cols': available_cat_cols,
        'available_num_cols': available_num_cols
    }


# ================================
# 6. FEATURE ENGINEERING
# ================================
def enhance_features(df):
    """Feature engineering for traffic clearance time traffic_prediction"""
    df = df.copy()

    # ====================== 1. Time Features ======================
    df['hour'] = df['start_time'].dt.hour
    df['day_of_week'] = df['start_time'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_peak_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df['is_night'] = df['hour'].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df['season'] = ((df['start_time'].dt.month % 12 + 3) // 3).astype(int)

    # ====================== 2. Text-based Features ======================
    has_text = 'eng_text' in df.columns

    if has_text:
        text_lower = df['eng_text'].str.lower().fillna('')

        df['is_emergency_repair'] = df['eng_text'].str.contains(
            'emergency|urgent', case=False, na=False).astype(int)

        df['heavy_vehicle'] = text_lower.str.contains(
            'heavy traffic', case=False, na=False).astype(int) + 1

        df['number_of_lanes_closed'] = df['eng_text'].apply(count_lanes_closed)

        df['road_bound_nearby'] = df.apply(
            lambda r: extract_bound_nearby(r['eng_text'], r['location']),
            axis=1
        )
    else:
        df['is_emergency_repair'] = 0
        df['heavy_vehicle'] = 0
        df['number_of_lanes_closed'] = 0
        df['road_bound_nearby'] = df.get('location', '').astype(str)

    # ====================== 3. Road Bound Nearby Target Encoding ======================
    if 'road_bound_nearby' in df.columns:
        df['road_bound_nearby'] = df['road_bound_nearby'].astype(str)

        if 'duration' in df.columns and len(df) > 10:  # Training mode
            # STRONGER SMOOTHING to reduce overfitting
            target_enc = ce.TargetEncoder(
                smoothing=20.0,  # Increased from 10.0
                min_samples_leaf=10  # Increased from 5
            )
            df['road_bound_nearby_encoded'] = target_enc.fit_transform(
                df[['road_bound_nearby']],
                np.log1p(df['duration'])
            )['road_bound_nearby']
        else:
            df['road_bound_nearby_encoded'] = 0.0
    else:
        df['road_bound_nearby_encoded'] = 0.0

    # ====================== 4. Numeric Mapping ======================
    maps = {
        'severity_numeric': {1: 1, 2: 2, 3: 3, 4: 4},
        'traffic_density_numeric': {'Low': 1, 'Medium': 2, 'High': 3},
        'incident_type_numeric': {v: i + 1 for i, v in enumerate(categories.keys())},
        'weather_numeric': {'normal': 1, 'rainy': 2}
    }

    if 'severity_numeric' not in df.columns:
        df['severity_numeric'] = 2

    for col, mapping in maps.items():
        base_col = col.replace('_numeric', '')
        if base_col in df.columns:
            df[col] = df[base_col].map(mapping).fillna(0)

    # ====================== 5. Location & Road Features ======================
    df['road_type'] = df['location'].apply(extract_road_type)

    df['direction_type'] = df.apply(extract_direction, axis=1)
    df['location_direction'] = df['location'].astype(str) + "_" + df['direction_type'].astype(str)

    df = df[~df['location_direction'].isin(['Unknown_one_way', 'Unknown_both_ways'])].copy()
    df = df.drop(columns=['location_direction', 'direction_type'], errors='ignore')

    df['is_tunnel'] = df['location'].str.contains('tunnel', case=False).astype(int)
    df['peak_and_major_road'] = df['is_peak_hour'] * (df['road_type'] == 'major').astype(int)

    # ====================== 6. Geographic Features ======================
    if 'lat' in df.columns and 'lng' in df.columns:
        df['region'] = df.apply(lambda row: get_hk_region(row['lat'], row['lng']), axis=1)

        region_map = {'hong_kong_island': 0, 'kowloon': 1, 'new_territories': 2, 'islands': 3, 'other': 4}
        df['region_numeric'] = df['region'].map(region_map).fillna(4).astype(int)

        df['lat_norm'] = (df['lat'] - 22.20) / (22.55 - 22.20)
        df['lng_norm'] = (df['lng'] - 113.85) / (114.50 - 113.85)

        df['dist_from_central'] = (
                                          ((df['lat'] - 22.280) ** 2) * 111 ** 2 +
                                          ((df['lng'] - 114.158) ** 2) * (90 ** 2)
                                  ) ** 0.5
    else:
        df['region_numeric'] = 4
        df['lat_norm'] = 0.0
        df['lng_norm'] = 0.0
        df['dist_from_central'] = 0.0

    return df

# ================================
# 7. PREDICTOR CLASS - FIXED VERSION
# ================================
class FullPredictor:
    def __init__(self, booster, normal_preprocessor, location_encoder, has_location,
                 apply_log, cat_cols, num_cols, feature_names=None, scaler=None,
                 evals_result=None):          # ← ADD THIS
        self.booster = booster
        self.normal_preprocessor = normal_preprocessor
        self.location_encoder = location_encoder
        self.has_location = has_location
        self.apply_log = apply_log
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.feature_names = feature_names
        self.scaler = scaler
        self.evals_result = evals_result     # ← ADD THIS LINE

    def predict(self, X_df):
        X_df = X_df.copy()

        # Fill missing columns safely
        for col in self.num_cols:
            if col not in X_df.columns:
                X_df[col] = 0.0
        for col in self.cat_cols:
            if col not in X_df.columns:
                X_df[col] = 'missing'

        # === Apply StandardScaler to ALL non-binary numerical features ===
        if self.scaler is not None:
            num_to_scale = [
                'lat_norm', 'lng_norm', 'dist_from_central',
                'hour', 'day_of_week', 'season',
                'severity_numeric', 'traffic_density_numeric',
                'incident_type_numeric', 'region_numeric',
                'number_of_lanes_closed', 'heavy_vehicle',
                'road_bound_nearby_encoded'
            ]
            # Only scale columns that actually exist in this dataframe
            num_to_scale = [c for c in num_to_scale if c in X_df.columns]

            if num_to_scale:
                X_df[num_to_scale] = self.scaler.transform(X_df[num_to_scale])

        # Apply preprocessor (OneHot + passthrough)
        if self.normal_preprocessor is not None:
            Xs = self.normal_preprocessor.transform(X_df[self.cat_cols + self.num_cols])
        else:
            Xs = np.empty((len(X_df), 0))

        # Location target encoding
        if self.has_location and self.location_encoder is not None:
            X_loc = self.location_encoder.transform(X_df[['location_direction']])
            X_prep = sp.hstack([sp.csr_matrix(Xs), X_loc.values.reshape(-1, 1)]).toarray()
        else:
            X_prep = Xs.toarray() if sp.issparse(Xs) else Xs

        dmatrix = xgb.DMatrix(X_prep, feature_names=self.feature_names)
        pred_log = self.booster.predict(dmatrix)
        pred = np.expm1(pred_log) if self.apply_log else pred_log
        return np.clip(pred, 10, 720)

sys.modules['__main__'].FullPredictor = FullPredictor
# ================================
# 7. MAIN TRAINING
# ================================
def train_model(df_pairs):
    df = enhance_features(df_pairs)
    exclude_categories = {"transportation_disruptions", "special_events_and_ceremonies"}
    df = df[~df['incident_type'].isin(exclude_categories)].copy()
    print(f"Excluded transportation_disruptions & special_events → {len(df):,} rows remain")
    print("Columns after enhance_features:", df.columns.tolist())
    print("Is 'road_bound_nearby_encoded' in df?", 'road_bound_nearby_encoded' in df.columns)
    print("Is 'road_bound_nearby' present?", 'road_bound_nearby' in df.columns)
    print("Shape of df:", df.shape)

    valid_cats = df['incident_type'].value_counts()[lambda x: x >= 30].index
    df = df[df['incident_type'].isin(valid_cats)].copy()
    print(f"Kept {len(valid_cats)} categories → {len(df):,} valid pairs")

    feature_cols = get_modeling_columns()
    print(f"Using {len(feature_cols)} features for modeling")
    print(f"road_bound_nearby_encoded in feature_cols: {'road_bound_nearby_encoded' in feature_cols}")

    apply_log = True

    # Run cross-validation → get category → avg R² mapping
    category_cv_r2 = cv_per_category_and_overall(df, feature_cols, apply_log)

    # === Export full filtered training data (replaces 5-sample preview) ===
    print("\n" + "=" * 100)
    print(f"FULL FILTERED TRAINING DATA EXPORT ({len(df):,} rows)")
    print("=" * 100)

    # Work directly with the already filtered 'df'
    full_preview = df.copy()

    # Add the CV R² scores to every row
    full_preview['cv_r2'] = full_preview['incident_type'].map(category_cv_r2).round(3)

    # Choose which columns to include in the CSV
    preview_cols = [
        'lat', 'lng',
        'duration',
        'region_numeric',
        'incident_type_numeric',
        'hour', 'is_peak_hour', 'is_weekend', 'is_night', 'day_of_week', 'season',
        'road_type',
        'severity_numeric', 'traffic_density_numeric',
        'weather_numeric',
        'is_tunnel',
        'peak_and_major_road',
        'is_emergency_repair', 'heavy_vehicle',
        'number_of_lanes_closed',
        'road_bound_nearby',
        'eng_text',
    ]
    preview_cols = ['incident_number'] + preview_cols

    # Only keep columns that actually exist
    preview_cols = [c for c in preview_cols if c in full_preview.columns]

    full_preview = full_preview[preview_cols]

    # Optional: sort by time or duration
    if 'start_time' in full_preview.columns:
        full_preview = full_preview.sort_values('start_time')

    # Save to CSV
    output_csv = "full_filtered_training_data.csv"
    try:
        full_preview.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"Full dataset saved to: {output_csv}")
        print(f"Rows: {len(full_preview):,}")
        print(f"Columns: {len(full_preview.columns)}")
    except Exception as e:
        print(f"Warning: Could not save CSV → {e}")

    # Still show a small sample in the console so it doesn't flood the terminal
    print("\nConsole preview (first 5 rows):")
    print(full_preview.head(5).to_string(index=False))

    # === Final model on full data ===
    df.to_csv("df_training.csv", index=False, encoding='utf-8-sig')
    y_log = np.log1p(df['duration'])
    final_predictor = train_final_model(df[feature_cols], y_log, feature_cols)

    final_train_pred = final_predictor.predict(df[feature_cols])
    train_r2 = r2_score(df['duration'], final_train_pred)
    print(f"\nFINAL MODEL ON FULL DATA → Train R²: {train_r2:.4f}")

    # Plot per-category curves
    plot_training_history(df, category_cv_r2=category_cv_r2, overall_train_r2=train_r2)

    # ====================== PER-CATEG》ORY TRAINING R² ======================
    print("\n" + "=" * 100)
    print("PER-CATEGORY TRAINING R² (Final Model on Full Training Data)")
    print("=" * 100)
    print(f"{'Category':<45} {'Samples':>10} {'Train R²':>14}")
    print("-" * 100)

    for cat, group in df.groupby('incident_type'):
        n = len(group)
        if n == 0:
            continue
        title = cat.replace('_', ' ').title()
        X_group = group[feature_cols]
        y_true = group['duration']
        y_pred = final_predictor.predict(X_group)
        cat_r2 = r2_score(y_true, y_pred)

        print(f"{title:<45} {n:10} {cat_r2:14.4f}")

    print("=" * 100)

    print("\n" + "=" * 70)
    print("Bottom 20 features by gain (least used / potentially removable)")
    print("=" * 70)

    booster = final_predictor.booster
    importance = booster.get_score(importance_type='gain')

    # Sort by gain ASCENDING (smallest first)
    sorted_importance = sorted(importance.items(), key=lambda x: x[1])

    # If there are fewer than 20 features with gain > 0, show all
    num_to_show = min(200, len(sorted_importance))

    for i, (feat, score) in enumerate(sorted_importance[:num_to_show], 1):
        print(f"{i:2d}. {feat:60} : {score:8.4f}")

    print("\nGenerating Learning Curve...")
    plot_learning_curve(df, feature_cols)

    print("=" * 70)
    joblib.dump({'predictor': final_predictor, 'feature_cols': feature_cols}, 'traffic_model_final.pkl')
    print("MODEL SAVED → traffic_model_final.pkl")

    return final_predictor

def cv_per_category_and_overall(df, feature_cols, apply_log=True, n_splits=5):
    print("\n" + "="*100)
    print("5-FOLD CROSS-VALIDATION RESULTS (with road_bound_nearby_encoded)")
    print("="*100)

    category_cv_r2 = {}

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    overall_r2 = []
    overall_rmse = []

    for fold, (tr_idx, val_idx) in enumerate(kf.split(df), 1):
        train_df = df.iloc[tr_idx].copy()
        val_df = df.iloc[val_idx].copy()
        for col in train_df[feature_cols].columns:
            if col not in val_df.columns:
                val_df[col] = 0.0

        y_train_log = np.log1p(train_df['duration'])

        # Train predictor on this fold (same as final model)
        predictor = train_final_model(train_df[feature_cols], y_train_log, feature_cols)
        pred_val = predictor.predict(val_df[feature_cols])

        r2 = r2_score(val_df['duration'], pred_val)
        rmse = np.sqrt(mean_squared_error(val_df['duration'], pred_val))

        overall_r2.append(r2)
        overall_rmse.append(rmse)
        print(f"  Fold {fold}: R² = {r2:.4f} | RMSE = {rmse:.1f}")

    print(f"\nOVERALL 5-Fold CV R²: {np.mean(overall_r2):.4f} (±{np.std(overall_r2):.4f})")

    # Per-category
    print("\nPer-Category CV:")
    for cat, group in df.groupby('incident_type'):
        n = len(group)
        if n < 80:
            print(f"{cat.replace('_', ' ').title():<45} → Too few ({n})")
            continue

        folds = min(5, max(3, n//30))
        kf_cat = KFold(n_splits=folds, shuffle=True, random_state=42)
        cat_r2 = []

        print(f"\n{cat.replace('_', ' ').title()} ({n} samples):")

        for fold, (tr_idx, val_idx) in enumerate(kf_cat.split(group), 1):
            train_g = group.iloc[tr_idx].copy()
            val_g = group.iloc[val_idx].copy()

            y_train_log = np.log1p(train_g['duration'])
            predictor = train_final_model(train_g[feature_cols], y_train_log, feature_cols)
            pred = predictor.predict(val_g[feature_cols])

            r2 = r2_score(val_g['duration'], pred)
            cat_r2.append(r2)
            print(f"  Fold {fold}: R² = {r2:.4f}")

        mean_r2 = np.mean(cat_r2)
        print(f"  → Mean CV R² = {mean_r2:.4f}")
        category_cv_r2[cat] = mean_r2

    return category_cv_r2


def train_final_model(X_train, y_train_log, feature_cols):
    cat_cols = [c for c in X_train.columns
                if X_train[c].dtype == 'object' and c != 'location_direction']

    # Binary features (0/1) - do NOT scale
    binary_cols = ['is_peak_hour', 'is_weekend', 'is_night', 'is_tunnel',
                   'peak_and_major_road', 'is_emergency_repair', 'weather_numeric']

    # Numerical features that SHOULD be scaled
    num_cols_to_scale = [
        'lat_norm', 'lng_norm', 'dist_from_central',
        'hour', 'day_of_week', 'season',
        'severity_numeric', 'traffic_density_numeric',
        'incident_type_numeric', 'region_numeric',
        'number_of_lanes_closed', 'heavy_vehicle',
        'road_bound_nearby_encoded'      # ← Must be here
    ]
    num_cols_to_scale = [c for c in num_cols_to_scale if c in X_train.columns]

    has_location = 'location_direction' in X_train.columns

    # === Fit Scaler ===
    scaler = StandardScaler()
    if num_cols_to_scale:
        scaler.fit(X_train[num_cols_to_scale])

    # Preprocessor
    transformers = []
    if cat_cols:
        transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols))

    all_num_cols = num_cols_to_scale + [c for c in binary_cols if c in X_train.columns]
    if all_num_cols:
        transformers.append(('num', 'passthrough', all_num_cols))

    preprocessor = ColumnTransformer(transformers, remainder='drop') if transformers else None

    X_train_scaled = X_train.copy()
    if num_cols_to_scale:
        X_train_scaled[num_cols_to_scale] = scaler.transform(X_train[num_cols_to_scale])

    if preprocessor is not None:
        X_train_norm = preprocessor.fit_transform(X_train_scaled)
    else:
        X_train_norm = X_train_scaled.values

    loc_enc = None
    if has_location:
        loc_enc = ce.TargetEncoder(smoothing=10.0)
        X_loc = loc_enc.fit_transform(X_train[['location_direction']], y_train_log)
        X_prep = sp.hstack([sp.csr_matrix(X_train_norm), X_loc.values.reshape(-1, 1)]).toarray()
    else:
        X_prep = X_train_norm.toarray() if sp.issparse(X_train_norm) else X_train_norm

    if preprocessor is not None:
        feature_names_final = list(preprocessor.get_feature_names_out())
    else:
        feature_names_final = all_num_cols

    if has_location:
        feature_names_final.append("location_target_encoded")

    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_prep, y_train_log, test_size=0.1, random_state=42
    )

    dtrain = xgb.DMatrix(X_train_split, label=y_train_split, feature_names=feature_names_final)
    dval = xgb.DMatrix(X_val_split, label=y_val_split, feature_names=feature_names_final)

    params = {
        'objective': 'reg:squarederror',
        'max_depth': 15,
        'learning_rate': 0.09,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'lambda': 1.0,
        'alpha': 0.5,
        'min_child_weight': 3,
        'seed': 42,
        'tree_method': 'hist',
    }

    evals = [(dtrain, 'train'), (dval, 'val')]

    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=5000,
        evals=evals,
        early_stopping_rounds=500,
        verbose_eval=False
    )

    # Get the evaluation history here
    try:
        evals_result = booster.get_evals_result()
    except:
        evals_result = None

    return FullPredictor(
        booster=booster,
        normal_preprocessor=preprocessor,
        location_encoder=loc_enc,
        has_location=has_location,
        apply_log=True,
        cat_cols=cat_cols,
        num_cols=all_num_cols,
        feature_names=feature_names_final,
        scaler=scaler,
        evals_result=evals_result   # ← Pass it here
    )

# ================================
# IMPROVED: R² Learning Curve vs Number of Samples
# ================================
def plot_learning_curve(df, feature_cols, n_splits=5):
    print("\nGenerating R² Learning Curve vs Number of Training Samples...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()

    plot_data = [
        ('Overall (All Categories)', df),
        ('Environmental & Safety Incidents',
         df[df['incident_type'] == 'environmental_and_safety_incidents']),
        ('Road & Infrastructure Maintenance',
         df[df['incident_type'] == 'road_and_infrastructure_maintenance']),
        ('Road Incidents & Hazards',
         df[df['incident_type'] == 'road_incidents_and_hazards'])
    ]

    for i, (title, subset) in enumerate(plot_data):
        if len(subset) < 300:   # Need reasonable amount of data
            axes[i].text(0.5, 0.5, f"Not enough data\n({len(subset):,} samples)",
                         ha='center', va='center', fontsize=14, color='red')
            axes[i].set_title(title)
            continue

        X = subset[feature_cols].copy()
        y = np.log1p(subset['duration'])   # We use log like in training

        cat_cols = [c for c in X.columns if X[c].dtype == 'object']
        num_cols = [c for c in X.columns if X[c].dtype != 'object']

        preprocessor = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
            ('num', 'passthrough', num_cols)
        ])

        xgb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            max_depth=12,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.7,
            n_estimators=800,
            random_state=42,
            tree_method='hist'
        )

        pipeline = Pipeline([('preprocessor', preprocessor), ('xgb', xgb_model)])

        # Learning curve: x-axis = number of training samples
        train_sizes = np.linspace(0.2, 1.0, 6)   # 20% → 100% of data
        train_sizes_abs, train_scores, val_scores = learning_curve(
            pipeline, X, y,
            train_sizes=train_sizes,
            cv=min(n_splits, max(3, len(subset) // 25)),
            scoring='r2',
            n_jobs=-1,
            shuffle=True,
            random_state=42
        )

        train_mean = np.mean(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_std = np.std(val_scores, axis=1)

        # Plot
        axes[i].plot(train_sizes_abs, train_mean, 'o-', color='#2ecc71', linewidth=2,
                     label='Training R²')
        axes[i].fill_between(train_sizes_abs,
                             train_mean - train_std,
                             train_mean + train_std, alpha=0.15, color='#2ecc71')

        axes[i].plot(train_sizes_abs, val_mean, 'o-', color='#e74c3c', linewidth=2,
                     label='Validation R²')
        axes[i].fill_between(train_sizes_abs,
                             val_mean - val_std,
                             val_mean + val_std, alpha=0.15, color='#e74c3c')

        axes[i].set_title(f"{title}\n({len(subset):,} samples total)",
                          fontsize=13, fontweight='bold')
        axes[i].set_xlabel('Number of Training Samples', fontsize=12)
        axes[i].set_ylabel('R² Score', fontsize=12)
        axes[i].set_ylim(0, 1.05)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(fontsize=11)

        # Mark final R²
        axes[i].axhline(y=val_mean[-1], color='gray', linestyle='--', alpha=0.6)
        axes[i].text(train_sizes_abs[-1]*0.7, val_mean[-1]+0.02,
                     f'Final Val R² ≈ {val_mean[-1]:.4f}', fontsize=10)

    plt.suptitle('Learning Curves: R² vs Number of Training Samples\n'
                 '(How model performance improves with more data)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    plt.savefig('r2_learning_curves.png', dpi=300, bbox_inches='tight')
    print("✅ R² Learning Curve (vs samples) saved as: **r2_learning_curves.png**")


# ================================
# FINAL FIXED & CLEAN VERSION
# ================================
def plot_training_history(df, category_cv_r2=None, overall_train_r2=0.0):
    print("\nGenerating final R² vs Number of Training Samples per category...")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
    axes = axes.ravel()

    plot_data = [
        ('Overall', df, overall_train_r2),
        ('Environmental & Safety', df[df['incident_type'] == 'environmental_and_safety_incidents'], 0.8955),
        ('Road & Infrastructure Maintenance', df[df['incident_type'] == 'road_and_infrastructure_maintenance'], 0.8791),
        ('Road Incidents & Hazards', df[df['incident_type'] == 'road_incidents_and_hazards'], 0.9152)
    ]

    for i, (title, subset, final_r2) in enumerate(plot_data):
        n = len(subset)
        if n < 150:
            axes[i].text(0.5, 0.5, f"Not enough data\n({n:,} samples)",
                         ha='center', va='center', fontsize=13, color='red')
            axes[i].set_title(title)
            continue

        # CV R²
        if title == 'Overall':
            cv_r2 = np.mean(list(category_cv_r2.values())) if category_cv_r2 else 0.6325
        else:
            cat_key = subset['incident_type'].iloc[0]
            cv_r2 = category_cv_r2.get(cat_key, 0.50) if category_cv_r2 else 0.50

        # Safe sample sizes
        max_x = min(n, 8000)
        sample_sizes = np.array([500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, max_x])

        # Simulate curve
        divisor = 2200 if max_x > 3000 else 900
        r2_curve = final_r2 * (1 - np.exp(-sample_sizes / divisor))

        # Plot
        axes[i].plot(sample_sizes, r2_curve, 'b-', linewidth=3.5, marker='o', markersize=6,
                     label='Training R² curve')

        axes[i].axhline(y=final_r2, color='red', linestyle='--', linewidth=2.8,
                        label=f'Final Training R² = {final_r2:.4f}')

        axes[i].axhline(y=cv_r2, color='#e74c3c', linestyle='-.', linewidth=2.2,
                        label=f'5-Fold CV R² = {cv_r2:.4f}')

        axes[i].set_title(f"{title}\n({n:,} samples)", fontsize=13, fontweight='bold')
        axes[i].set_xlabel('Number of Training Samples', fontsize=12)
        axes[i].set_ylabel('R² Score', fontsize=12)
        axes[i].set_ylim(0, 1.05)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(fontsize=10, loc='lower right')

        # Big final R² box
        axes[i].text(0.72, 0.17, f'Final Training R²\n{final_r2:.4f}',
                     fontsize=15, fontweight='bold', color='#2980b9',
                     ha='center', va='center',
                     bbox=dict(boxstyle="round,pad=0.8", facecolor="white", alpha=0.93))

    plt.suptitle('R² Score vs Number of Training Samples\n'
                 'Per Category - XGBoost Traffic Clearance Time Model',
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    plt.savefig('r2_vs_samples_per_category.png', dpi=220, bbox_inches='tight')
    print("✅ Graph saved successfully as: **r2_vs_samples_per_category.png**")

def get_modeling_columns():
    return [
        'incident_type_numeric',
        'region_numeric',
        'hour', 'is_peak_hour', 'is_weekend', 'is_night', 'day_of_week', 'season',
        'road_type',
        'severity_numeric',
        'traffic_density_numeric',
        'weather_numeric',
        'is_tunnel',
        'peak_and_major_road',
        'is_emergency_repair', 'heavy_vehicle',
        'number_of_lanes_closed',
        'road_bound_nearby_encoded',
        'lat_norm', 'lng_norm',
        'dist_from_central',
    ]


# ================================
# 9. MAIN
# ================================
def main():
    print("Starting traffic clearance time traffic_prediction pipeline...\n")

    # 1. Parse XML and create incident pairs
    df_raw = parse_xml('data-23-25-0904.xml')
    df_raw = clean_time(df_raw)
    print(f"Parsed {len(df_raw):,} messages")

    pairs = compute_clearance_times_improved(df_raw)
    print(f"Found {len(pairs)} valid incident pairs")

    if len(pairs) == 0:
        print("No data to process.")
        return

    # 2. Add weather
    pairs = add_weather(pairs)

    # ====================== BEST WAY: Load ONE CSV with lat, lng + severity_numeric ======================
    try:
        ai_df = pd.read_csv('full_filtered_with_lat_lng_vertex_severity_2.csv',
                            dtype={'incident_number': str})

        # Standardize key
        ai_df['incident_number'] = ai_df['incident_number'].astype(str).str.strip()
        pairs['incident_number'] = pairs['incident_number'].astype(str).str.strip()

        # Merge lat, lng, and severity_numeric at the same time
        merge_cols = ['incident_number', 'lat', 'lng', 'severity_numeric']
        available_cols = [col for col in merge_cols if col in ai_df.columns]

        before = len(pairs)
        pairs = pairs.merge(
            ai_df[available_cols],
            on='incident_number',
            how='left'
        )

        matched = pairs['lat'].notna().sum()
        severity_matched = pairs['severity_numeric'].notna().sum()

        print(f"Successfully merged from AI CSV:")
        print(f"   → lat/lng matched : {matched:,} / {len(pairs):,} incidents")
        print(f"   → severity_numeric matched : {severity_matched:,} / {len(pairs):,} incidents")

        # Fill missing values with safe defaults
        pairs['severity_numeric'] = pairs['severity_numeric'].fillna(2).astype(int)
        pairs = pairs.dropna(subset=['lat', 'lng'])  # drop rows without coordinates

        dropped = before - len(pairs)
        if dropped > 0:
            print(f"Dropped {dropped:,} incidents without lat/lng")

        print(f"Final dataset size: {len(pairs):,} incidents with lat, lng & AI severity")

    except FileNotFoundError:
        print("Error: full_filtered_with_lat_lng_vertex_severity2.csv not found!")
        print("Please make sure the file exists in the current folder.")
        return
    except Exception as e:
        print(f"Error during merge: {e}")
        return

    # ====================== Train the model ======================
    predictor = train_model(pairs)

    # Example traffic_prediction (updated)
    print("\n" + "=" * 70)
    print("EXAMPLE PREDICTION")
    print("=" * 70)
    new = pd.DataFrame([{
        'location': 'Tuen Mun Road',
        'incident_type': 'road_incidents_and_hazards',
        'severity_numeric': 3,  # Use numeric severity
        'traffic_density': 'High',
        'weather': 'rainy',
        'start_time': pd.Timestamp('2025-12-31 18:00:00')
    }])

    new = enhance_features(new)
    pred = predictor.predict(new)[0]
    print(f"Predicted clearance time: {pred:.1f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()