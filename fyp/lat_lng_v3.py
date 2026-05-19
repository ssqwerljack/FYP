"""
lat_long_v2.py - Improved version (2026-03)
Handles both single test (Fanling Highway) and batch CSV processing.
Improvements:
- Expanded KNOWN_ROADS with more roads and junctions.
- Proper line segment projection for nearest point.
- Direction-aware polyline (reverse if bound closer to start).
- Reverse geocode validation to ensure on correct road.
- Flexible parsing and distance threshold fallback.
"""
import difflib

import requests
import math
import re
import pandas as pd
import time
import json
import numpy as np  # Added for vector projections
from typing import Tuple, Optional, List, Dict
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────
API_KEY = "AIzaSyBy6TN8jvFpLh19TulLwW9aZtpeCZd7sEM"

INPUT_CSV  = "full_filtered_training_data.csv"
OUTPUT_CSV = "full_with_lat_lng_v2.csv"

SLEEP_TIME = 1.4          # safe for quota
MAX_DIST_THRESHOLD = 500  # meters; fallback if exceeded

# Cache files
LANDMARK_CACHE = "landmark_cache.json"
POLYLINE_CACHE = "polyline_cache.json"
SNAP_CACHE     = "snap_cache.json"
FULL_GEO_CACHE = "full_geocode_cache.json"

# Known roads with junction pairs (polyline) - Expanded with more roads
KNOWN_ROADS = {
    "Fanling Highway":    ("Lam Kam Road Interchange, Tai Po, Hong Kong", "San Tin Interchange, Hong Kong"),
    "Kwun Tong Road":     ("Prince Edward Road East, Mong Kok, Hong Kong", "Kwun Tong Ferry, Kwun Tong, Hong Kong"),
    "Po Shek Wu Road":    ("Choi Yuen Estate, Sheung Shui, Hong Kong", "Shek Wu Hui, Sheung Shui, Hong Kong"),
    "Tuen Mun Road":      ("Tsuen Wan Road, Tsuen Wan, Hong Kong", "Tuen Mun Town Centre, Tuen Mun, Hong Kong"),
    "Lung Cheung Road":   ("Beacon Hill, Kowloon, Hong Kong", "Choi Hung Interchange, Kowloon, Hong Kong"),
    "Ching Cheung Road":  ("Lai Chi Kok Interchange, Kowloon, Hong Kong", "Kwai Chung, Hong Kong"),
    "Lion Rock Tunnel Road": ("Sha Tin Wai, Hong Kong", "Kowloon Tong, Hong Kong"),
    "Wai Yip Street":     ("Kwun Tong Road, Kwun Tong, Hong Kong", "Hoi Yuen Road, Kwun Tong, Hong Kong"),
    "Yuen Long Highway":  ("Lam Tei Interchange, Tuen Mun, Hong Kong", "Shap Pat Heung Interchange, Yuen Long, Hong Kong"),
    "Salisbury Road":     ("Nathan Road, Tsim Sha Tsui, Hong Kong", "Hung Hom Road, Hung Hom, Hong Kong"),
    "Prince Edward Road East": ("Ma Tau Chung Road, Kowloon City, Hong Kong", "Choi Hung Estate, Wong Tai Sin, Hong Kong"),
    "Tseung Kwan O Road": ("Kwun Tong Bypass, Kwun Tong, Hong Kong", "Tseung Kwan O Town Centre, Hong Kong"),
    "Gascoigne Road":     ("Nathan Road, Yau Ma Tei, Hong Kong", "Chatham Road South, Hung Hom, Hong Kong"),
    "Prince Edward Road West": ("Tong Mi Road, Mong Kok, Hong Kong", "Kwai Chung Road, Lai Chi Kok, Hong Kong"),
    "Kau Hui Chik Street": ("Tai Po Market, Tai Po, Hong Kong", "Tai Po Tau, Tai Po, Hong Kong"),  # Approximate for local road
    # Add more as needed
}

# ────────────────────────────────────────────────
# Cache helpers
# ────────────────────────────────────────────────
def load_cache(path):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except:
        return {}

def save_cache(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

landmark_cache = load_cache(LANDMARK_CACHE)
polyline_cache = load_cache(POLYLINE_CACHE)
snap_cache     = load_cache(SNAP_CACHE)
full_geo_cache = load_cache(FULL_GEO_CACHE)

# ────────────────────────────────────────────────
# Core utilities
# ────────────────────────────────────────────────
def decode_polyline(encoded: str) -> List[Tuple[float, float]]:
    points = []
    index, lat, lng = 0, 0, 0
    while index < len(encoded):
        for _ in range(2):
            shift = result = 0
            while True:
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1f) << shift
                shift += 5
                if not (byte & 0x20):
                    break
            delta = (result >> 1) ^ -(result & 1)
            if _ == 0:
                lat += delta
            else:
                lng += delta
        points.append((lat * 1e-5, lng * 1e-5))
    return points


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def parse_road_bound_nearby(text: str) -> Dict[str, str]:
    text = text.strip()
    if not text:
        return {"road": "", "direction": "", "landmark": ""}

    # More flexible split for "near" or similar
    parts = re.split(r'\s+(near|towards|at|by)\s+', text, flags=re.IGNORECASE)
    road_part = parts[0].strip()
    landmark = ' '.join(parts[2:]).strip() if len(parts) > 2 else "" if len(parts) == 1 else parts[-1].strip()

    # Flexible direction: (bound) or "bound/towards XXX"
    m = re.search(r'\(([^)]+ bound)\)|bound\s+([^ ]+)|towards\s+([^ ]+)', road_part, re.IGNORECASE)
    direction = m.group(1) or m.group(2) or m.group(3) or "" if m else ""
    if direction:
        road_part = re.sub(r'\s*\([^)]+\)|bound\s+[^ ]+|towards\s+[^ ]+', '', road_part, flags=re.IGNORECASE).strip()

    return {
        "road": road_part,
        "direction": direction,
        "landmark": landmark
    }


# ────────────────────────────────────────────────
# API calls (with retry + cache) - Increased retries
# ────────────────────────────────────────────────
@retry(stop=stop_after_attempt(10), wait=wait_exponential(min=2, max=60))
def safe_api_get(url: str, params: dict) -> dict:
    r = requests.get(url, params=params, timeout=12)
    r.raise_for_status()
    return r.json()


def get_landmark_coord(landmark: str) -> Optional[Tuple[float, float]]:
    key = f"lm_{landmark.lower().strip()}"
    if key in landmark_cache:
        return landmark_cache[key]

    data = safe_api_get(
        "https://maps.googleapis.com/maps/api/geocode/json",
        {"address": f"{landmark}, Hong Kong", "region": "hk", "key": API_KEY}
    )

    if data.get("status") == "OK" and data.get("results"):
        loc = data["results"][0]["geometry"]["location"]
        coord = (loc["lat"], loc["lng"])
        landmark_cache[key] = coord
        save_cache(landmark_cache, LANDMARK_CACHE)  # Save incrementally
        return coord
    return None


def get_polyline(start: str, end: str, road: str) -> Optional[str]:  # Added road param for conditional logic
    key = f"pl_{start}||{end}"
    if key in polyline_cache:
        return polyline_cache[key]

    params = {
        "origin": start,
        "destination": end,
        "mode": "driving",
        "key": API_KEY
    }
    # Conditionally avoid highways only if the road isn't a highway itself
    if "highway" not in road.lower():
        params["avoid"] = "highways"

    data = safe_api_get(
        "https://maps.googleapis.com/maps/api/directions/json",
        params
    )

    if data.get("status") == "OK" and data.get("routes"):
        poly = data["routes"][0]["overview_polyline"]["points"]
        polyline_cache[key] = poly
        save_cache(polyline_cache, POLYLINE_CACHE)  # Save incrementally
        print(f"Polyline summary: {data['routes'][0].get('summary', 'N/A')} ({start} to {end})")
        return poly
    return None


def snap_to_road(lat: float, lng: float) -> Optional[Tuple[float, float]]:
    key = f"snap_{lat:.6f}_{lng:.6f}"
    if key in snap_cache:
        return snap_cache[key]

    data = safe_api_get(
        "https://roads.googleapis.com/v1/snapToRoads",
        {"path": f"{lat},{lng}", "interpolate": "true", "key": API_KEY}
    )

    if "snappedPoints" in data and data["snappedPoints"]:
        p = data["snappedPoints"][0]["location"]
        coord = (p["latitude"], p["longitude"])
        snap_cache[key] = coord
        save_cache(snap_cache, SNAP_CACHE)  # Save incrementally
        return coord
    return None


def fallback_geocode_full(description: str) -> Optional[Tuple[float, float]]:
    key = f"full_{description.lower().strip()}"
    if key in full_geo_cache:
        return full_geo_cache[key]

    data = safe_api_get(
        "https://maps.googleapis.com/maps/api/geocode/json",
        {"address": f"{description}, Hong Kong", "region": "hk", "key": API_KEY}
    )

    if data.get("status") == "OK" and data.get("results"):
        loc = data["results"][0]["geometry"]["location"]
        coord = (loc["lat"], loc["lng"])
        full_geo_cache[key] = coord
        save_cache(full_geo_cache, FULL_GEO_CACHE)  # Save incrementally
        print(f"  Full geocode → {coord[0]:.6f}, {coord[1]:.6f}")
        return coord
    return None


def validate_on_road(lat: float, lng: float, road_name: str) -> bool:
    data = safe_api_get(
        "https://maps.googleapis.com/maps/api/geocode/json",
        {"latlng": f"{lat},{lng}", "region": "hk", "key": API_KEY}
    )

    if data.get("status") != "OK" or not data.get("results"):
        return False

    road_lower = road_name.lower().strip()
    variations = [road_lower]
    # HK-specific common variations/abbrevs
    if "highway" in road_lower:
        variations.append(road_lower.replace("highway", "hwy"))
        variations.append(road_lower.replace("highway", ""))
    if "road" in road_lower:
        variations.append(road_lower.replace("road", "rd"))
    # Add Chinese if you have a mapping, e.g., "fanling highway" -> "粉嶺公路"

    for result in data["results"]:
        # Check formatted_address
        addr = result.get("formatted_address", "").lower()
        for var in variations:
            if var in addr or difflib.SequenceMatcher(None, var, addr).ratio() > 0.6:
                return True

        # Check address_components for route types
        for comp in result.get("address_components", []):
            comp_types = comp.get("types", [])
            if "route" in comp_types:
                comp_name = comp.get("long_name", "").lower()
                for var in variations:
                    if var in comp_name or difflib.SequenceMatcher(None, var, comp_name).ratio() > 0.7:
                        return True
            # Bonus: check for highway numbers if applicable (e.g., Route 9 for Fanling)
            if "route" in comp_types and "9" in comp.get("long_name", "") and "fanling" in road_lower:
                return True

    return False


# ────────────────────────────────────────────────
# Nearest point on polyline - Improved with segment projection
# ────────────────────────────────────────────────
def project_point_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ap = p - a
    ab = b - a
    proj_scalar = np.dot(ap, ab) / np.dot(ab, ab)
    proj_scalar = np.clip(proj_scalar, 0, 1)
    return a + proj_scalar * ab


def nearest_on_polyline(target_lat: float, target_lng: float, road_points: List[Tuple[float, float]], direction: str = None) -> Tuple[Optional[float], Optional[float], float]:
    if not road_points:
        return None, None, float('inf')

    target = np.array([target_lat, target_lng])
    min_dist = float('inf')
    best_lat, best_lng = None, None

    for i in range(len(road_points) - 1):
        a = np.array(road_points[i])
        b = np.array(road_points[i + 1])
        closest = project_point_to_segment(target, a, b)
        dist = haversine(target_lat, target_lng, closest[0], closest[1])
        if dist < min_dist:
            min_dist = dist
            best_lat, best_lng = closest[0], closest[1]

    # Direction bias: Reverse polyline if bound closer to start
    if direction and best_lat is not None:
        bound_name = direction.replace("bound", "").strip()
        bound_coord = get_landmark_coord(bound_name)
        if bound_coord:
            dist_to_start = haversine(bound_coord[0], bound_coord[1], road_points[0][0], road_points[0][1])
            dist_to_end = haversine(bound_coord[0], bound_coord[1], road_points[-1][0], road_points[-1][1])
            if dist_to_start < dist_to_end:  # Bound towards start? Reverse and recompute
                print("  Reversing polyline for direction alignment")
                road_points = road_points[::-1]
                return nearest_on_polyline(target_lat, target_lng, road_points, None)  # Recurse without direction to avoid loop

    return best_lat, best_lng, min_dist


# ────────────────────────────────────────────────
# Main - batch processing
# ────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting batch coordinate assignment...\n")

    df = pd.read_csv(INPUT_CSV)
    df['lat'] = pd.NA
    df['lng'] = pd.NA

    for idx, row in df.iterrows():
        text = str(row.get('road_bound_nearby', '')).strip()
        if not text:
            continue

        parsed = parse_road_bound_nearby(text)
        road = parsed["road"]
        direction = parsed["direction"]
        landmark = parsed["landmark"]

        print(f"Row {idx}: {text}")

        coord = None
        final_coord = None

        try:
            # Step 1: Get base coordinate
            if landmark:
                coord = get_landmark_coord(landmark)
                time.sleep(SLEEP_TIME)
                if coord:
                    print(f"  Landmark coord: {coord[0]:.6f}, {coord[1]:.6f}")
            else:
                coord = fallback_geocode_full(text)
                time.sleep(SLEEP_TIME)
                if coord:
                    print(f"  No landmark → full string geocode")

            if not coord:
                print("  → Failed to get any coordinate")
                continue

            t_lat, t_lng = coord

            # Step 2: Try named road first (polyline nearest)
            if road in KNOWN_ROADS:
                start, end = KNOWN_ROADS[road]
                poly = get_polyline(start, end, road)
                time.sleep(SLEEP_TIME)

                if poly:
                    points = decode_polyline(poly)
                    n_lat, n_lng, dist = nearest_on_polyline(t_lat, t_lng, points, direction)
                    if n_lat and dist < MAX_DIST_THRESHOLD:
                        if validate_on_road(n_lat, n_lng, road):
                            final_coord = (n_lat, n_lng)
                            print(f"  On named road: {n_lat:.6f}, {n_lng:.6f} (dist {dist:.0f}m) - Validated")
                        else:
                            print("  Polyline point not on road - Falling back")
                    else:
                        print("  → No valid point on polyline or dist too large ({dist:.0f}m)")

            # Step 3: Fallback - Roads API snap (only if no named road result)
            if not final_coord:
                print(f"  → Falling back to Roads snap (road '{road}' unknown or polyline failed)")
                snapped = snap_to_road(t_lat, t_lng)
                time.sleep(SLEEP_TIME)
                if snapped and validate_on_road(snapped[0], snapped[1], road):
                    final_coord = snapped
                    print(f"  Roads snap: {snapped[0]:.6f}, {snapped[1]:.6f} - Validated")
                elif snapped:
                    print(f"  Snap coord: {snapped[0]:.6f}, {snapped[1]:.6f} but validation failed - Using anyway as last resort")
                    final_coord = snapped

            # Save
            if final_coord:
                df.at[idx, 'lat'] = round(final_coord[0], 6)
                df.at[idx, 'lng'] = round(final_coord[1], 6)
            else:
                print("  → No final coord found")

        except Exception as e:
            print(f"  → Error: {str(e)} - Skipping row")

        # Incremental CSV save every 10 rows
        if idx % 10 == 0:
            df.to_csv(OUTPUT_CSV, index=False)

    # Final save
    df.to_csv(OUTPUT_CSV, index=False)

    # Save all caches (already saved incrementally)
    save_cache(landmark_cache, LANDMARK_CACHE)
    save_cache(polyline_cache, POLYLINE_CACHE)
    save_cache(snap_cache, SNAP_CACHE)
    save_cache(full_geo_cache, FULL_GEO_CACHE)

    print(f"\nDone! Output saved to: {OUTPUT_CSV}")