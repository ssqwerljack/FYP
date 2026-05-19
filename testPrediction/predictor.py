import numpy as np
import scipy.sparse as sp
import xgboost as xgb

class FullPredictor:
    """Custom class used during model training - must match exactly"""

    def __init__(self, booster, normal_preprocessor, location_encoder,
                 has_location, apply_log, cat_cols, num_cols, feature_names, scaler):
        self.booster = booster
        self.normal_preprocessor = normal_preprocessor
        self.location_encoder = location_encoder
        self.has_location = has_location
        self.apply_log = apply_log
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.feature_names = feature_names
        self.scaler = scaler

    def predict(self, X_df):
        X_df = X_df.copy()

        # === Scaling - MUST include road_bound_nearby_encoded ===
        num_to_scale = [
            'lat_norm', 'lng_norm', 'dist_from_central',
            'hour', 'day_of_week', 'season',
            'severity_numeric', 'traffic_density_numeric',
            'incident_type_numeric', 'region_numeric',
            'number_of_lanes_closed', 'heavy_vehicle',
            'road_bound_nearby_encoded'          # ← ADD THIS
        ]
        num_to_scale = [c for c in num_to_scale if c in X_df.columns]

        if self.scaler is not None and num_to_scale:
            X_df[num_to_scale] = self.scaler.transform(X_df[num_to_scale])

        # Preprocessor (OneHot + passthrough)
        if self.normal_preprocessor is not None:
            Xs = self.normal_preprocessor.transform(X_df[self.cat_cols + self.num_cols])
        else:
            Xs = np.empty((len(X_df), 0))

        # Location target encoding (if used)
        if self.has_location and self.location_encoder is not None:
            X_loc = self.location_encoder.transform(X_df[['location_direction']])
            X_prep = sp.hstack([sp.csr_matrix(Xs), X_loc.values.reshape(-1, 1)]).toarray()
        else:
            X_prep = Xs.toarray() if sp.issparse(Xs) else Xs

        dmatrix = xgb.DMatrix(X_prep, feature_names=self.feature_names)
        pred_log = self.booster.predict(dmatrix)
        pred = np.expm1(pred_log) if self.apply_log else pred_log

        return np.clip(pred, 10, 720)
