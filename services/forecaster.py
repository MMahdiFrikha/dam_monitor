from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb

from config import BASE_DIR


def resolve_model_path(filename: str) -> Path | None:
    """Look for model assets in models/, root, or workspace cloud_layer/Final_model."""
    candidates = [
        BASE_DIR / "models" / filename,
        BASE_DIR / filename,
        BASE_DIR.parent / "datasets" / "cloud_layer" / "Final_model" / "my-hf-forecaster" / "models" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


class ForecasterService:
    """Loads XGBoost & LightGBM models and executes risk-aware multi-step forecasting."""

    def __init__(self) -> None:
        self.loaded = False
        self.scaler_lgb = None
        self.scaler_xgb = None
        self.xgb_soil = None
        self.lgb_flow = None
        self.xgb_dist = None
        self.lgb_dist = None
        self._load()

    def _load(self) -> None:
        try:
            paths = {
                "scaler_lgb": resolve_model_path("scaler_lgb.pkl"),
                "scaler_xgb": resolve_model_path("scaler_xgboost.pkl"),
                "xgb_soil": resolve_model_path("xgb_model_soil_raw.json"),
                "lgb_flow": resolve_model_path("lgbm_model_flow_rate_l_min.pkl"),
                "xgb_dist": resolve_model_path("xgb_model_distance_cm.json"),
                "lgb_dist": resolve_model_path("lgbm_model_distance_cm.pkl"),
            }
            if not all(paths.values()):
                print("[MODELS] Model files missing — running in API-only mode.")
                return

            self.scaler_lgb = joblib.load(paths["scaler_lgb"])
            self.scaler_xgb = joblib.load(paths["scaler_xgb"])

            self.xgb_soil = xgb.XGBRegressor()
            self.xgb_soil.load_model(str(paths["xgb_soil"]))

            self.lgb_flow = joblib.load(paths["lgb_flow"])

            self.xgb_dist = xgb.XGBRegressor()
            self.xgb_dist.load_model(str(paths["xgb_dist"]))

            self.lgb_dist = joblib.load(paths["lgb_dist"])
            self.loaded = True
            print("[MODELS] All XGBoost & LightGBM models loaded.")
        except Exception as err:
            print(f"[MODELS] Load error: {err}")

    @staticmethod
    def _inverse_col(scaler, scaled_vals: np.ndarray, col_idx: int) -> list[float]:
        arr = np.asarray(scaled_vals, dtype=np.float32).ravel()[:6]
        dummy = np.zeros((len(arr), 7), dtype=np.float32)
        dummy[:, col_idx] = arr
        return scaler.inverse_transform(dummy)[:, col_idx].tolist()

    def predict_6_steps(self, timesteps_2d: np.ndarray, layer2_risk: int) -> dict:
        scaled_xgb = self.scaler_xgb.transform(timesteps_2d).reshape(1, -1)
        scaled_lgb = self.scaler_lgb.transform(timesteps_2d).reshape(1, -1)

        soil_scaled = self.xgb_soil.predict(scaled_xgb)
        flow_scaled = self.lgb_flow.predict(scaled_lgb)

        if layer2_risk in (1, 2):
            dist_scaled = self.lgb_dist.predict(scaled_lgb)
            dist_scaler = self.scaler_lgb
            active_model, dist_model_id = "LightGBM", "cloud-lgb-dist"
        else:
            dist_scaled = self.xgb_dist.predict(scaled_xgb)
            dist_scaler = self.scaler_xgb
            active_model, dist_model_id = "XGBoost", "cloud-xgb-dist"

        # Scaler feature order from Cloud_training.ipynb:
        # [0: flow_rate_l_min, 1: distance_cm, 2: rain_raw, 3: soil_raw, 4: tds_voltage, 5: tank_fullness, 6: rain_rolling_sum_6]
        dist_real = [round(float(x), 2) for x in self._inverse_col(dist_scaler, dist_scaled, 1)]
        flow_real = [round(float(x), 2) for x in self._inverse_col(self.scaler_lgb, flow_scaled, 0)]
        soil_real = [round(float(x), 1) for x in self._inverse_col(self.scaler_xgb, soil_scaled, 3)]

        return {
            "distance": dist_real,
            "flow": flow_real,
            "soil": soil_real,
            "active_model": active_model,
            "dist_model_id": dist_model_id,
        }


forecaster = ForecasterService()
