from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import xgboost as xgb

from config import BASE_DIR

HORIZON_STEPS = 24

DEFAULT_EMPIRICAL_DIST_MAE = [
    0.029, 0.066, 0.102, 0.146, 0.189, 0.233,
    0.286, 0.339, 0.392, 0.438, 0.483, 0.529,
    0.581, 0.633, 0.685, 0.737, 0.789, 0.841,
    0.892, 0.944, 0.995, 1.046, 1.098, 1.149,
]

DEFAULT_CONFIDENCE_ZONES = [
    {"name": "High Confidence", "range": "t+1..t+6", "start": 1, "end": 6, "r2": 0.9974, "mae_cm": 0.127},
    {"name": "Medium Confidence", "range": "t+7..t+12", "start": 7, "end": 12, "r2": 0.9835, "mae_cm": 0.410},
    {"name": "Extended Horizon", "range": "t+13..t+18", "start": 13, "end": 18, "r2": 0.9569, "mae_cm": 0.708},
    {"name": "Long-Range Outlook", "range": "t+19..t+24", "start": 19, "end": 24, "r2": 0.9155, "mae_cm": 1.026},
]


def resolve_model_path(filename: str) -> Path | None:
    """Look for model assets in models/ or root directory."""
    candidates = [
        BASE_DIR / "models" / filename,
        BASE_DIR / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


class DLinearRuntime:
    """Zero-pickle pure-NumPy runtime for Zeng et al. (AAAI 2023) Decomposition-Linear forecaster."""

    def __init__(self, npz_path: Path) -> None:
        d = np.load(npz_path)
        self.kernel = int(d["kernel"][0])
        self.mean = d["mean"].astype(np.float32)
        self.scale = d["scale"].astype(np.float32)
        self.coef = d["coef"].astype(np.float32)          # (H, D)
        self.intercept = d["intercept"].astype(np.float32)  # (H,)

    def predict_delta(self, seq_36x5: np.ndarray, doy: int) -> np.ndarray:
        k = self.kernel
        pad = np.vstack([np.repeat(seq_36x5[:1, :], k - 1, axis=0), seq_36x5])
        cs = np.cumsum(pad, axis=0)
        zeros = np.zeros((1, seq_36x5.shape[1]), dtype=np.float32)
        trend = (cs[k - 1 :, :] - np.vstack([zeros, cs[:-k, :]])) / float(k)
        seasonal = seq_36x5 - trend
        fourier = np.array(
            [
                math.sin(2.0 * math.pi * doy / 365.25),
                math.cos(2.0 * math.pi * doy / 365.25),
                math.sin(4.0 * math.pi * doy / 365.25),
                math.cos(4.0 * math.pi * doy / 365.25),
            ],
            dtype=np.float32,
        )
        feat = np.concatenate([trend.ravel(), seasonal.ravel(), fourier]).astype(np.float32)
        feat_s = (feat - self.mean) / self.scale
        return (feat_s @ self.coef.T + self.intercept).astype(np.float32)


class ForecasterService:
    """
    CIVILEA Cloud Layer v3.2 — Pickle-Free 24-Step Risk-Aware Multi-Horizon Forecaster
    Trained on clean Segura timeline (0% Class-3 fault pollution, 5-fold TimeSeriesSplit):
      - Distance Calm  (risk == 0)    : Clean Residual XGBoost (R2=0.9974 t+1..6 -> 0.9155 t+19..24)
      - Distance Storm (risk in {1,2}): DLinear AAAI 2023 (smooth 24-step flood hydrograph)
      - Soil Moisture  (t+1..t+24)    : Clean Residual XGBoost (+31.3% over Naive at t+19..24!)
      - Spillway Flow  (t+1..t+24)    : L1 (reg:absoluteerror) Residual XGBoost
      - Empirical 5-Fold Confidence Bands exported transparently per step (t+1 .. t+24)
    """

    def __init__(self) -> None:
        self.loaded = False
        self.horizon_steps = HORIZON_STEPS
        self.clim: dict[str, dict[int, float]] = {}
        self.empirical_dist_mae: list[float] = list(DEFAULT_EMPIRICAL_DIST_MAE)
        self.confidence_zones: list[dict[str, Any]] = list(DEFAULT_CONFIDENCE_ZONES)
        self.xgb_dist_calm: xgb.Booster | None = None
        self.dlin_dist_storm: DLinearRuntime | None = None
        self.xgb_soil: xgb.Booster | None = None
        self.xgb_flow_multi: xgb.Booster | None = None
        self.xgb_flow_steps: list[xgb.Booster] = []
        self._load()

    def _load(self) -> None:
        try:
            clim_p = resolve_model_path("cloud_v32_climatology.json")
            dist_xgb_p = resolve_model_path("cloud_v32_xgb_dist_calm_h24.json")
            dist_dlin_p = resolve_model_path("cloud_v32_dlinear_dist_storm_h24.npz")
            soil_xgb_p = resolve_model_path("cloud_v32_xgb_soil_h24.json")
            flow_multi_p = resolve_model_path("cloud_v32_xgb_flow_l1_h24.json")
            flow_step_ps = [resolve_model_path(f"cloud_v32_xgb_flow_l1_h{h}.json") for h in range(HORIZON_STEPS)]

            has_flow = (flow_multi_p is not None) or all(flow_step_ps)
            if not all([clim_p, dist_xgb_p, dist_dlin_p, soil_xgb_p]) or not has_flow:
                print("[MODELS] Cloud v3.2 (24-step) assets missing — running in API-only mode.")
                return

            with open(clim_p, encoding="utf-8") as f:
                raw_meta = json.load(f)
            raw_clim = raw_meta.get("climatology", raw_meta)
            self.clim = {k: {int(dk): float(dv) for dk, dv in v.items()} for k, v in raw_clim.items()}
            self.horizon_steps = int(raw_meta.get("horizon_steps", HORIZON_STEPS))
            if "empirical_dist_mae_cm" in raw_meta:
                self.empirical_dist_mae = [float(x) for x in raw_meta["empirical_dist_mae_cm"]]
            if "confidence_zones" in raw_meta:
                self.confidence_zones = list(raw_meta["confidence_zones"])

            self.xgb_dist_calm = xgb.Booster()
            self.xgb_dist_calm.load_model(str(dist_xgb_p))

            self.dlin_dist_storm = DLinearRuntime(dist_dlin_p)

            self.xgb_soil = xgb.Booster()
            self.xgb_soil.load_model(str(soil_xgb_p))

            if flow_multi_p is not None:
                self.xgb_flow_multi = xgb.Booster()
                self.xgb_flow_multi.load_model(str(flow_multi_p))
                self.xgb_flow_steps = []
            else:
                self.xgb_flow_multi = None
                self.xgb_flow_steps = []
                for fp in flow_step_ps:
                    fm = xgb.Booster()
                    fm.load_model(str(fp))
                    self.xgb_flow_steps.append(fm)

            self.loaded = True
            print(f"[MODELS] Cloud v3.2 pickle-free {self.horizon_steps}-step bundle loaded (zero sklearn).")
        except Exception as err:
            print(f"[MODELS] Load error: {err}")

    def _extract_features(self, win_36x7: np.ndarray, doy: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract exact 49 tabular features + 36x5 sequence tensor from 36x7 Render payload."""
        fl = np.maximum(0.0, win_36x7[:, 0].astype(np.float32))
        fl_log = np.log1p(fl)
        d = win_36x7[:, 1].astype(np.float32)
        r = np.maximum(0.0, win_36x7[:, 2].astype(np.float32))
        s = win_36x7[:, 3].astype(np.float32)
        t = win_36x7[:, 4].astype(np.float32)

        doy_key = min(max(int(doy), 1), 366)
        tab = np.array(
            [
                d[-1], d[-2], d[-4], d[-7], d[-13], d[-25], d[0],
                d[-1] - d[-2], d[-1] - d[-4], d[-1] - d[-7], d[-1] - d[-13], d[-1] - d[0],
                float(np.mean(d[-7:])), float(np.std(d[-7:])), float(np.min(d[-7:])), float(np.mean(d)),
                fl_log[-1], fl_log[-2], fl_log[-4], fl_log[-7], fl_log[-13],
                fl_log[-1] - fl_log[-2], fl_log[-1] - fl_log[-7],
                float(np.mean(fl_log[-7:])), float(np.std(fl_log[-7:])), float(np.mean(fl_log)),
                s[-1], s[-2], s[-4], s[-7], s[-13],
                s[-1] - s[-2], s[-1] - s[-7], float(np.mean(s[-7:])),
                r[-1], r[-2], float(np.sum(r[-6:])), float(np.sum(r[-14:])), float(np.sum(r)), float(np.max(r[-6:])),
                t[-1], max(0.0, 40.0 - float(d[-1])),
                math.sin(2.0 * math.pi * doy_key / 365.25),
                math.cos(2.0 * math.pi * doy_key / 365.25),
                math.sin(4.0 * math.pi * doy_key / 365.25),
                math.cos(4.0 * math.pi * doy_key / 365.25),
                float(d[-1]) - self.clim["dist"][doy_key],
                float(fl_log[-1]) - self.clim["flow_log"][doy_key],
                float(s[-1]) - self.clim["soil"][doy_key],
            ],
            dtype=np.float32,
        ).reshape(1, -1)

        seq_36x5 = np.column_stack([fl_log, d, r, s, t]).astype(np.float32)
        return tab, seq_36x5

    def build_confidence_bands(self, dist_vals: list[float]) -> tuple[list[float], list[float]]:
        """Compute empirically calibrated expanding uncertainty bounds (90% envelope = +/- 1.65 * 5-fold MAE)."""
        lo, hi = [], []
        for i, val in enumerate(dist_vals):
            mae = self.empirical_dist_mae[i] if i < len(self.empirical_dist_mae) else self.empirical_dist_mae[-1]
            half_w = 1.65 * mae
            lo.append(round(max(0.0, val - half_w), 2))
            hi.append(round(min(40.0, val + half_w), 2))
        return lo, hi

    def predict_horizon(self, timesteps_2d: np.ndarray, layer2_risk: int, doy: int | None = None) -> dict[str, Any]:
        if doy is None:
            doy = datetime.now(timezone.utc).timetuple().tm_yday

        H = self.horizon_steps
        tab_49, seq_36x5 = self._extract_features(timesteps_2d, doy)
        cur_flow = max(0.0, float(timesteps_2d[-1, 0]))
        cur_dist = float(timesteps_2d[-1, 1])
        cur_soil = float(timesteps_2d[-1, 3])

        # Risk-Aware Dynamic Distance Routing (Supabase FK-compatible model IDs!)
        if layer2_risk in (1, 2):
            delta_dist = self.dlin_dist_storm.predict_delta(seq_36x5, doy)
            active_model = "DLinear-AAAI23 (v3.2 · 24-step)"
            dist_model_id = "cloud-lgb-dist"
        else:
            delta_dist = np.asarray(self.xgb_dist_calm.inplace_predict(tab_49), dtype=np.float32).ravel()
            active_model = "Residual-XGBoost (v3.2 · 24-step)"
            dist_model_id = "cloud-xgb-dist"

        delta_soil = np.asarray(self.xgb_soil.inplace_predict(tab_49), dtype=np.float32).ravel()
        if self.xgb_flow_multi is not None:
            delta_flow = np.asarray(self.xgb_flow_multi.inplace_predict(tab_49), dtype=np.float32).ravel()
        else:
            delta_flow = np.array(
                [float(np.asarray(m.inplace_predict(tab_49)).ravel()[0]) for m in self.xgb_flow_steps],
                dtype=np.float32,
            )

        dist_real = [round(float(x), 2) for x in np.clip(cur_dist + delta_dist[:H], 0.0, 40.0)]
        flow_real = [round(float(x), 2) for x in np.clip(cur_flow + delta_flow[:H], 0.0, 1000.0)]
        soil_real = [round(float(x), 1) for x in np.clip(cur_soil + delta_soil[:H], 850.0, 4095.0)]
        dist_lo, dist_hi = self.build_confidence_bands(dist_real)

        return {
            "horizon_steps": H,
            "distance": dist_real,
            "distance_lower": dist_lo,
            "distance_upper": dist_hi,
            "flow": flow_real,
            "soil": soil_real,
            "active_model": active_model,
            "dist_model_id": dist_model_id,
            "confidence_zones": self.confidence_zones,
            "empirical_dist_mae_cm": self.empirical_dist_mae[:H],
        }

    # Backward-compatible alias
    def predict_6_steps(self, timesteps_2d: np.ndarray, layer2_risk: int, doy: int | None = None) -> dict[str, Any]:
        return self.predict_horizon(timesteps_2d, layer2_risk, doy=doy)


forecaster = ForecasterService()
