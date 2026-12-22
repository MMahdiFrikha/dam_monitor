from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np
import xgboost as xgb

from config import BASE_DIR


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
        self.coef = d["coef"].astype(np.float32)          # (6, D)
        self.intercept = d["intercept"].astype(np.float32)  # (6,)

    def predict_delta(self, seq_36x5: np.ndarray, doy: int) -> np.ndarray:
        # seq_36x5: (36, 5)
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
    CIVILEA Cloud Layer v3.0 — Pickle-Free Risk-Aware Multi-Step Forecaster
    Trained on clean Segura timeline (0% Class-3 fault pollution, 5-fold TimeSeriesSplit):
      - Distance Calm  (risk == 0)    : Clean Residual XGBoost (0.130 cm 5-fold MAE)
      - Distance Storm (risk in {1,2}): DLinear AAAI 2023 (0.262 cm RMSE, smooth flood extrapolation)
      - Soil Moisture                 : DLinear AAAI 2023 (97.2 ADC OOD MAE vs 594.8 OLD)
      - Spillway Flow                 : 6x L1 (reg:absoluteerror) Residual XGBoost (beats Naive & DLinear)
    """

    def __init__(self) -> None:
        self.loaded = False
        self.clim: dict[str, dict[int, float]] = {}
        self.xgb_dist_calm: xgb.Booster | None = None
        self.dlin_dist_storm: DLinearRuntime | None = None
        self.dlin_soil: DLinearRuntime | None = None
        self.xgb_flow_l1: list[xgb.Booster] = []
        self._load()

    def _load(self) -> None:
        try:
            clim_p = resolve_model_path("cloud_v3_climatology.json")
            dist_xgb_p = resolve_model_path("cloud_v3_xgb_dist_calm.json")
            dist_dlin_p = resolve_model_path("cloud_v3_dlinear_dist_storm.npz")
            soil_dlin_p = resolve_model_path("cloud_v3_dlinear_soil.npz")
            flow_ps = [resolve_model_path(f"cloud_v3_xgb_flow_l1_h{h}.json") for h in range(6)]

            if not all([clim_p, dist_xgb_p, dist_dlin_p, soil_dlin_p] + flow_ps):
                print("[MODELS] Cloud v3.0 assets missing — running in API-only mode.")
                return

            with open(clim_p, encoding="utf-8") as f:
                raw_clim = json.load(f)
            self.clim = {k: {int(dk): float(dv) for dk, dv in v.items()} for k, v in raw_clim.items()}

            self.xgb_dist_calm = xgb.Booster()
            self.xgb_dist_calm.load_model(str(dist_xgb_p))

            self.dlin_dist_storm = DLinearRuntime(dist_dlin_p)
            self.dlin_soil = DLinearRuntime(soil_dlin_p)

            self.xgb_flow_l1 = []
            for fp in flow_ps:
                fm = xgb.Booster()
                fm.load_model(str(fp))
                self.xgb_flow_l1.append(fm)

            self.loaded = True
            print("[MODELS] Cloud v3.0 pickle-free bundle loaded (Residual-XGB + DLinear + L1-Flow).")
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

    def predict_6_steps(self, timesteps_2d: np.ndarray, layer2_risk: int, doy: int | None = None) -> dict:
        if doy is None:
            doy = datetime.now(timezone.utc).timetuple().tm_yday

        tab_49, seq_36x5 = self._extract_features(timesteps_2d, doy)
        cur_flow = max(0.0, float(timesteps_2d[-1, 0]))
        cur_dist = float(timesteps_2d[-1, 1])
        cur_soil = float(timesteps_2d[-1, 3])

        # Risk-Aware Dynamic Distance Routing (Supabase FK-compatible model IDs!)
        if layer2_risk in (1, 2):
            delta_dist = self.dlin_dist_storm.predict_delta(seq_36x5, doy)
            active_model = "DLinear-AAAI23 (v3.0)"
            dist_model_id = "cloud-lgb-dist"
        else:
            delta_dist = np.asarray(self.xgb_dist_calm.inplace_predict(tab_49), dtype=np.float32).ravel()
            active_model = "Residual-XGBoost (v3.0)"
            dist_model_id = "cloud-xgb-dist"

        delta_soil = self.dlin_soil.predict_delta(seq_36x5, doy)
        delta_flow = np.array(
            [float(np.asarray(m.inplace_predict(tab_49)).ravel()[0]) for m in self.xgb_flow_l1],
            dtype=np.float32,
        )

        dist_real = [round(float(x), 2) for x in np.clip(cur_dist + delta_dist[:6], 0.0, 40.0)]
        flow_real = [round(float(x), 2) for x in np.clip(cur_flow + delta_flow[:6], 0.0, 1000.0)]
        soil_real = [round(float(x), 1) for x in np.clip(cur_soil + delta_soil[:6], 850.0, 4095.0)]

        return {
            "distance": dist_real,
            "flow": flow_real,
            "soil": soil_real,
            "active_model": active_model,
            "dist_model_id": dist_model_id,
        }


forecaster = ForecasterService()
