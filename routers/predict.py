from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException

from config import CRITICAL_CLEARANCE_CM
import database as db
from schemas import TelemetryPayload
from services.forecaster import forecaster

router = APIRouter(tags=["Forecasting"])


@router.post("/predict")
def predict_horizon(payload: TelemetryPayload):
    raw_array = np.array(payload.sequence, dtype=np.float32)
    if raw_array.size != 252:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 252 values (36 timesteps x 7 features), received {raw_array.size}.",
        )

    timesteps_2d = raw_array.reshape(36, 7)
    latest = timesteps_2d[-1]
    # Exact scaler feature order: [flow_rate_l_min, distance_cm, rain_raw, soil_raw, tds_voltage, tank_fullness, rain_rolling_sum_6]
    curr_flow_rate = float(latest[0])
    curr_distance = float(latest[1])
    curr_rain_raw = int(latest[2])
    curr_soil_raw = int(latest[3])
    curr_tds_voltage = float(latest[4])
    curr_edge_ai_score = float(payload.edge_ai_score)

    # Layer 2 Fault Isolation: log Class 3 telemetry, skip Cloud forecasting
    if payload.layer2_risk == 3:
        telemetry_id = db.insert_telemetry(
            payload, curr_distance, curr_flow_rate, curr_rain_raw, curr_soil_raw, curr_tds_voltage, curr_edge_ai_score
        )
        return {
            "status": "blocked_by_fault_gatekeeper",
            "telemetry_id": telemetry_id,
            "message": "Class 3 hardware fault isolated — Cloud forecast skipped.",
        }

    if not forecaster.loaded:
        raise HTTPException(status_code=503, detail="ML model assets are not loaded on this instance.")

    try:
        preds = forecaster.predict_6_steps(timesteps_2d, payload.layer2_risk)
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Inference error: {err}")

    min_proj = min(preds["distance"])
    breach_idx = next((i for i, d in enumerate(preds["distance"]) if d <= CRITICAL_CLEARANCE_CM), None)
    breach_step = f"t+{breach_idx + 1}" if breach_idx is not None else None

    telemetry_id = db.insert_telemetry(
        payload, curr_distance, curr_flow_rate, curr_rain_raw, curr_soil_raw, curr_tds_voltage, curr_edge_ai_score
    )
    forecast_id = db.insert_forecast(
        telemetry_id,
        payload.station_id,
        preds["dist_model_id"],
        preds["distance"],
        preds["flow"],
        preds["soil"],
        min_proj,
        breach_step,
    )

    return {
        "telemetry_id": telemetry_id,
        "forecast_id": forecast_id,
        "prediction_distance": preds["distance"],
        "prediction_flow_rate": preds["flow"],
        "prediction_soil_raw": preds["soil"],
        "distance_model_used": preds["active_model"],
        "min_projected_clearance_cm": min_proj,
        "breach_step": breach_step,
    }
