from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM
import database as db
from schemas import TelemetryPayload, WeatherFusionPreviewRequest, WeatherOverride
from services.forecaster import forecaster
from services.weather import build_weather_override, fetch_open_meteo, fuse_weather_with_forecast

router = APIRouter(tags=["Forecasting"])


def _resolve_weather_context(override: WeatherOverride | None) -> dict:
    if override is not None:
        return build_weather_override(
            precip_next_6h_mm=override.precip_next_6h_mm,
            precip_next_24h_mm=override.precip_next_24h_mm,
            rain_probability_pct=override.rain_probability_pct,
            temperature_c=override.temperature_c,
            humidity_pct=override.humidity_pct,
            wind_speed_kmh=override.wind_speed_kmh,
            hourly_precip_mm=override.hourly_precip_mm,
            hourly_prob_pct=override.hourly_prob_pct,
        )
    return fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)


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
        preds = forecaster.predict_horizon(timesteps_2d, payload.layer2_risk)
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Inference error: {err}")

    min_proj = min(preds["distance"])
    breach_idx = next((i for i, d in enumerate(preds["distance"]) if d <= CRITICAL_CLEARANCE_CM), None)
    breach_step = f"t+{breach_idx + 1}" if breach_idx is not None else None

    # Persist PURE untouched Cloud v3.2 24-step AI prediction in Supabase (scientific ground truth)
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

    weather = _resolve_weather_context(payload.weather_override)
    weather_fused = fuse_weather_with_forecast(
        dist_ai=preds["distance"],
        flow_ai=preds["flow"],
        soil_ai=preds["soil"],
        current_soil_raw=curr_soil_raw,
        weather=weather,
        critical_clearance_cm=CRITICAL_CLEARANCE_CM,
        empirical_dist_mae=preds["empirical_dist_mae_cm"],
    )

    return {
        "telemetry_id": telemetry_id,
        "forecast_id": forecast_id,
        "horizon_steps": preds["horizon_steps"],
        "prediction_distance": preds["distance"],
        "distance_lower": preds["distance_lower"],
        "distance_upper": preds["distance_upper"],
        "prediction_flow_rate": preds["flow"],
        "prediction_soil_raw": preds["soil"],
        "distance_model_used": preds["active_model"],
        "min_projected_clearance_cm": min_proj,
        "breach_step": breach_step,
        "confidence_zones": preds["confidence_zones"],
        "weather_context": weather,
        "weather_fused_forecast": weather_fused,
    }


@router.post("/forecast/weather-preview")
def weather_fusion_preview(req: WeatherFusionPreviewRequest):
    """Stateless Cloud v3.2 (24-step) + Weather-Fusion test endpoint.
    Runs real models + optional weather_override with ZERO Supabase writes.
    """
    raw_array = np.array(req.sequence, dtype=np.float32)
    if raw_array.size != 252:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 252 values (36 timesteps x 7 features), received {raw_array.size}.",
        )
    if not forecaster.loaded:
        raise HTTPException(status_code=503, detail="ML model assets are not loaded on this instance.")

    timesteps_2d = raw_array.reshape(36, 7)
    curr_soil_raw = float(timesteps_2d[-1, 3])
    preds = forecaster.predict_horizon(timesteps_2d, req.layer2_risk)

    min_proj = min(preds["distance"])
    breach_idx = next((i for i, d in enumerate(preds["distance"]) if d <= CRITICAL_CLEARANCE_CM), None)
    breach_step = f"t+{breach_idx + 1}" if breach_idx is not None else None

    weather = _resolve_weather_context(req.weather_override)
    weather_fused = fuse_weather_with_forecast(
        dist_ai=preds["distance"],
        flow_ai=preds["flow"],
        soil_ai=preds["soil"],
        current_soil_raw=curr_soil_raw,
        weather=weather,
        critical_clearance_cm=CRITICAL_CLEARANCE_CM,
        empirical_dist_mae=preds["empirical_dist_mae_cm"],
    )

    return {
        "persisted": False,
        "horizon_steps": preds["horizon_steps"],
        "distance_model_used": preds["active_model"],
        "confidence_zones": preds["confidence_zones"],
        "pure_ai_forecast": {
            "prediction_distance": preds["distance"],
            "distance_lower": preds["distance_lower"],
            "distance_upper": preds["distance_upper"],
            "prediction_flow_rate": preds["flow"],
            "prediction_soil_raw": preds["soil"],
            "min_projected_clearance_cm": min_proj,
            "breach_step": breach_step,
        },
        "weather_context": weather,
        "weather_fused_forecast": weather_fused,
    }
