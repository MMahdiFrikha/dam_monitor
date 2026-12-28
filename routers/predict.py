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

    # Shared plain degenerate batch token linking multi-grain facts with zero fact-to-fact FKs
    event_batch_id = db.make_event_batch_id(payload.station_id)

    # Layer 2 Fault Isolation: log Class 3 telemetry, skip Cloud forecasting
    if payload.layer2_risk == 3:
        telemetry_id = db.insert_telemetry(
            payload, curr_distance, curr_flow_rate, curr_rain_raw, curr_soil_raw, curr_tds_voltage, curr_edge_ai_score,
            event_batch_id=event_batch_id,
        )
        if curr_distance < 0:
            fault_msg = "Crest ultrasonic echo signal lost (-1.0 cm) — automatic flood forecast paused until inspected."
        elif curr_tds_voltage <= 0.08:
            fault_msg = "Water quality (TDS) probe disconnected (0.00 V) — automatic flood forecast paused until inspected."
        else:
            fault_msg = "Cross-sensor physics mismatch isolated (Open-Set OOD) — automatic flood forecast paused until instruments are verified."
        db.insert_notification(
            station_id=payload.station_id,
            event_batch_id=event_batch_id,
            fog_class_id=3,
            category="maintenance",
            severity=1,
            message=fault_msg,
            detail=f"Clearance reading {curr_distance:.1f} cm · Outflow {curr_flow_rate:.1f} L/min · Rain {curr_rain_raw} · Soil {curr_soil_raw} · TDS {curr_tds_voltage:.2f} V",
            is_read=False,
        )
        return {
            "status": "blocked_by_fault_gatekeeper",
            "telemetry_id": telemetry_id,
            "event_batch_id": event_batch_id,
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
        payload, curr_distance, curr_flow_rate, curr_rain_raw, curr_soil_raw, curr_tds_voltage, curr_edge_ai_score,
        event_batch_id=event_batch_id,
    )
    forecast_id = db.insert_forecast(
        payload.station_id,
        preds["dist_model_id"],
        preds["distance"],
        preds["flow"],
        preds["soil"],
        min_proj,
        breach_step,
        step_interval_sec=payload.step_interval_sec,
        event_batch_id=event_batch_id,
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

    fused_breach = weather_fused.get("breach_step")
    if payload.layer2_risk == 2 or payload.overflow_alert or fused_breach:
        notif_cat, notif_sev = "alert", 2
        notif_msg = (
            f"Critical flood outlook — projected clearance reaches {weather_fused.get('min_projected_clearance_cm', min_proj):.1f} cm"
            + (f" at {fused_breach}." if fused_breach else ".")
        )
    elif payload.layer2_risk == 1:
        notif_cat, notif_sev = "telemetry", 1
        notif_msg = f"Watch condition logged — clearance {curr_distance:.1f} cm, 24h projected min {min_proj:.1f} cm."
    else:
        notif_cat, notif_sev = "telemetry", 0
        notif_msg = f"24-hour forecast updated — crest clearance steady at {curr_distance:.1f} cm (min {min_proj:.1f} cm)."

    db.insert_notification(
        station_id=payload.station_id,
        event_batch_id=event_batch_id,
        fog_class_id=payload.layer2_risk,
        category=notif_cat,
        severity=notif_sev,
        message=notif_msg,
        detail=f"Clearance {curr_distance:.1f} cm · Outflow {curr_flow_rate:.1f} L/min · 24h min {min_proj:.1f} cm",
        is_read=False,
    )

    return {
        "telemetry_id": telemetry_id,
        "forecast_id": forecast_id,
        "event_batch_id": event_batch_id,
        "horizon_steps": preds["horizon_steps"],
        "step_interval_sec": payload.step_interval_sec,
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
