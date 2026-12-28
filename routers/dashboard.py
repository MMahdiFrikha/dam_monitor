from __future__ import annotations

import json
from typing import Any
from fastapi import APIRouter, HTTPException, Query

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM, DEFAULT_STATION_ID
import database as db
from schemas import (
    NotificationReadUpdate,
    OperatorActionCreate,
    OperatorActionStatusUpdate,
    SensorCalibrationUpdate,
    StationConfigUpdate,
)
from services.forecaster import forecaster
from services.weather import build_weather_override, fetch_open_meteo, fuse_weather_with_forecast

router = APIRouter(tags=["Dashboard & Sensors"])


def _parse_horizon(val: Any) -> list[float]:
    if isinstance(val, list):
        return [float(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except Exception:
            pass
    return []


@router.get("/dashboard/latest")
def dashboard_latest(
    station_id: str = DEFAULT_STATION_ID,
    override_precip_6h_mm: float | None = Query(default=None, ge=0.0, le=300.0),
    override_precip_24h_mm: float | None = Query(default=None, ge=0.0, le=600.0),
    override_rain_prob_pct: int | None = Query(default=None, ge=0, le=100),
    override_temp_c: float | None = Query(default=None, ge=-10.0, le=55.0),
    override_humidity_pct: int | None = Query(default=None, ge=0, le=100),
    override_wind_kmh: float | None = Query(default=None, ge=0.0, le=200.0),
):
    state = db.get_latest_dashboard_state(station_id)

    has_override = any(
        v is not None
        for v in (
            override_precip_6h_mm,
            override_precip_24h_mm,
            override_rain_prob_pct,
            override_temp_c,
            override_humidity_pct,
            override_wind_kmh,
        )
    )

    if has_override:
        p6 = override_precip_6h_mm if override_precip_6h_mm is not None else 0.0
        weather = build_weather_override(
            precip_next_6h_mm=p6,
            precip_next_24h_mm=override_precip_24h_mm,
            rain_probability_pct=override_rain_prob_pct if override_rain_prob_pct is not None else (85 if (p6 > 0 or (override_precip_24h_mm or 0) > 0) else 0),
            temperature_c=override_temp_c if override_temp_c is not None else 18.0,
            humidity_pct=override_humidity_pct if override_humidity_pct is not None else 75,
            wind_speed_kmh=override_wind_kmh if override_wind_kmh is not None else 15.0,
        )
    else:
        weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
        if not weather.get("available"):
            cached = db.get_latest_weather(station_id)
            if cached:
                weather = {
                    **cached,
                    "available": True,
                    "stale": True,
                    "is_override": False,
                }

    state["weather"] = weather

    dist_ai = _parse_horizon(state.get("prediction_distance"))
    flow_ai = _parse_horizon(state.get("prediction_flow_rate"))
    soil_ai = _parse_horizon(state.get("prediction_soil_raw"))
    curr_soil = float(state.get("soil_raw") if state.get("soil_raw") is not None else 2550.0)
    crit_cm = float(state.get("critical_clearance_cm") or CRITICAL_CLEARANCE_CM)

    d_lo, d_hi = forecaster.build_confidence_bands(dist_ai)
    state["horizon_steps"] = len(dist_ai)
    state["forecast_step_interval_sec"] = int(state.get("forecast_step_interval_sec") or 3600)
    state["distance_lower"] = d_lo
    state["distance_upper"] = d_hi
    state["confidence_zones"] = forecaster.confidence_zones

    state["weather_fused_forecast"] = fuse_weather_with_forecast(
        dist_ai=dist_ai,
        flow_ai=flow_ai,
        soil_ai=soil_ai,
        current_soil_raw=curr_soil,
        weather=weather,
        critical_clearance_cm=crit_cm,
        empirical_dist_mae=forecaster.empirical_dist_mae,
    )
    return state


@router.get("/weather/refresh")
def refresh_weather(station_id: str = DEFAULT_STATION_ID):
    weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON, force_refresh=True)
    if weather.get("available"):
        wid = db.insert_weather(station_id, weather)
        if wid is not None:
            weather["weather_id"] = wid
        return weather

    cached = db.get_latest_weather(station_id)
    if cached:
        cached["available"] = True
        cached["stale"] = True
        cached["is_override"] = False
        cached["warning"] = weather.get("error")
        return cached
    return weather


@router.get("/station/{station_id}")
def get_station(station_id: str):
    row = db.get_station_config(station_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Station '{station_id}' not found.")
    return row


@router.patch("/station/{station_id}")
def update_station(station_id: str, patch: StationConfigUpdate):
    """Persist station alert thresholds and metadata to dim_station in Supabase."""
    updates = patch.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No station configuration fields provided.")
    try:
        result = db.update_station_config(station_id, updates)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Station '{station_id}' not found.")
        return result
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.get("/sensors")
def list_sensors(station_id: str = DEFAULT_STATION_ID):
    return db.fetch_sensors(station_id)


@router.patch("/sensors/{sensor_id}")
def calibrate_sensor(sensor_id: str, patch: SensorCalibrationUpdate):
    """Update remote calibration / accuracy parameters in dim_sensor without reflashing ESP32."""
    updates = patch.model_dump(exclude_none=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No calibration fields provided.")
    try:
        result = db.update_sensor_calibration(sensor_id, updates)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Sensor '{sensor_id}' not found.")
        return result
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.get("/actions")
def list_operator_actions(
    station_id: str = DEFAULT_STATION_ID,
    limit: int = Query(default=25, ge=1, le=100),
):
    return db.fetch_operator_actions(station_id, limit=limit)


@router.post("/actions")
def log_operator_action(action: OperatorActionCreate):
    try:
        return db.insert_operator_action(action)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.patch("/actions/{action_id}")
def update_operator_action(action_id: int, patch: OperatorActionStatusUpdate):
    try:
        result = db.update_operator_action_status(action_id, patch.status, patch.operator_note)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Operator action #{action_id} not found.")
        return result
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.get("/events")
def list_notifications(
    station_id: str = DEFAULT_STATION_ID,
    limit: int = Query(default=40, ge=1, le=100),
):
    return db.fetch_notifications(station_id, limit=limit)


@router.patch("/events/{event_id}/read")
def mark_event_read(event_id: int, body: NotificationReadUpdate | None = None):
    is_read = body.is_read if body is not None else True
    try:
        result = db.mark_notification_read(event_id, is_read=is_read)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Notification #{event_id} not found.")
        return result
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.post("/events/read-all")
def mark_all_events_read(station_id: str = DEFAULT_STATION_ID):
    try:
        return db.mark_all_notifications_read(station_id)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.get("/telemetry/history")
def telemetry_history(
    station_id: str = DEFAULT_STATION_ID,
    limit: int = Query(default=48, ge=1, le=2000),
):
    return db.fetch_telemetry_history(station_id, limit=limit)


@router.get("/analytics/history")
def historical_analytics(
    station_id: str = DEFAULT_STATION_ID,
    range_key: str = Query(default="all", alias="range", pattern="^(24h|7d|30d|all)$"),
    season: str | None = Query(default=None, pattern="^(Winter|Spring|Summer|Autumn)$"),
    limit: int = Query(default=2000, ge=1, le=5000),
):
    """Expert historical dam analytics: full archived telemetry + safety/storage/rainfall/seasonal distributions + verdict."""
    return db.fetch_historical_analytics(station_id=station_id, range_key=range_key, limit=limit, season=season)
