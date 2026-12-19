from __future__ import annotations

from fastapi import APIRouter, HTTPException

from config import BENI_MTIR_LAT, BENI_MTIR_LON, DEFAULT_STATION_ID
import database as db
from schemas import OperatorActionCreate, SensorCalibrationUpdate
from services.weather import fetch_open_meteo

router = APIRouter(tags=["Dashboard & Sensors"])


@router.get("/dashboard/latest")
def dashboard_latest(station_id: str = DEFAULT_STATION_ID):
    state = db.get_latest_dashboard_state(station_id)
    if state.get("rain_probability_pct") is None:
        state["weather"] = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
    return state


@router.get("/weather/refresh")
def refresh_weather(station_id: str = DEFAULT_STATION_ID):
    weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
    if weather.get("available"):
        wid = db.insert_weather(station_id, weather)
        if wid is not None:
            weather["weather_id"] = wid
        return weather

    # Never insert fake weather — return last real cached row if available
    cached = db.get_latest_weather(station_id)
    if cached:
        cached["available"] = True
        cached["stale"] = True
        cached["warning"] = weather.get("error")
        return cached
    return weather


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
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@router.post("/actions")
def log_operator_action(action: OperatorActionCreate):
    try:
        return db.insert_operator_action(action)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))
