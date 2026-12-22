from __future__ import annotations

import json
from typing import Any
import psycopg2
from psycopg2.extras import RealDictCursor

from config import DATABASE_URL, DEFAULT_STATION_ID, REFERENCE_DAM_NAME
from schemas import OperatorActionCreate, TelemetryPayload


def get_db_connection():
    """Establish and return a connection to Supabase PostgreSQL."""
    if not DATABASE_URL:
        return None
    try:
        return psycopg2.connect(DATABASE_URL)
    except Exception as err:
        print(f"[DB] Connection error: {err}")
        return None


def insert_telemetry(
    payload: TelemetryPayload,
    distance: float,
    flow: float,
    rain: int,
    soil: int,
    tds: float,
    edge_score: float,
) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fact_telemetry (
                    station_id, fog_class_id, distance_cm, flow_rate_l_min,
                    rain_raw, soil_raw, tds_voltage, edge_ai_score,
                    overflow_alert, ai_anomaly_alert, valve_opening_pct, synced_to_cloud
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                RETURNING telemetry_id;
                """,
                (
                    payload.station_id,
                    payload.layer2_risk,
                    distance,
                    flow,
                    rain,
                    soil,
                    tds,
                    edge_score,
                    payload.overflow_alert,
                    payload.ai_anomaly_alert,
                    payload.valve_opening_pct,
                ),
            )
            tid = cur.fetchone()[0]
            conn.commit()
            return int(tid)
    except Exception as err:
        print(f"[DB] fact_telemetry insert failed: {err}")
        conn.rollback()
        return None
    finally:
        conn.close()


def insert_forecast(
    telemetry_id: int | None,
    station_id: str,
    dist_model_id: str,
    dist_horizon: list[float],
    flow_horizon: list[float],
    soil_horizon: list[float],
    min_proj: float,
    breach_step: str | None,
) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fact_forecasts (
                    telemetry_id, station_id, distance_model_id, flow_model_id, soil_model_id,
                    horizon_steps, prediction_distance, prediction_flow_rate, prediction_soil_raw,
                    min_projected_clearance_cm, breach_step
                ) VALUES (%s, %s, %s, 'cloud-lgb-flow', 'cloud-xgb-soil', %s, %s, %s, %s, %s, %s)
                RETURNING forecast_id;
                """,
                (
                    telemetry_id,
                    station_id,
                    dist_model_id,
                    len(dist_horizon),
                    json.dumps(dist_horizon),
                    json.dumps(flow_horizon),
                    json.dumps(soil_horizon),
                    min_proj,
                    breach_step,
                ),
            )
            fid = cur.fetchone()[0]
            conn.commit()
            return int(fid)
    except Exception as err:
        print(f"[DB] fact_forecasts insert failed: {err}")
        conn.rollback()
        return None
    finally:
        conn.close()


def insert_weather(station_id: str, weather: dict[str, Any]) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO fact_weather_context (
                    station_id, source, rain_probability_pct, precip_next_6h_mm,
                    temperature_c, humidity_pct, wind_speed_kmh, weather_code
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING weather_id;
                """,
                (
                    station_id,
                    weather["source"],
                    weather["rain_probability_pct"],
                    weather["precip_next_6h_mm"],
                    weather["temperature_c"],
                    weather["humidity_pct"],
                    weather["wind_speed_kmh"],
                    weather["weather_code"],
                ),
            )
            wid = cur.fetchone()[0]
            conn.commit()
            return int(wid)
    except Exception as err:
        print(f"[DB] fact_weather_context insert failed: {err}")
        conn.rollback()
        return None
    finally:
        conn.close()


def get_latest_weather(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any] | None:
    """Return the most recent real weather row from fact_weather_context, if any."""
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM fact_weather_context
                WHERE station_id = %s
                ORDER BY fetched_at DESC
                LIMIT 1;
                """,
                (station_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
    except Exception as err:
        print(f"[DB] get_latest_weather error: {err}")
        return None
    finally:
        conn.close()


def get_latest_dashboard_state(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any]:
    """Read v_dashboard_latest from Supabase, or return structured fallback if DB offline."""
    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM v_dashboard_latest WHERE station_id = %s LIMIT 1;",
                    (station_id,),
                )
                row = cur.fetchone()
                if row:
                    return dict(row)
        except Exception as err:
            print(f"[DB] v_dashboard_latest read error: {err}")
        finally:
            conn.close()

    return {
        "station_id": station_id,
        "station_name": REFERENCE_DAM_NAME,
        "dev_eui": "4422222222222244",
        "critical_clearance_cm": 12.0,
        "warning_clearance_cm": 22.0,
        "fog_class_id": 0,
        "distance_cm": 28.5,
        "flow_rate_l_min": 14.2,
        "rain_raw": 3980,
        "soil_raw": 2210,
        "tds_voltage": 1.12,
        "edge_ai_score": 5.4,
        "overflow_alert": False,
        "valve_opening_pct": 20,
        "distance_model_id": "cloud-xgb-dist",
        "horizon_steps": 24,
        "prediction_distance": [round(28.5 - 0.08 * i, 2) for i in range(1, 25)],
        "prediction_flow_rate": [round(14.2 - 0.05 * i, 2) for i in range(1, 25)],
        "prediction_soil_raw": [round(2210.0 - 2.0 * i, 1) for i in range(1, 25)],
        "db_connected": False,
    }


def fetch_sensors(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"sensors": [], "db_connected": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM dim_sensor WHERE station_id = %s ORDER BY sensor_id;",
                (station_id,),
            )
            return {"sensors": [dict(r) for r in cur.fetchall()], "db_connected": True}
    finally:
        conn.close()


def update_sensor_calibration(sensor_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    conn = get_db_connection()
    if not conn:
        return {"sensor_id": sensor_id, "updated": updates, "persisted": False}
    try:
        set_clause = ", ".join(f"{k} = %s" for k in updates.keys())
        values = list(updates.values()) + [sensor_id]
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"UPDATE dim_sensor SET {set_clause}, last_calibrated_at = NOW(), updated_at = NOW() "
                f"WHERE sensor_id = %s RETURNING *;",
                values,
            )
            row = cur.fetchone()
            if not row:
                return None
            conn.commit()
            return {"sensor": dict(row), "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_operator_action(action: OperatorActionCreate) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"action": action.model_dump(), "persisted": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                INSERT INTO fact_operator_actions (
                    station_id, telemetry_id, forecast_id, sensor_id, weather_id,
                    trigger_source, action_type, commanded_valve_pct, status, operator_note
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'dispatched', %s)
                RETURNING *;
                """,
                (
                    action.station_id,
                    action.telemetry_id,
                    action.forecast_id,
                    action.sensor_id,
                    action.weather_id,
                    action.trigger_source,
                    action.action_type,
                    action.commanded_valve_pct,
                    action.operator_note,
                ),
            )
            row = dict(cur.fetchone())
            conn.commit()
            return {"action": row, "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
