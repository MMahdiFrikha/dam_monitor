from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any
from uuid import uuid4
import psycopg2
from psycopg2.extras import RealDictCursor

from config import DATABASE_URL, DEFAULT_STATION_ID, REFERENCE_DAM_NAME
from schemas import OperatorActionCreate, TelemetryPayload

MEDITERRANEAN_SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


def make_event_batch_id(station_id: str = DEFAULT_STATION_ID) -> str:
    """Create a plain degenerate batch token correlating multi-grain facts without fact-to-fact FKs."""
    return f"b-{station_id}-{uuid4().hex[:12]}"


def compute_dim_time_fields(dt: datetime | None = None) -> dict[str, Any]:
    """Derive conformed dim_time attributes (UTC minute grain + Mediterranean wet/dry season)."""
    now_utc = (dt or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(second=0, microsecond=0)
    month = now_utc.month
    return {
        "time_id": int(now_utc.strftime("%Y%m%d%H%M")),
        "full_timestamp": now_utc,
        "date_day": now_utc.date(),
        "year": now_utc.year,
        "month": month,
        "day": now_utc.day,
        "hour": now_utc.hour,
        "season": MEDITERRANEAN_SEASONS[month],
        "is_wet_season": month in (10, 11, 12, 1, 2, 3, 4),
    }


def upsert_dim_time(cur, dt: datetime | None = None) -> int:
    """Idempotently upsert the UTC minute bucket into dim_time and return its conformed time_id."""
    tf = compute_dim_time_fields(dt)
    cur.execute(
        """
        INSERT INTO dim_time (
            time_id, full_timestamp, date_day, year, month, day, hour, season, is_wet_season
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (time_id) DO NOTHING;
        """,
        (
            tf["time_id"],
            tf["full_timestamp"],
            tf["date_day"],
            tf["year"],
            tf["month"],
            tf["day"],
            tf["hour"],
            tf["season"],
            tf["is_wet_season"],
        ),
    )
    return tf["time_id"]

ALLOWED_SENSOR_FIELDS = {
    "cal_scale_m",
    "cal_offset_b",
    "accuracy_tolerance",
    "drift_offset",
    "health_status",
}

ALLOWED_STATION_FIELDS = {
    "station_name",
    "critical_clearance_cm",
    "warning_clearance_cm",
    "edge_anomaly_threshold",
    "heartbeat_sec",
    "auto_valve_on_class2",
}


def get_db_connection():
    """Establish and return a connection to Supabase PostgreSQL."""
    if not DATABASE_URL:
        return None
    try:
        return psycopg2.connect(DATABASE_URL)
    except Exception as err:
        print(f"[DB] Connection error: {err}")
        return None


def _format_telemetry_event(row: dict[str, Any]) -> tuple[str, int, str, str]:
    """Turn a real fact_telemetry row into plain dam-operator notification fields."""
    fog = int(row.get("fog_class_id") or 0)
    dist = float(row.get("distance_cm") or 0.0)
    flow = float(row.get("flow_rate_l_min") or 0.0)
    score = float(row.get("edge_ai_score") or 0.0)
    overflow = bool(row.get("overflow_alert"))

    detail = f"Crest clearance {dist:.1f} cm · Outflow {flow:.1f} L/min · Anomaly index {score:.2f}"
    if fog == 3 or dist < 0:
        if dist < 0:
            msg = "Crest ultrasonic echo signal lost (-1.0 cm) — automatic flood forecast paused for safety."
        elif float(row.get("tds_voltage") or 1.0) <= 0.08:
            msg = "Water quality (TDS) probe disconnected (0.00 V) — automatic flood forecast paused for safety."
        else:
            msg = "Cross-sensor physics mismatch isolated (Open-Set OOD) — automatic flood forecast paused until verified."
        return (
            "maintenance",
            1,
            msg,
            detail,
        )
    if fog == 2 or overflow:
        return (
            "alert",
            2,
            f"Critical reservoir surge recorded ({dist:.1f} cm clearance) — spillway release review required.",
            detail,
        )
    if fog == 1:
        return (
            "telemetry",
            1,
            f"Watch condition recorded — crest clearance at {dist:.1f} cm with elevated basin inflow.",
            detail,
        )
    return (
        "telemetry",
        0,
        f"Station telemetry recorded — crest clearance steady at {dist:.1f} cm (normal operation).",
        detail,
    )


def ensure_schema() -> bool:
    """Idempotently ensure textbook BI Constellation Schema (dim_time, SCD2 dim_sensor,
    zero fact-to-fact FKs, event_batch_id, and upgraded views) exist on Supabase."""
    conn = get_db_connection()
    if not conn:
        return False
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # 1. Conformed dim_time dimension with Mediterranean season index
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS dim_time (
                    time_id         BIGINT PRIMARY KEY,
                    full_timestamp  TIMESTAMPTZ UNIQUE NOT NULL,
                    date_day        DATE NOT NULL,
                    year            SMALLINT NOT NULL,
                    month           SMALLINT NOT NULL CHECK (month BETWEEN 1 AND 12),
                    day             SMALLINT NOT NULL CHECK (day BETWEEN 1 AND 31),
                    hour            SMALLINT NOT NULL CHECK (hour BETWEEN 0 AND 23),
                    season          TEXT NOT NULL CHECK (season IN ('Winter', 'Spring', 'Summer', 'Autumn')),
                    is_wet_season   BOOLEAN NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_dim_time_season_month_year
                    ON dim_time (season, month, year);
                """
            )

            # 2. SCD Type 2 columns & surrogate PK migration on dim_sensor (non-destructive)
            cur.execute(
                """
                ALTER TABLE dim_sensor ADD COLUMN IF NOT EXISTS sensor_sk  BIGSERIAL;
                ALTER TABLE dim_sensor ADD COLUMN IF NOT EXISTS valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW();
                ALTER TABLE dim_sensor ADD COLUMN IF NOT EXISTS valid_to   TIMESTAMPTZ;
                ALTER TABLE dim_sensor ADD COLUMN IF NOT EXISTS is_current BOOLEAN NOT NULL DEFAULT TRUE;
                UPDATE dim_sensor
                SET valid_from = LEAST(valid_from, '2020-01-01 00:00:00+00'::TIMESTAMPTZ)
                WHERE valid_to IS NULL AND is_current = TRUE;
                """
            )
            cur.execute(
                """
                DO $$
                DECLARE r RECORD;
                BEGIN
                    FOR r IN (
                        SELECT conname
                        FROM pg_constraint
                        WHERE conrelid = 'fact_operator_actions'::regclass
                          AND contype = 'f'
                          AND confrelid = 'dim_sensor'::regclass
                    ) LOOP
                        EXECUTE format('ALTER TABLE fact_operator_actions DROP CONSTRAINT IF EXISTS %I', r.conname);
                    END LOOP;

                    IF EXISTS (
                        SELECT 1
                        FROM pg_index i
                        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
                        WHERE i.indrelid = 'dim_sensor'::regclass
                          AND i.indisprimary
                          AND a.attname = 'sensor_id'
                    ) THEN
                        ALTER TABLE dim_sensor DROP CONSTRAINT IF EXISTS dim_sensor_pkey;
                        ALTER TABLE dim_sensor ADD PRIMARY KEY (sensor_sk);
                    END IF;
                END;
                $$;
                """
            )
            cur.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS uq_dim_sensor_current_id
                    ON dim_sensor (sensor_id) WHERE is_current = TRUE;
                CREATE INDEX IF NOT EXISTS idx_dim_sensor_scd2_lookup
                    ON dim_sensor (station_id, sensor_type, valid_from, valid_to);
                """
            )

            # 3. Fact notifications (no fact-to-fact FKs)
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS fact_notifications (
                    event_id        BIGSERIAL PRIMARY KEY,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    station_id      TEXT NOT NULL REFERENCES dim_station(station_id) ON DELETE CASCADE,
                    time_id         BIGINT REFERENCES dim_time(time_id),
                    event_batch_id  TEXT,
                    fog_class_id    SMALLINT NOT NULL DEFAULT 0 REFERENCES dim_risk_class(fog_class_id),
                    category        TEXT NOT NULL DEFAULT 'telemetry'
                                    CHECK (category IN ('telemetry', 'alert', 'maintenance', 'action', 'config')),
                    severity        SMALLINT NOT NULL DEFAULT 0 CHECK (severity IN (0, 1, 2)),
                    message         TEXT NOT NULL,
                    detail          TEXT NOT NULL DEFAULT '',
                    is_read         BOOLEAN NOT NULL DEFAULT FALSE,
                    read_at         TIMESTAMPTZ
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_fact_notifications_station_time
                    ON fact_notifications (station_id, created_at DESC);
                """
            )

            # 4. Add conformed time_id & degenerate event_batch_id across all 5 fact tables
            for tbl in (
                "fact_telemetry",
                "fact_forecasts",
                "fact_weather_context",
                "fact_operator_actions",
                "fact_notifications",
            ):
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS time_id BIGINT REFERENCES dim_time(time_id);")
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS event_batch_id TEXT;")

            cur.execute(
                """
                ALTER TABLE fact_forecasts
                    ADD COLUMN IF NOT EXISTS step_interval_sec INTEGER NOT NULL DEFAULT 3600;
                """
            )

            # 5. Drop any legacy fact-to-fact foreign keys safely
            cur.execute(
                """
                DO $$
                DECLARE r RECORD;
                BEGIN
                    FOR r IN (
                        SELECT c.conname, c.conrelid::regclass AS src_tbl
                        FROM pg_constraint c
                        JOIN pg_class src ON src.oid = c.conrelid
                        JOIN pg_class dst ON dst.oid = c.confrelid
                        WHERE c.contype = 'f'
                          AND src.relname LIKE 'fact_%'
                          AND dst.relname LIKE 'fact_%'
                    ) LOOP
                        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT IF EXISTS %I', r.src_tbl, r.conname);
                    END LOOP;
                END;
                $$;
                """
            )
            conn.commit()

            # Upgrade v_dashboard_latest safely in its own commit block (append new columns at the end only!)
            try:
                cur.execute(
                    """
                    CREATE OR REPLACE VIEW v_dashboard_latest AS
                    SELECT
                        s.station_id,
                        s.station_name,
                        s.dev_eui,
                        s.critical_clearance_cm,
                        s.warning_clearance_cm,
                        t.telemetry_id,
                        t.recorded_at,
                        t.fog_class_id,
                        t.distance_cm,
                        t.flow_rate_l_min,
                        t.rain_raw,
                        t.soil_raw,
                        t.tds_voltage,
                        t.edge_ai_score,
                        t.overflow_alert,
                        t.valve_opening_pct,
                        f.forecast_id,
                        f.distance_model_id,
                        f.prediction_distance,
                        f.prediction_flow_rate,
                        f.prediction_soil_raw,
                        f.min_projected_clearance_cm,
                        f.breach_step,
                        w.weather_id,
                        w.rain_probability_pct,
                        w.precip_next_6h_mm,
                        w.temperature_c,
                        w.humidity_pct,
                        s.edge_anomaly_threshold,
                        s.heartbeat_sec,
                        s.auto_valve_on_class2,
                        t.ai_anomaly_alert,
                        COALESCE(f.step_interval_sec, 3600) AS forecast_step_interval_sec,
                        t.time_id,
                        dt.season,
                        dt.is_wet_season,
                        t.event_batch_id
                    FROM dim_station s
                    LEFT JOIN LATERAL (
                        SELECT * FROM fact_telemetry ft
                        WHERE ft.station_id = s.station_id
                        ORDER BY ft.recorded_at DESC
                        LIMIT 1
                    ) t ON TRUE
                    LEFT JOIN dim_time dt ON dt.time_id = t.time_id
                    LEFT JOIN LATERAL (
                        SELECT * FROM fact_forecasts ff
                        WHERE ff.station_id = s.station_id
                        ORDER BY ff.generated_at DESC
                        LIMIT 1
                    ) f ON TRUE
                    LEFT JOIN LATERAL (
                        SELECT * FROM fact_weather_context fw
                        WHERE fw.station_id = s.station_id
                        ORDER BY fw.fetched_at DESC
                        LIMIT 1
                    ) w ON TRUE;
                    """
                )
                conn.commit()
            except Exception as view_err:
                print(f"[DB] v_dashboard_latest upgrade skipped: {view_err}")
                conn.rollback()

            # Upgrade v_calibrated_telemetry (point-in-time SCD2 calibration + dim_time; append new cols at end)
            try:
                cur.execute(
                    """
                    CREATE OR REPLACE VIEW v_calibrated_telemetry AS
                    SELECT
                        t.telemetry_id,
                        t.recorded_at,
                        t.station_id,
                        t.fog_class_id,
                        r.code AS fog_class_code,
                        ROUND((t.distance_cm * COALESCE(su.cal_scale_m, 1.0) / 2.0 + COALESCE(su.cal_offset_b, 0.0) - COALESCE(su.drift_offset, 0.0))::numeric, 2) AS calibrated_distance_cm,
                        ROUND((t.flow_rate_l_min * COALESCE(sf.cal_scale_m, 1.0) + COALESCE(sf.cal_offset_b, 0.0) - COALESCE(sf.drift_offset, 0.0))::numeric, 2) AS calibrated_flow_l_min,
                        t.rain_raw,
                        t.soil_raw,
                        ROUND((t.tds_voltage * COALESCE(st.cal_scale_m, 1.0) + COALESCE(st.cal_offset_b, 0.0) - COALESCE(st.drift_offset, 0.0))::numeric, 3) AS calibrated_tds_v,
                        t.edge_ai_score,
                        t.overflow_alert,
                        t.ai_anomaly_alert,
                        t.valve_opening_pct,
                        t.time_id,
                        dt.season,
                        dt.year,
                        dt.month,
                        dt.is_wet_season,
                        t.event_batch_id
                    FROM fact_telemetry t
                    JOIN dim_risk_class r ON r.fog_class_id = t.fog_class_id
                    LEFT JOIN dim_time dt ON dt.time_id = t.time_id
                    LEFT JOIN LATERAL (
                        SELECT cal_scale_m, cal_offset_b, drift_offset FROM dim_sensor s
                        WHERE s.station_id = t.station_id AND s.sensor_type = 'ultrasonic'
                          AND t.recorded_at >= s.valid_from
                          AND t.recorded_at < COALESCE(s.valid_to, 'infinity'::timestamptz)
                        ORDER BY s.valid_from DESC LIMIT 1
                    ) su ON TRUE
                    LEFT JOIN LATERAL (
                        SELECT cal_scale_m, cal_offset_b, drift_offset FROM dim_sensor s
                        WHERE s.station_id = t.station_id AND s.sensor_type = 'flow'
                          AND t.recorded_at >= s.valid_from
                          AND t.recorded_at < COALESCE(s.valid_to, 'infinity'::timestamptz)
                        ORDER BY s.valid_from DESC LIMIT 1
                    ) sf ON TRUE
                    LEFT JOIN LATERAL (
                        SELECT cal_scale_m, cal_offset_b, drift_offset FROM dim_sensor s
                        WHERE s.station_id = t.station_id AND s.sensor_type = 'tds'
                          AND t.recorded_at >= s.valid_from
                          AND t.recorded_at < COALESCE(s.valid_to, 'infinity'::timestamptz)
                        ORDER BY s.valid_from DESC LIMIT 1
                    ) st ON TRUE;
                    """
                )
                conn.commit()
            except Exception as cal_view_err:
                print(f"[DB] v_calibrated_telemetry upgrade skipped: {cal_view_err}")
                conn.rollback()

            # Seed initial real notification rows from existing fact_telemetry ONLY when table is empty
            cur.execute("SELECT COUNT(*) AS cnt FROM fact_notifications;")
            cnt = int(cur.fetchone()["cnt"])
            if cnt == 0:
                cur.execute(
                    """
                    SELECT telemetry_id, recorded_at, time_id, event_batch_id, station_id, fog_class_id,
                           distance_cm, flow_rate_l_min, edge_ai_score, overflow_alert
                    FROM fact_telemetry
                    ORDER BY recorded_at DESC
                    LIMIT 6;
                    """
                )
                recent_rows = cur.fetchall()
                for idx, row in enumerate(recent_rows):
                    cat, sev, msg, detail = _format_telemetry_event(dict(row))
                    is_read = idx >= 2
                    tid_time = row.get("time_id") or upsert_dim_time(cur, row.get("recorded_at"))
                    cur.execute(
                        """
                        INSERT INTO fact_notifications (
                            created_at, station_id, time_id, event_batch_id, fog_class_id,
                            category, severity, message, detail, is_read, read_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN NOW() ELSE NULL END);
                        """,
                        (
                            row["recorded_at"],
                            row["station_id"],
                            tid_time,
                            row.get("event_batch_id"),
                            int(row["fog_class_id"]),
                            cat,
                            sev,
                            msg,
                            detail,
                            is_read,
                            is_read,
                        ),
                    )
        conn.commit()
        print("[DB] Constellation Schema verified (dim_time + SCD2 dim_sensor + zero fact-to-fact FKs).")
        return True
    except Exception as err:
        print(f"[DB] ensure_schema error: {err}")
        conn.rollback()
        return False
    finally:
        conn.close()


def insert_telemetry(
    payload: TelemetryPayload,
    distance: float,
    flow: float,
    rain: int,
    soil: int,
    tds: float,
    edge_score: float,
    event_batch_id: str | None = None,
) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            time_id = upsert_dim_time(cur)
            batch_id = event_batch_id or make_event_batch_id(payload.station_id)
            cur.execute(
                """
                INSERT INTO fact_telemetry (
                    station_id, time_id, event_batch_id, fog_class_id, distance_cm, flow_rate_l_min,
                    rain_raw, soil_raw, tds_voltage, edge_ai_score,
                    overflow_alert, ai_anomaly_alert, valve_opening_pct, synced_to_cloud
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                RETURNING telemetry_id;
                """,
                (
                    payload.station_id,
                    time_id,
                    batch_id,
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
    station_id: str,
    dist_model_id: str,
    dist_horizon: list[float],
    flow_horizon: list[float],
    soil_horizon: list[float],
    min_proj: float,
    breach_step: str | None,
    step_interval_sec: int = 3600,
    event_batch_id: str | None = None,
) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            time_id = upsert_dim_time(cur)
            batch_id = event_batch_id or make_event_batch_id(station_id)
            cur.execute(
                """
                INSERT INTO fact_forecasts (
                    station_id, time_id, event_batch_id, distance_model_id, flow_model_id, soil_model_id,
                    horizon_steps, prediction_distance, prediction_flow_rate, prediction_soil_raw,
                    min_projected_clearance_cm, breach_step, step_interval_sec
                ) VALUES (%s, %s, %s, %s, 'cloud-lgb-flow', 'cloud-xgb-soil', %s, %s, %s, %s, %s, %s, %s)
                RETURNING forecast_id;
                """,
                (
                    station_id,
                    time_id,
                    batch_id,
                    dist_model_id,
                    len(dist_horizon),
                    json.dumps(dist_horizon),
                    json.dumps(flow_horizon),
                    json.dumps(soil_horizon),
                    min_proj,
                    breach_step,
                    int(step_interval_sec),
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


def insert_weather(
    station_id: str,
    weather: dict[str, Any],
    event_batch_id: str | None = None,
) -> int | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor() as cur:
            time_id = upsert_dim_time(cur)
            batch_id = event_batch_id or make_event_batch_id(station_id)
            cur.execute(
                """
                INSERT INTO fact_weather_context (
                    station_id, time_id, event_batch_id, source, rain_probability_pct, precip_next_6h_mm,
                    temperature_c, humidity_pct, wind_speed_kmh, weather_code
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING weather_id;
                """,
                (
                    station_id,
                    time_id,
                    batch_id,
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


def insert_notification(
    station_id: str,
    fog_class_id: int,
    category: str,
    severity: int,
    message: str,
    detail: str = "",
    event_batch_id: str | None = None,
    is_read: bool = False,
) -> dict[str, Any] | None:
    conn = get_db_connection()
    if not conn:
        return None
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            time_id = upsert_dim_time(cur)
            batch_id = event_batch_id or make_event_batch_id(station_id)
            cur.execute(
                """
                INSERT INTO fact_notifications (
                    station_id, time_id, event_batch_id, fog_class_id,
                    category, severity, message, detail, is_read,
                    read_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN NOW() ELSE NULL END)
                RETURNING *;
                """,
                (
                    station_id,
                    time_id,
                    batch_id,
                    int(fog_class_id),
                    category,
                    int(severity),
                    message,
                    detail,
                    is_read,
                    is_read,
                ),
            )
            row = dict(cur.fetchone())
            conn.commit()
            return row
    except Exception as err:
        print(f"[DB] fact_notifications insert failed: {err}")
        conn.rollback()
        return None
    finally:
        conn.close()


def fetch_notifications(station_id: str = DEFAULT_STATION_ID, limit: int = 40) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"events": [], "unread_count": 0, "db_connected": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM fact_notifications
                WHERE station_id = %s
                ORDER BY created_at DESC, event_id DESC
                LIMIT %s;
                """,
                (station_id, limit),
            )
            rows = [dict(r) for r in cur.fetchall()]
            cur.execute(
                """
                SELECT COUNT(*) AS cnt FROM fact_notifications
                WHERE station_id = %s AND is_read = FALSE;
                """,
                (station_id,),
            )
            unread = int(cur.fetchone()["cnt"])
            return {"events": rows, "unread_count": unread, "db_connected": True}
    except Exception as err:
        print(f"[DB] fetch_notifications error: {err}")
        return {"events": [], "unread_count": 0, "db_connected": False}
    finally:
        conn.close()


def mark_notification_read(event_id: int, is_read: bool = True) -> dict[str, Any] | None:
    conn = get_db_connection()
    if not conn:
        return {"event_id": event_id, "is_read": is_read, "persisted": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                UPDATE fact_notifications
                SET is_read = %s,
                    read_at = CASE WHEN %s THEN NOW() ELSE NULL END
                WHERE event_id = %s
                RETURNING *;
                """,
                (is_read, is_read, event_id),
            )
            row = cur.fetchone()
            if not row:
                return None
            conn.commit()
            return {"event": dict(row), "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_all_notifications_read(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"updated_count": 0, "persisted": False}
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE fact_notifications
                SET is_read = TRUE, read_at = NOW()
                WHERE station_id = %s AND is_read = FALSE;
                """,
                (station_id,),
            )
            updated = cur.rowcount
            conn.commit()
            return {"updated_count": int(updated), "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_latest_dashboard_state(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any]:
    """Read v_dashboard_latest + latest operator valve command from Supabase, or fallback if offline."""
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
                    data = dict(row)
                    # Attach latest dispatched sluice gate command so UI preserves operator target across reloads
                    cur.execute(
                        """
                        SELECT action_id, commanded_valve_pct, status, created_at
                        FROM fact_operator_actions
                        WHERE station_id = %s
                          AND commanded_valve_pct IS NOT NULL
                          AND status IN ('dispatched', 'completed')
                        ORDER BY created_at DESC
                        LIMIT 1;
                        """,
                        (station_id,),
                    )
                    act = cur.fetchone()
                    if act:
                        data["latest_commanded_valve_pct"] = int(act["commanded_valve_pct"])
                        data["latest_commanded_at"] = act["created_at"]
                        if data.get("recorded_at") is None or act["created_at"] >= data["recorded_at"]:
                            data["valve_opening_pct"] = int(act["commanded_valve_pct"])
                    data["db_connected"] = True
                    return data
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
        "edge_anomaly_threshold": 0.65,
        "heartbeat_sec": 30,
        "auto_valve_on_class2": True,
        "fog_class_id": 0,
        "distance_cm": 28.5,
        "flow_rate_l_min": 14.2,
        "rain_raw": 3980,
        "soil_raw": 2210,
        "tds_voltage": 1.12,
        "edge_ai_score": 0.14,
        "overflow_alert": False,
        "ai_anomaly_alert": False,
        "valve_opening_pct": 20,
        "distance_model_id": "cloud-xgb-dist",
        "horizon_steps": 24,
        "prediction_distance": [round(28.5 - 0.08 * i, 2) for i in range(1, 25)],
        "prediction_flow_rate": [round(14.2 - 0.05 * i, 2) for i in range(1, 25)],
        "prediction_soil_raw": [round(2210.0 - 2.0 * i, 1) for i in range(1, 25)],
        "db_connected": False,
    }


def get_station_config(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any] | None:
    conn = get_db_connection()
    if not conn:
        return {
            "station_id": station_id,
            "station_name": REFERENCE_DAM_NAME,
            "dev_eui": "4422222222222244",
            "critical_clearance_cm": 12.0,
            "warning_clearance_cm": 22.0,
            "edge_anomaly_threshold": 0.65,
            "heartbeat_sec": 30,
            "auto_valve_on_class2": True,
            "db_connected": False,
        }
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM dim_station WHERE station_id = %s LIMIT 1;", (station_id,))
            row = cur.fetchone()
            if not row:
                return None
            out = dict(row)
            out["db_connected"] = True
            return out
    finally:
        conn.close()


def update_station_config(station_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    safe_updates = {k: v for k, v in updates.items() if k in ALLOWED_STATION_FIELDS}
    if not safe_updates:
        raise ValueError("No valid station configuration fields provided.")

    conn = get_db_connection()
    if not conn:
        return {"station": {"station_id": station_id, **safe_updates}, "persisted": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT critical_clearance_cm, warning_clearance_cm FROM dim_station WHERE station_id = %s;",
                (station_id,),
            )
            existing = cur.fetchone()
            if not existing:
                return None

            new_crit = float(safe_updates.get("critical_clearance_cm", existing["critical_clearance_cm"]))
            new_warn = float(safe_updates.get("warning_clearance_cm", existing["warning_clearance_cm"]))
            if new_crit >= new_warn:
                raise ValueError("Critical clearance must be lower than Watch clearance.")

            set_clause = ", ".join(f"{k} = %s" for k in safe_updates.keys())
            values = list(safe_updates.values()) + [station_id]
            cur.execute(
                f"UPDATE dim_station SET {set_clause}, updated_at = NOW() WHERE station_id = %s RETURNING *;",
                values,
            )
            row = dict(cur.fetchone())

            # Log configuration change as a real station notification (with conformed time_id & batch token)
            time_id = upsert_dim_time(cur)
            cur.execute(
                """
                INSERT INTO fact_notifications (
                    station_id, time_id, event_batch_id, fog_class_id, category, severity, message, detail, is_read, read_at
                ) VALUES (%s, %s, %s, 0, 'config', 0, %s, %s, TRUE, NOW());
                """,
                (
                    station_id,
                    time_id,
                    make_event_batch_id(station_id),
                    f"Station alert limits updated (Critical {row['critical_clearance_cm']} cm · Watch {row['warning_clearance_cm']} cm).",
                    f"Station '{row['station_name']}' · Sensitivity {row['edge_anomaly_threshold']} · Interval {row['heartbeat_sec']}s",
                ),
            )
            conn.commit()
            return {"station": row, "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fetch_sensors(station_id: str = DEFAULT_STATION_ID) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"sensors": [], "db_connected": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM dim_sensor
                WHERE station_id = %s AND COALESCE(is_current, TRUE) = TRUE
                ORDER BY sensor_id;
                """,
                (station_id,),
            )
            return {"sensors": [dict(r) for r in cur.fetchall()], "db_connected": True}
    finally:
        conn.close()


def update_sensor_calibration(sensor_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    """SCD Type 2 calibration update: close active dim_sensor row (valid_to = NOW(), is_current = FALSE)
    and insert a new versioned row (valid_from = NOW(), is_current = TRUE) so historical telemetry never rewrites."""
    safe_updates = {k: v for k, v in updates.items() if k in ALLOWED_SENSOR_FIELDS}
    if not safe_updates:
        raise ValueError("No valid calibration fields provided.")

    conn = get_db_connection()
    if not conn:
        return {"sensor_id": sensor_id, "updated": safe_updates, "scd2_versioned": True, "persisted": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                UPDATE dim_sensor
                SET valid_to = NOW(), is_current = FALSE, updated_at = NOW()
                WHERE sensor_id = %s AND COALESCE(is_current, TRUE) = TRUE
                RETURNING *;
                """,
                (sensor_id,),
            )
            old_row = cur.fetchone()
            if not old_row:
                return None
            new_data = dict(old_row)
            new_data.update(safe_updates)
            cur.execute(
                """
                INSERT INTO dim_sensor (
                    sensor_id, station_id, sensor_type, hardware_model, gpio_pin,
                    supply_voltage_v, uses_voltage_divider, range_min, range_max, unit,
                    sensitivity_desc, resolution_value, resolution_desc,
                    linearity_err_pct, cal_scale_m, cal_offset_b, accuracy_tolerance,
                    precision_stddev, repeatability_err, drift_rate_per_month, drift_offset,
                    last_calibrated_at, health_status, updated_at, valid_from, valid_to, is_current
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    NOW(), %s, NOW(), NOW(), NULL, TRUE
                )
                RETURNING *;
                """,
                (
                    new_data["sensor_id"], new_data["station_id"], new_data["sensor_type"],
                    new_data["hardware_model"], new_data["gpio_pin"], new_data["supply_voltage_v"],
                    new_data["uses_voltage_divider"], new_data["range_min"], new_data["range_max"],
                    new_data["unit"], new_data["sensitivity_desc"], new_data["resolution_value"],
                    new_data["resolution_desc"], new_data["linearity_err_pct"], new_data["cal_scale_m"],
                    new_data["cal_offset_b"], new_data["accuracy_tolerance"], new_data["precision_stddev"],
                    new_data["repeatability_err"], new_data["drift_rate_per_month"], new_data["drift_offset"],
                    new_data["health_status"],
                ),
            )
            sensor_row = dict(cur.fetchone())
            time_id = upsert_dim_time(cur)
            cur.execute(
                """
                INSERT INTO fact_notifications (
                    station_id, time_id, event_batch_id, fog_class_id, category, severity, message, detail, is_read, read_at
                ) VALUES (%s, %s, %s, 0, 'config', 0, %s, %s, TRUE, NOW());
                """,
                (
                    sensor_row["station_id"],
                    time_id,
                    make_event_batch_id(sensor_row["station_id"]),
                    f"SCD2 instrument calibration saved for {sensor_row['hardware_model']} ({sensor_row['sensor_type']}).",
                    f"Scale {sensor_row['cal_scale_m']} · Offset {sensor_row['cal_offset_b']} · Drift {sensor_row['drift_offset']}",
                ),
            )
            conn.commit()
            return {"sensor": sensor_row, "scd2_versioned": True, "persisted": True}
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
            time_id = upsert_dim_time(cur)
            batch_id = action.event_batch_id or make_event_batch_id(action.station_id)
            cur.execute(
                """
                INSERT INTO fact_operator_actions (
                    station_id, time_id, event_batch_id, sensor_id,
                    trigger_source, action_type, commanded_valve_pct, status, operator_note
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'dispatched', %s)
                RETURNING *;
                """,
                (
                    action.station_id,
                    time_id,
                    batch_id,
                    action.sensor_id,
                    action.trigger_source,
                    action.action_type,
                    action.commanded_valve_pct,
                    action.operator_note,
                ),
            )
            row = dict(cur.fetchone())

            if action.commanded_valve_pct is not None:
                msg = f"Advisory sluice gate action logged — target opening {action.commanded_valve_pct}%."
                sev = 1 if action.commanded_valve_pct >= 65 else 0
            else:
                msg = f"Operator action recorded: {action.action_type.replace('_', ' ').title()}."
                sev = 0
            detail = action.operator_note or f"Action #{row['action_id']} · Batch {batch_id} · Trigger: {action.trigger_source}"

            cur.execute(
                """
                INSERT INTO fact_notifications (
                    station_id, time_id, event_batch_id, fog_class_id,
                    category, severity, message, detail, is_read
                ) VALUES (%s, %s, %s, 0, 'action', %s, %s, %s, FALSE);
                """,
                (
                    action.station_id,
                    time_id,
                    batch_id,
                    sev,
                    msg,
                    detail,
                ),
            )
            conn.commit()
            return {"action": row, "event_batch_id": batch_id, "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fetch_operator_actions(station_id: str = DEFAULT_STATION_ID, limit: int = 25) -> dict[str, Any]:
    conn = get_db_connection()
    if not conn:
        return {"actions": [], "db_connected": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM fact_operator_actions
                WHERE station_id = %s
                ORDER BY created_at DESC, action_id DESC
                LIMIT %s;
                """,
                (station_id, limit),
            )
            return {"actions": [dict(r) for r in cur.fetchall()], "db_connected": True}
    finally:
        conn.close()


def update_operator_action_status(
    action_id: int,
    status: str,
    operator_note: str | None = None,
) -> dict[str, Any] | None:
    conn = get_db_connection()
    if not conn:
        return {"action_id": action_id, "status": status, "persisted": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if operator_note is not None:
                cur.execute(
                    """
                    UPDATE fact_operator_actions
                    SET status = %s, operator_note = %s
                    WHERE action_id = %s
                    RETURNING *;
                    """,
                    (status, operator_note, action_id),
                )
            else:
                cur.execute(
                    """
                    UPDATE fact_operator_actions
                    SET status = %s
                    WHERE action_id = %s
                    RETURNING *;
                    """,
                    (status, action_id),
                )
            row = cur.fetchone()
            if not row:
                return None
            conn.commit()
            return {"action": dict(row), "persisted": True}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fetch_telemetry_history(station_id: str = DEFAULT_STATION_ID, limit: int = 48) -> dict[str, Any]:
    """Return recent real historical rows from fact_telemetry in chronological order for archive replay."""
    conn = get_db_connection()
    if not conn:
        return {"records": [], "count": 0, "db_connected": False}
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT * FROM (
                    SELECT telemetry_id, recorded_at, station_id, fog_class_id,
                           distance_cm, flow_rate_l_min, rain_raw, soil_raw,
                           tds_voltage, edge_ai_score, overflow_alert,
                           ai_anomaly_alert, valve_opening_pct
                    FROM fact_telemetry
                    WHERE station_id = %s
                    ORDER BY recorded_at DESC
                    LIMIT %s
                ) sub
                ORDER BY recorded_at ASC;
                """,
                (station_id, limit),
            )
            rows = [dict(r) for r in cur.fetchall()]
            return {"records": rows, "count": len(rows), "db_connected": True}
    finally:
        conn.close()


def _soil_pct_calibrated(raw: float) -> float:
    return round(max(0.0, min(100.0, ((4050.0 - raw) / (4050.0 - 2250.0)) * 100.0)), 1)


def fetch_historical_analytics(
    station_id: str = DEFAULT_STATION_ID,
    range_key: str = "all",
    limit: int = 2000,
    season: str | None = None,
) -> dict[str, Any]:
    """Return full historical telemetry records + expert civil-engineering summary & pie distributions,
    supporting textbook dim_time seasonal slicing (Winter/Spring/Summer/Autumn)."""
    empty_payload: dict[str, Any] = {
        "station_id": station_id,
        "range": range_key,
        "season_filter": season,
        "db_connected": False,
        "total_records": 0,
        "all_records_total": 0,
        "first_recorded_at": None,
        "last_recorded_at": None,
        "span_hours": 0.0,
        "actions_count": 0,
        "alerts_count": 0,
        "clean_rate_pct": 100.0,
        "class_distribution": [],
        "storage_distribution": [],
        "rainfall_distribution": [],
        "seasonal_distribution": [],
        "metrics_summary": {},
        "expert_verdict": {
            "status": "OPTIMAL",
            "headline": "Awaiting archived station telemetry.",
            "findings": [],
            "recommendations": [],
        },
        "records": [],
    }
    conn = get_db_connection()
    if not conn:
        return empty_payload

    interval_map = {
        "24h": "24 hours",
        "7d": "7 days",
        "30d": "30 days",
    }
    interval_sql = interval_map.get(range_key)

    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM fact_telemetry WHERE station_id = %s;", (station_id,))
            all_total = int(cur.fetchone()["cnt"])

            cur.execute("SELECT COUNT(*) AS cnt FROM fact_operator_actions WHERE station_id = %s;", (station_id,))
            actions_count = int(cur.fetchone()["cnt"])

            cur.execute(
                "SELECT COUNT(*) AS cnt FROM fact_notifications WHERE station_id = %s AND severity >= 1;",
                (station_id,),
            )
            alerts_count = int(cur.fetchone()["cnt"])

            where_parts = ["ft.station_id = %s"]
            params: list[Any] = [station_id]
            if interval_sql:
                where_parts.append(f"ft.recorded_at >= NOW() - INTERVAL '{interval_sql}'")
            if season in ("Winter", "Spring", "Summer", "Autumn"):
                where_parts.append("dt.season = %s")
                params.append(season)
            params.append(limit)
            where_sql = " AND ".join(where_parts)

            cur.execute(
                f"""
                SELECT * FROM (
                    SELECT ft.telemetry_id, ft.recorded_at, ft.station_id, ft.fog_class_id,
                           ft.distance_cm, ft.flow_rate_l_min, ft.rain_raw, ft.soil_raw,
                           ft.tds_voltage, ft.edge_ai_score, ft.overflow_alert,
                           ft.ai_anomaly_alert, ft.valve_opening_pct,
                           ft.time_id, ft.event_batch_id, dt.season, dt.is_wet_season
                    FROM fact_telemetry ft
                    LEFT JOIN dim_time dt ON dt.time_id = ft.time_id
                    WHERE {where_sql}
                    ORDER BY ft.recorded_at DESC
                    LIMIT %s
                ) sub
                ORDER BY recorded_at ASC;
                """,
                tuple(params),
            )
            rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    total = len(rows)
    if total == 0:
        empty_payload["db_connected"] = True
        empty_payload["all_records_total"] = all_total
        empty_payload["actions_count"] = actions_count
        empty_payload["alerts_count"] = alerts_count
        return empty_payload

    first_dt = rows[0]["recorded_at"]
    last_dt = rows[-1]["recorded_at"]
    span_hours = round(max(0.0, (last_dt - first_dt).total_seconds() / 3600.0), 2) if (first_dt and last_dt) else 0.0

    class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    storage_counts = {"drought": 0, "conservation": 0, "optimal": 0, "flood": 0}
    rain_counts = {"dry": 0, "light": 0, "heavy": 0, "torrential": 0}
    season_counts = {"Winter": 0, "Spring": 0, "Summer": 0, "Autumn": 0}

    valid_dists: list[float] = []
    valid_fills: list[float] = []
    flows: list[float] = []
    soils_pct: list[float] = []
    tds_vals: list[float] = []
    ai_scores: list[float] = []
    critical_breaches = 0
    watch_zone = 0
    potable_tds = 0
    anomaly_flags = 0

    enriched_records: list[dict[str, Any]] = []
    for r in rows:
        fc = int(r.get("fog_class_id") or 0)
        class_counts[fc] = class_counts.get(fc, 0) + 1
        dist = float(r.get("distance_cm") if r.get("distance_cm") is not None else -1.0)
        flow = float(r.get("flow_rate_l_min") or 0.0)
        rain = int(r.get("rain_raw") or 0)
        soil = int(r.get("soil_raw") if r.get("soil_raw") is not None else 4050)
        tds = float(r.get("tds_voltage") or 0.0)
        ai = float(r.get("edge_ai_score") or 0.0)
        soil_pct = _soil_pct_calibrated(soil)

        flows.append(flow)
        soils_pct.append(soil_pct)
        if tds > 0.05:
            tds_vals.append(tds)
            if tds < 1.8:
                potable_tds += 1
        ai_scores.append(ai)
        if r.get("ai_anomaly_alert"):
            anomaly_flags += 1

        if rain < 200:
            rain_counts["dry"] += 1
        elif rain < 1100:
            rain_counts["light"] += 1
        elif rain < 2200:
            rain_counts["heavy"] += 1
        else:
            rain_counts["torrential"] += 1

        fill_pct: float | None = None
        vol_mm3: float | None = None
        if dist >= 0:
            valid_dists.append(dist)
            fill_pct = round(max(0.0, min(100.0, ((40.0 - dist) / 40.0) * 100.0)), 1)
            vol_mm3 = round((fill_pct / 100.0) * 73.0, 2)
            valid_fills.append(fill_pct)
            if dist <= 12.0:
                critical_breaches += 1
            elif dist <= 22.0:
                watch_zone += 1

            if fill_pct < 40.0:
                storage_counts["drought"] += 1
            elif fill_pct < 65.0:
                storage_counts["conservation"] += 1
            elif fill_pct < 80.0:
                storage_counts["optimal"] += 1
            else:
                storage_counts["flood"] += 1

        rec_season = r.get("season")
        if not rec_season and hasattr(r.get("recorded_at"), "month"):
            rec_season = MEDITERRANEAN_SEASONS.get(r["recorded_at"].month, "Winter")
        if rec_season in season_counts:
            season_counts[rec_season] += 1

        enriched_records.append({
            "telemetry_id": int(r["telemetry_id"]),
            "recorded_at": r["recorded_at"].isoformat() if hasattr(r["recorded_at"], "isoformat") else str(r["recorded_at"]),
            "time_id": r.get("time_id"),
            "season": rec_season,
            "event_batch_id": r.get("event_batch_id"),
            "fog_class_id": fc,
            "distance_cm": round(dist, 2),
            "fill_pct": fill_pct,
            "volume_mm3": vol_mm3,
            "flow_rate_l_min": round(flow, 2),
            "rain_raw": rain,
            "soil_raw": soil,
            "soil_saturation_pct": soil_pct,
            "tds_voltage": round(tds, 3),
            "edge_ai_score": round(ai, 2),
            "overflow_alert": bool(r.get("overflow_alert")),
            "ai_anomaly_alert": bool(r.get("ai_anomaly_alert")),
            "valve_opening_pct": int(r.get("valve_opening_pct") if r.get("valve_opening_pct") is not None else 0),
        })

    def _pct(c: int, denom: int) -> float:
        return round((c / denom) * 100.0, 1) if denom > 0 else 0.0

    clean_count = total - class_counts[3]
    clean_rate = _pct(clean_count, total)
    valid_n = len(valid_dists)
    avg_dist = round(sum(valid_dists) / valid_n, 2) if valid_n else 0.0
    min_dist = round(min(valid_dists), 2) if valid_n else 0.0
    max_dist = round(max(valid_dists), 2) if valid_n else 0.0
    avg_fill = round(sum(valid_fills) / valid_n, 1) if valid_n else 0.0
    avg_vol = round((avg_fill / 100.0) * 73.0, 2)
    avg_tds = round(sum(tds_vals) / len(tds_vals), 2) if tds_vals else 0.0
    potable_pct = _pct(potable_tds, len(tds_vals))
    peak_flow = round(max(flows), 2) if flows else 0.0
    avg_flow = round(sum(flows) / total, 2)
    avg_soil = round(sum(soils_pct) / total, 1)

    # Expert Dam State Assessment
    findings: list[str] = []
    recs: list[str] = []
    danger_pct = _pct(class_counts[2], total)
    fault_pct = _pct(class_counts[3], total)

    if critical_breaches > 0 or danger_pct >= 15.0:
        verdict_status = "CRITICAL"
        headline = f"Elevated Flood Exposure — {critical_breaches} critical crest breach readings recorded across {total} observations."
    elif fault_pct >= 20.0 or avg_fill < 42.0 or class_counts[1] > 0:
        verdict_status = "WATCH"
        headline = f"Active Monitoring Required — mean storage at {avg_fill}% ({avg_vol}M m³) with {clean_rate}% clean instrument rate."
    else:
        verdict_status = "OPTIMAL"
        headline = f"Stable Reservoir Regime — {avg_fill}% mean fill ({avg_vol} / 73M m³) and {clean_rate}% clean telemetry integrity."

    findings.append(f"Crest clearance spanned {min_dist:.1f}–{max_dist:.1f} cm (mean {avg_dist:.1f} cm · {critical_breaches} critical <=12 cm, {watch_zone} watch 12–22 cm).")
    findings.append(f"Instrument reliability: {clean_rate}% clean telemetry ({class_counts[3]} Class-3 fault packets isolated by Fog M6 Gatekeeper).")
    findings.append(f"Water quality (TDS): {potable_pct}% potable grade (<1.8 V, mean {avg_tds:.2f} V) across {len(tds_vals)} valid probe samples.")
    findings.append(f"Hydrological activity: peak outflow {peak_flow:.1f} L/min, mean embankment saturation {avg_soil:.0f}%, {total - rain_counts['dry']} wet-rain observations.")

    if critical_breaches > 0:
        recs.append("Review pre-release sluice thresholds ahead of winter storms to increase flood-attenuation headroom above 12 cm.")
    if fault_pct >= 10.0:
        recs.append("Schedule auscultation maintenance for sensors triggering Class-3 Open-Set OOD faults (echo alignment & probe shielding).")
    if avg_fill < 50.0:
        recs.append("Apply ONAGRI Water Stress Watch conservation — preserve SONEDE potable supply and throttle non-essential Lower Medjerda irrigation.")
    if not recs:
        recs.append("Maintain nominal conservation release schedule and routine DGBGTH daily observatory logging.")

    return {
        "station_id": station_id,
        "range": range_key,
        "db_connected": True,
        "total_records": total,
        "all_records_total": all_total,
        "first_recorded_at": enriched_records[0]["recorded_at"],
        "last_recorded_at": enriched_records[-1]["recorded_at"],
        "span_hours": span_hours,
        "actions_count": actions_count,
        "alerts_count": alerts_count,
        "clean_rate_pct": clean_rate,
        "class_distribution": [
            {"class_id": 0, "label": "Safe", "count": class_counts[0], "pct": _pct(class_counts[0], total)},
            {"class_id": 1, "label": "Warning", "count": class_counts[1], "pct": _pct(class_counts[1], total)},
            {"class_id": 2, "label": "Danger", "count": class_counts[2], "pct": _pct(class_counts[2], total)},
            {"class_id": 3, "label": "Sensor Fault", "count": class_counts[3], "pct": _pct(class_counts[3], total)},
        ],
        "storage_distribution": [
            {"regime": "drought", "label": "Drought Watch (<40%)", "count": storage_counts["drought"], "pct": _pct(storage_counts["drought"], valid_n)},
            {"regime": "conservation", "label": "Conservation (40–65%)", "count": storage_counts["conservation"], "pct": _pct(storage_counts["conservation"], valid_n)},
            {"regime": "optimal", "label": "Normal High (65–80%)", "count": storage_counts["optimal"], "pct": _pct(storage_counts["optimal"], valid_n)},
            {"regime": "flood", "label": "Flood Zone (>=80%)", "count": storage_counts["flood"], "pct": _pct(storage_counts["flood"], valid_n)},
        ],
        "rainfall_distribution": [
            {"regime": "dry", "label": "Dry Sky", "count": rain_counts["dry"], "pct": _pct(rain_counts["dry"], total)},
            {"regime": "light", "label": "Light Rain", "count": rain_counts["light"], "pct": _pct(rain_counts["light"], total)},
            {"regime": "heavy", "label": "Heavy Rain", "count": rain_counts["heavy"], "pct": _pct(rain_counts["heavy"], total)},
            {"regime": "torrential", "label": "Torrential", "count": rain_counts["torrential"], "pct": _pct(rain_counts["torrential"], total)},
        ],
        "seasonal_distribution": [
            {"season": s, "count": season_counts[s], "pct": _pct(season_counts[s], total)}
            for s in ("Winter", "Spring", "Summer", "Autumn")
        ],
        "metrics_summary": {
            "min_clearance_cm": min_dist,
            "avg_clearance_cm": avg_dist,
            "max_clearance_cm": max_dist,
            "avg_fill_pct": avg_fill,
            "avg_volume_mm3": avg_vol,
            "peak_flow_l_min": peak_flow,
            "avg_flow_l_min": avg_flow,
            "avg_soil_saturation_pct": avg_soil,
            "avg_tds_voltage": avg_tds,
            "potable_tds_pct": potable_pct,
            "critical_breach_count": critical_breaches,
            "watch_zone_count": watch_zone,
            "anomaly_flag_count": anomaly_flags,
        },
        "expert_verdict": {
            "status": verdict_status,
            "headline": headline,
            "findings": findings,
            "recommendations": recs,
        },
        "records": enriched_records,
    }
