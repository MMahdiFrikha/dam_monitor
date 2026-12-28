from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class WeatherOverride(BaseModel):
    precip_next_6h_mm: float = Field(default=0.0, ge=0.0, le=300.0, description="Simulated 6h total rainfall (mm)")
    precip_next_24h_mm: float | None = Field(default=None, ge=0.0, le=600.0, description="Optional simulated 24h total rainfall (mm)")
    rain_probability_pct: int = Field(default=0, ge=0, le=100, description="Simulated rain probability (%)")
    temperature_c: float = Field(default=18.0, ge=-10.0, le=55.0)
    humidity_pct: int = Field(default=65, ge=0, le=100)
    wind_speed_kmh: float = Field(default=12.0, ge=0.0, le=200.0)
    hourly_precip_mm: list[float] | None = Field(default=None, min_length=6, max_length=24)
    hourly_prob_pct: list[int] | None = Field(default=None, min_length=6, max_length=24)


class TelemetryPayload(BaseModel):
    sequence: list[float] = Field(..., description="Flat array of 36 timesteps x 7 features (252 floats)")
    layer2_risk: int = Field(..., ge=0, le=3, description="Fog class: 0=Safe, 1=Warning, 2=Danger, 3=Fault")
    station_id: str = Field(default="0")
    edge_ai_score: float = Field(default=4.0)
    overflow_alert: bool = Field(default=False)
    ai_anomaly_alert: bool = Field(default=False)
    valve_opening_pct: int = Field(default=0, ge=0, le=100)
    step_interval_sec: int = Field(
        default=3600,
        ge=10,
        le=86400,
        description="Uniform time-bucket cadence (seconds per step) of the 36-step Fog sequence (e.g. 60=1min bench, 3600=1h field)",
    )
    weather_override: WeatherOverride | None = Field(
        default=None,
        description="Optional simulated weather for controlled fusion testing (never written to Supabase weather history)",
    )


class WeatherFusionPreviewRequest(BaseModel):
    """Stateless Cloud v3.2 (24-step) + Weather-Fusion test payload (performs ZERO database writes)."""
    sequence: list[float] = Field(..., description="Flat array of 36 timesteps x 7 features (252 floats)")
    layer2_risk: int = Field(..., ge=0, le=2, description="Fog class: 0=Safe, 1=Warning, 2=Danger")
    weather_override: WeatherOverride | None = Field(default=None)


class SensorCalibrationUpdate(BaseModel):
    cal_scale_m: float | None = Field(default=None, gt=0, le=10)
    cal_offset_b: float | None = Field(default=None, ge=-500, le=500)
    accuracy_tolerance: float | None = Field(default=None, ge=0, le=100)
    drift_offset: float | None = Field(default=None, ge=-100, le=100)
    health_status: str | None = Field(default=None, pattern="^(healthy|warning|fault)$")


class OperatorActionCreate(BaseModel):
    station_id: str = Field(default="0")
    telemetry_id: int | None = None
    forecast_id: int | None = None
    sensor_id: str | None = None
    weather_id: int | None = None
    event_batch_id: str | None = None
    trigger_source: str = Field(default="manual", pattern="^(telemetry|forecast|sensor_fault|weather|manual)$")
    action_type: str = Field(..., min_length=2, max_length=64)
    commanded_valve_pct: int | None = Field(default=None, ge=0, le=100)
    operator_note: str | None = None


class OperatorActionStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(pending|dispatched|completed|dismissed)$")
    operator_note: str | None = Field(default=None, max_length=500)


class StationConfigUpdate(BaseModel):
    station_name: str | None = Field(default=None, min_length=3, max_length=120)
    critical_clearance_cm: float | None = Field(default=None, ge=4.0, le=30.0)
    warning_clearance_cm: float | None = Field(default=None, ge=8.0, le=38.0)
    edge_anomaly_threshold: float | None = Field(default=None, ge=0.1, le=10.0)
    heartbeat_sec: int | None = Field(default=None, ge=5, le=900)
    auto_valve_on_class2: bool | None = None


class NotificationReadUpdate(BaseModel):
    is_read: bool = True


class McpRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int | None = 1
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class McpChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1500)
    station_id: str = Field(default="0")
    previous_interaction_id: str | None = Field(default=None)
