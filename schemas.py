from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class TelemetryPayload(BaseModel):
    sequence: list[float] = Field(..., description="Flat array of 36 timesteps x 7 features (252 floats)")
    layer2_risk: int = Field(..., ge=0, le=3, description="Fog class: 0=Safe, 1=Warning, 2=Danger, 3=Fault")
    station_id: str = Field(default="0")
    edge_ai_score: float = Field(default=4.0)
    overflow_alert: bool = Field(default=False)
    ai_anomaly_alert: bool = Field(default=False)
    valve_opening_pct: int = Field(default=20, ge=0, le=100)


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
    trigger_source: str = Field(default="manual", pattern="^(telemetry|forecast|sensor_fault|weather|manual)$")
    action_type: str = Field(..., min_length=2, max_length=64)
    commanded_valve_pct: int | None = Field(default=None, ge=0, le=100)
    operator_note: str | None = None


class McpRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: str | int | None = 1
    method: str
    params: dict[str, Any] = Field(default_factory=dict)
