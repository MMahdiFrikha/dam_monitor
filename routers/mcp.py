from __future__ import annotations

import json
from fastapi import APIRouter

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM, DEFAULT_STATION_ID, WARNING_CLEARANCE_CM
import database as db
from schemas import McpRequest
from services.weather import fetch_open_meteo

router = APIRouter(tags=["MCP Server"])

MCP_TOOLS = [
    {
        "name": "get_dam_status",
        "description": "Retrieve latest live telemetry, Fog Gatekeeper class, and overflow failsafe state for Barrage Beni M'Tir.",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
    {
        "name": "get_beni_mtir_weather",
        "description": "Fetch live Open-Meteo rain probability (%), next-6h rainfall (mm), temperature, and humidity for Barrage Beni M'Tir.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_sensor_health",
        "description": "Inspect all 6 physical sensors (metrological characteristics, calibration offsets, and live health status).",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
    {
        "name": "recommend_sluice_action",
        "description": "Fuse latest dam clearance, 6-step Cloud forecast, and Open-Meteo rainfall to recommend immediate sluice valve opening.",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
]


@router.post("/mcp")
def mcp_handler(req: McpRequest):
    if req.method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "civilea-dam-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }

    if req.method == "tools/list":
        return {"jsonrpc": "2.0", "id": req.id, "result": {"tools": MCP_TOOLS}}

    if req.method == "tools/call":
        tool_name = req.params.get("name")
        args = req.params.get("arguments", {}) or {}
        station_id = str(args.get("station_id", DEFAULT_STATION_ID))

        if tool_name == "get_dam_status":
            result = db.get_latest_dashboard_state(station_id)
        elif tool_name == "get_beni_mtir_weather":
            result = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
        elif tool_name == "get_sensor_health":
            result = db.fetch_sensors(station_id)
        elif tool_name == "recommend_sluice_action":
            state = db.get_latest_dashboard_state(station_id)
            weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
            dist = float(state.get("distance_cm") or 28.0)
            rain_prob = int(weather.get("rain_probability_pct", 0))
            precip_6h = float(weather.get("precip_next_6h_mm", 0.0))

            if dist <= CRITICAL_CLEARANCE_CM or state.get("overflow_alert"):
                valve, urgency = 75, "CRITICAL"
                reason = f"Clearance ({dist} cm) breached critical limit."
            elif dist <= WARNING_CLEARANCE_CM and (rain_prob >= 60 or precip_6h >= 10.0):
                valve, urgency = 55, "ELEVATED_WEATHER_FUSION"
                reason = f"Clearance {dist} cm + Open-Meteo {rain_prob}% rain ({precip_6h} mm / 6h) — pre-emptive buffer advised."
            elif dist <= WARNING_CLEARANCE_CM:
                valve, urgency = 40, "WARNING"
                reason = f"Clearance {dist} cm in warning zone; moderate controlled release."
            else:
                valve, urgency = 20, "NOMINAL"
                reason = f"Clearance {dist} cm nominal with {rain_prob}% rain probability."

            result = {
                "station_id": station_id,
                "urgency": urgency,
                "recommended_valve_pct": valve,
                "rationale": reason,
                "weather_summary": weather,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req.id,
                "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
            }

        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "result": {"content": [{"type": "text", "text": json.dumps(result, default=str)}]},
        }

    return {
        "jsonrpc": "2.0",
        "id": req.id,
        "error": {"code": -32601, "message": f"Unsupported method: {req.method}"},
    }
