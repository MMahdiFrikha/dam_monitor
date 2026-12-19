from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import httpx

from config import BENI_MTIR_LAT, BENI_MTIR_LON


def fetch_open_meteo(lat: float = BENI_MTIR_LAT, lon: float = BENI_MTIR_LON) -> dict[str, Any]:
    """Fetch live Open-Meteo precipitation & weather. Never fabricates fake numbers on failure."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        "&hourly=precipitation_probability,precipitation"
        "&forecast_days=1&timezone=auto"
    )
    try:
        resp = httpx.get(url, timeout=8.0)
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        hourly = data.get("hourly", {})
        probs = hourly.get("precipitation_probability", [])[:6]
        precips = hourly.get("precipitation", [])[:6]
        return {
            "available": True,
            "stale": False,
            "source": "open-meteo",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "rain_probability_pct": int(max(probs)) if probs else 0,
            "precip_next_6h_mm": round(float(sum(precips)), 2) if precips else 0.0,
            "temperature_c": float(cur.get("temperature_2m", 0.0)),
            "humidity_pct": int(cur.get("relative_humidity_2m", 0)),
            "wind_speed_kmh": float(cur.get("wind_speed_10m", 0.0)),
            "weather_code": int(cur.get("weather_code", 0)),
        }
    except Exception as err:
        return {
            "available": False,
            "stale": True,
            "source": "open-meteo",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "error": f"Open-Meteo unreachable: {err}",
        }
