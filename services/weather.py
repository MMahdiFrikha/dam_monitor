from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any
import httpx

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM

# In-memory TTL cache (5 min) so /predict stays sub-15ms without blocking on Open-Meteo every packet
_WEATHER_CACHE: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}
_WEATHER_CACHE_TTL_SEC = 300.0

# Front-loaded 6-hour storm hyetograph weights (sum = 1.0) when only a 6h total is supplied in test override
_DEFAULT_STORM_WEIGHTS = (0.12, 0.22, 0.24, 0.18, 0.14, 0.10)


def fetch_open_meteo(
    lat: float = BENI_MTIR_LAT,
    lon: float = BENI_MTIR_LON,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch live Open-Meteo current weather + upcoming 6-hour precipitation forecast.
    Never fabricates fake numbers on network failure.
    """
    cache_key = (round(lat, 4), round(lon, 4))
    now_mono = time.monotonic()
    if not force_refresh and cache_key in _WEATHER_CACHE:
        cached_at, cached_payload = _WEATHER_CACHE[cache_key]
        if (now_mono - cached_at) < _WEATHER_CACHE_TTL_SEC and cached_payload.get("available"):
            return dict(cached_payload)

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
        "&hourly=precipitation_probability,precipitation"
        "&forecast_hours=6&timezone=auto"
    )
    try:
        resp = httpx.get(url, timeout=8.0)
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        hourly = data.get("hourly", {})
        times = list(hourly.get("time", [])[:6])
        probs = [int(p) for p in hourly.get("precipitation_probability", [])[:6]]
        precips = [round(float(p), 2) for p in hourly.get("precipitation", [])[:6]]

        # Pad to exact 6 steps if API ever returns fewer entries
        while len(probs) < 6:
            probs.append(probs[-1] if probs else 0)
        while len(precips) < 6:
            precips.append(0.0)

        result = {
            "available": True,
            "stale": False,
            "is_override": False,
            "source": "open-meteo",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "rain_probability_pct": int(max(probs)) if probs else 0,
            "precip_next_6h_mm": round(float(sum(precips)), 2),
            "hourly_time": times,
            "hourly_prob_pct": probs,
            "hourly_precip_mm": precips,
            "temperature_c": float(cur.get("temperature_2m", 0.0)),
            "humidity_pct": int(cur.get("relative_humidity_2m", 0)),
            "wind_speed_kmh": float(cur.get("wind_speed_10m", 0.0)),
            "weather_code": int(cur.get("weather_code", 0)),
        }
        _WEATHER_CACHE[cache_key] = (now_mono, result)
        return dict(result)
    except Exception as err:
        return {
            "available": False,
            "stale": True,
            "is_override": False,
            "source": "open-meteo",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "error": f"Open-Meteo unreachable: {err}",
        }


def build_weather_override(
    precip_next_6h_mm: float = 0.0,
    rain_probability_pct: int = 0,
    temperature_c: float = 18.0,
    humidity_pct: int = 65,
    wind_speed_kmh: float = 12.0,
    hourly_precip_mm: list[float] | None = None,
    hourly_prob_pct: list[int] | None = None,
) -> dict[str, Any]:
    """Construct a clearly labeled synthetic weather override for controlled scenario testing.
    Never persisted into Supabase fact_weather_context.
    """
    if hourly_precip_mm is not None and len(hourly_precip_mm) == 6:
        precips = [round(max(0.0, float(x)), 2) for x in hourly_precip_mm]
        total_precip = round(sum(precips), 2)
    else:
        total_precip = round(max(0.0, float(precip_next_6h_mm)), 2)
        precips = [round(total_precip * w, 2) for w in _DEFAULT_STORM_WEIGHTS]

    if hourly_prob_pct is not None and len(hourly_prob_pct) == 6:
        probs = [int(max(0, min(100, int(x)))) for x in hourly_prob_pct]
        max_prob = max(probs)
    else:
        max_prob = int(max(0, min(100, int(rain_probability_pct))))
        probs = [max_prob] * 6

    weather_code = 95 if total_precip >= 25 else 63 if total_precip >= 5 else 61 if total_precip > 0 else 0
    return {
        "available": True,
        "stale": False,
        "is_override": True,
        "source": "test-override",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "rain_probability_pct": max_prob,
        "precip_next_6h_mm": total_precip,
        "hourly_time": [f"t+{i + 1}h" for i in range(6)],
        "hourly_prob_pct": probs,
        "hourly_precip_mm": precips,
        "temperature_c": round(float(temperature_c), 1),
        "humidity_pct": int(max(0, min(100, int(humidity_pct)))),
        "wind_speed_kmh": round(max(0.0, float(wind_speed_kmh)), 1),
        "weather_code": weather_code,
    }


def fuse_weather_with_forecast(
    dist_ai: list[float],
    flow_ai: list[float],
    soil_ai: list[float],
    current_soil_raw: float,
    weather: dict[str, Any] | None,
    critical_clearance_cm: float = CRITICAL_CLEARANCE_CM,
) -> dict[str, Any]:
    """Transparent Dual-Curve Hydrological Weather-Fusion Layer (SCS Soil-Saturation Runoff Coupling).

    Preserves the pure Cloud v3.0 AI baseline untouched while computing an exogenous weather-adjusted
    operational forecast using upcoming 6-hour precipitation & embankment soil saturation:
      - Dry embankment soil absorbs light rain (runoff_coeff ~ 0.25)
      - Saturated embankment converts incoming storm rain directly into surge (runoff_coeff ~ 0.90)
      - Zero incoming rain (0 mm) produces zero rainfall shift (exact identity with pure AI baseline)
    """
    n_steps = min(len(dist_ai), len(flow_ai), len(soil_ai), 6)
    base_dist = [round(float(x), 2) for x in dist_ai[:n_steps]]
    base_flow = [round(float(x), 2) for x in flow_ai[:n_steps]]
    base_soil = [round(float(x), 1) for x in soil_ai[:n_steps]]

    soil_sat = max(0.0, min(1.0, (3800.0 - float(current_soil_raw)) / (3800.0 - 850.0)))
    runoff_coeff = round(0.25 + 0.65 * soil_sat, 3)

    if not weather or not weather.get("available") or n_steps == 0:
        min_d = min(base_dist) if base_dist else 0.0
        b_idx = next((i for i, d in enumerate(base_dist) if d <= critical_clearance_cm), None)
        return {
            "enabled": False,
            "source": weather.get("source", "unavailable") if weather else "unavailable",
            "is_override": False,
            "soil_saturation_ratio": round(soil_sat, 3),
            "runoff_coefficient": runoff_coeff,
            "effective_precip_6h_mm": 0.0,
            "max_clearance_delta_cm": 0.0,
            "prediction_distance": base_dist,
            "prediction_flow_rate": base_flow,
            "prediction_soil_raw": base_soil,
            "min_projected_clearance_cm": min_d,
            "breach_step": f"t+{b_idx + 1}" if b_idx is not None else None,
        }

    # Resolve 6-step hourly arrays (fall back cleanly to cached DB scalar if hourly arrays absent)
    raw_precips = weather.get("hourly_precip_mm")
    raw_probs = weather.get("hourly_prob_pct")
    if raw_precips and len(raw_precips) >= n_steps:
        precips = [max(0.0, float(x)) for x in raw_precips[:n_steps]]
    else:
        total_mm = max(0.0, float(weather.get("precip_next_6h_mm", 0.0)))
        precips = [total_mm * w for w in _DEFAULT_STORM_WEIGHTS[:n_steps]]

    if raw_probs and len(raw_probs) >= n_steps:
        probs = [max(0.0, min(100.0, float(x))) for x in raw_probs[:n_steps]]
    else:
        prob_scalar = max(0.0, min(100.0, float(weather.get("rain_probability_pct", 0.0))))
        probs = [prob_scalar] * n_steps

    temp_c = float(weather.get("temperature_c", 18.0))

    fused_dist: list[float] = []
    fused_flow: list[float] = []
    fused_soil: list[float] = []
    cum_eff_rain = 0.0
    cum_evap_cm = 0.0

    for i in range(n_steps):
        eff_rain_h = precips[i] * (probs[i] / 100.0)
        cum_eff_rain += eff_rain_h

        # Hot dry-spell surface evaporation (only when >= 30 C and zero rain)
        if temp_c >= 30.0 and eff_rain_h <= 1e-6:
            cum_evap_cm += 0.02 * (temp_c - 28.0)

        delta_dist = (-0.22 * runoff_coeff * cum_eff_rain) + cum_evap_cm
        delta_flow = (1.45 * runoff_coeff * eff_rain_h) + (0.45 * runoff_coeff * cum_eff_rain)
        delta_soil = -18.0 * (1.0 - 0.55 * soil_sat) * cum_eff_rain

        d_adj = max(0.0, min(40.0, base_dist[i] + delta_dist))
        f_adj = max(0.0, min(1000.0, base_flow[i] + delta_flow))
        s_adj = max(850.0, min(4095.0, base_soil[i] + delta_soil))

        fused_dist.append(round(d_adj, 2))
        fused_flow.append(round(f_adj, 2))
        fused_soil.append(round(s_adj, 1))

    deltas = [round(fused_dist[i] - base_dist[i], 2) for i in range(n_steps)]
    max_delta = min(deltas, key=lambda x: x) if min(deltas) < 0 else max(deltas)
    min_proj = min(fused_dist)
    breach_idx = next((i for i, d in enumerate(fused_dist) if d <= critical_clearance_cm), None)

    return {
        "enabled": True,
        "source": str(weather.get("source", "open-meteo")),
        "is_override": bool(weather.get("is_override", False)),
        "soil_saturation_ratio": round(soil_sat, 3),
        "runoff_coefficient": runoff_coeff,
        "effective_precip_6h_mm": round(cum_eff_rain, 2),
        "max_clearance_delta_cm": round(max_delta, 2),
        "hourly_precip_mm": [round(x, 2) for x in precips],
        "hourly_prob_pct": [int(round(x)) for x in probs],
        "prediction_distance": fused_dist,
        "prediction_flow_rate": fused_flow,
        "prediction_soil_raw": fused_soil,
        "min_projected_clearance_cm": min_proj,
        "breach_step": f"t+{breach_idx + 1}" if breach_idx is not None else None,
    }
