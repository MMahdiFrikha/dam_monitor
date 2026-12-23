from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any
import httpx

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM
from services.forecaster import DEFAULT_CONFIDENCE_ZONES, DEFAULT_EMPIRICAL_DIST_MAE

# In-memory TTL cache (5 min) so /predict stays fast without blocking on Open-Meteo every packet
_WEATHER_CACHE: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}
_WEATHER_CACHE_TTL_SEC = 300.0

# Front-loaded 6-hour storm hyetograph weights (sum = 1.0)
_DEFAULT_STORM_WEIGHTS_6H = (0.12, 0.22, 0.24, 0.18, 0.14, 0.10)


def fetch_open_meteo(
    lat: float = BENI_MTIR_LAT,
    lon: float = BENI_MTIR_LON,
    force_refresh: bool = False,
    forecast_hours: int = 24,
) -> dict[str, Any]:
    """Fetch live Open-Meteo current weather + upcoming 24-hour precipitation forecast.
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
        f"&forecast_hours={forecast_hours}&timezone=auto"
    )
    try:
        resp = httpx.get(url, timeout=8.0)
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        hourly = data.get("hourly", {})
        times = list(hourly.get("time", [])[:forecast_hours])
        probs = [int(p) for p in hourly.get("precipitation_probability", [])[:forecast_hours]]
        precips = [round(float(p), 2) for p in hourly.get("precipitation", [])[:forecast_hours]]

        while len(probs) < forecast_hours:
            probs.append(probs[-1] if probs else 0)
        while len(precips) < forecast_hours:
            precips.append(0.0)

        probs_6h = probs[:6]
        precips_6h = precips[:6]

        result = {
            "available": True,
            "stale": False,
            "is_override": False,
            "source": "open-meteo",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "rain_probability_pct": int(max(probs_6h)) if probs_6h else 0,
            "rain_probability_24h_pct": int(max(probs)) if probs else 0,
            "precip_next_6h_mm": round(float(sum(precips_6h)), 2),
            "precip_next_24h_mm": round(float(sum(precips)), 2),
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
    precip_next_24h_mm: float | None = None,
    hourly_precip_mm: list[float] | None = None,
    hourly_prob_pct: list[int] | None = None,
    horizon_hours: int = 24,
) -> dict[str, Any]:
    """Construct a clearly labeled synthetic 24-hour weather override for controlled scenario testing.
    Never persisted into Supabase fact_weather_context.
    """
    if hourly_precip_mm is not None and len(hourly_precip_mm) >= 6:
        precips = [round(max(0.0, float(x)), 2) for x in hourly_precip_mm[:horizon_hours]]
        while len(precips) < horizon_hours:
            precips.append(0.0)
    else:
        p6 = round(max(0.0, float(precip_next_6h_mm)), 2)
        precips = [round(p6 * w, 2) for w in _DEFAULT_STORM_WEIGHTS_6H]
        rem_24 = max(0.0, (float(precip_next_24h_mm) - p6)) if precip_next_24h_mm is not None else 0.0
        tail_steps = max(0, horizon_hours - 6)
        if tail_steps > 0:
            # Smooth decaying tail across t+7..t+24 if 24h total exceeds 6h total
            raw_w = [0.85**k for k in range(tail_steps)]
            w_sum = sum(raw_w) or 1.0
            precips.extend([round(rem_24 * (w / w_sum), 2) for w in raw_w])

    if hourly_prob_pct is not None and len(hourly_prob_pct) >= 6:
        probs = [int(max(0, min(100, int(x)))) for x in hourly_prob_pct[:horizon_hours]]
        while len(probs) < horizon_hours:
            probs.append(max(0, int(probs[-1] * 0.7)))
    else:
        max_prob = int(max(0, min(100, int(rain_probability_pct))))
        probs = [max_prob] * 6
        for k in range(horizon_hours - 6):
            tail_prob = max_prob if (precip_next_24h_mm and precip_next_24h_mm > precip_next_6h_mm) else max(0, int(max_prob * (0.85 ** (k + 1))))
            probs.append(tail_prob)

    total_6h = round(sum(precips[:6]), 2)
    total_24h = round(sum(precips[:horizon_hours]), 2)
    max_prob_6h = max(probs[:6]) if probs else 0
    max_prob_24h = max(probs[:horizon_hours]) if probs else 0
    weather_code = 95 if total_6h >= 25 else 63 if total_6h >= 5 else 61 if total_24h > 0 else 0

    return {
        "available": True,
        "stale": False,
        "is_override": True,
        "source": "test-override",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "rain_probability_pct": max_prob_6h,
        "rain_probability_24h_pct": max_prob_24h,
        "precip_next_6h_mm": total_6h,
        "precip_next_24h_mm": total_24h,
        "hourly_time": [f"t+{i + 1}h" for i in range(horizon_hours)],
        "hourly_prob_pct": probs[:horizon_hours],
        "hourly_precip_mm": precips[:horizon_hours],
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
    empirical_dist_mae: list[float] | None = None,
) -> dict[str, Any]:
    """Transparent Dual-Curve Hydrological Weather-Fusion Layer (SCS Soil-Saturation Runoff Coupling).

    Supports full 24-step horizons (t+1..t+24) while preserving the Pure AI Cloud v3.2 baseline untouched.
    Includes natural reservoir recession attenuation (0.975/step) over extended horizons plus statistically
    calibrated expanding uncertainty bounds so later horizons transparently communicate wider error margins.
    """
    n_steps = min(len(dist_ai), len(flow_ai), len(soil_ai), 24)
    base_dist = [round(float(x), 2) for x in dist_ai[:n_steps]]
    base_flow = [round(float(x), 2) for x in flow_ai[:n_steps]]
    base_soil = [round(float(x), 1) for x in soil_ai[:n_steps]]
    mae_curve = empirical_dist_mae or DEFAULT_EMPIRICAL_DIST_MAE

    # Aligned with calibrated ESP32 capacitive soil range: 4050 = dry air (0%), 2250 or below = saturated water (100%)
    soil_sat = max(0.0, min(1.0, (4050.0 - float(current_soil_raw)) / (4050.0 - 2250.0)))
    runoff_coeff = round(0.25 + 0.65 * soil_sat, 3)

    def _bands(vals: list[float]) -> tuple[list[float], list[float]]:
        lo, hi = [], []
        for i, v in enumerate(vals):
            m = mae_curve[i] if i < len(mae_curve) else mae_curve[-1]
            hw = 1.65 * m
            lo.append(round(max(0.0, v - hw), 2))
            hi.append(round(min(40.0, v + hw), 2))
        return lo, hi

    if not weather or not weather.get("available") or n_steps == 0:
        min_d = min(base_dist) if base_dist else 0.0
        b_idx = next((i for i, d in enumerate(base_dist) if d <= critical_clearance_cm), None)
        d_lo, d_hi = _bands(base_dist)
        return {
            "enabled": False,
            "horizon_steps": n_steps,
            "source": weather.get("source", "unavailable") if weather else "unavailable",
            "is_override": False,
            "soil_saturation_ratio": round(soil_sat, 3),
            "runoff_coefficient": runoff_coeff,
            "effective_precip_6h_mm": 0.0,
            "effective_precip_24h_mm": 0.0,
            "max_clearance_delta_cm": 0.0,
            "prediction_distance": base_dist,
            "distance_lower": d_lo,
            "distance_upper": d_hi,
            "prediction_flow_rate": base_flow,
            "prediction_soil_raw": base_soil,
            "min_projected_clearance_cm": min_d,
            "breach_step": f"t+{b_idx + 1}" if b_idx is not None else None,
            "confidence_zones": DEFAULT_CONFIDENCE_ZONES,
        }

    raw_precips = weather.get("hourly_precip_mm")
    raw_probs = weather.get("hourly_prob_pct")
    if raw_precips and len(raw_precips) > 0:
        precips = [max(0.0, float(x)) for x in raw_precips[:n_steps]]
        while len(precips) < n_steps:
            precips.append(0.0)
    else:
        total_6 = max(0.0, float(weather.get("precip_next_6h_mm", 0.0)))
        precips = [total_6 * w for w in _DEFAULT_STORM_WEIGHTS_6H] + [0.0] * max(0, n_steps - 6)
        precips = precips[:n_steps]

    if raw_probs and len(raw_probs) > 0:
        probs = [max(0.0, min(100.0, float(x))) for x in raw_probs[:n_steps]]
        while len(probs) < n_steps:
            probs.append(0.0)
    else:
        prob_scalar = max(0.0, min(100.0, float(weather.get("rain_probability_pct", 0.0))))
        probs = ([prob_scalar] * min(6, n_steps)) + ([0.0] * max(0, n_steps - 6))

    temp_c = float(weather.get("temperature_c", 18.0))

    fused_dist: list[float] = []
    fused_flow: list[float] = []
    fused_soil: list[float] = []
    active_storage_rain = 0.0
    eff_6h = 0.0
    eff_24h = 0.0
    cum_evap_cm = 0.0

    for i in range(n_steps):
        eff_rain_h = precips[i] * (probs[i] / 100.0)
        if i < 6:
            eff_6h += eff_rain_h
        eff_24h += eff_rain_h

        # Slight basin outflow attenuation (0.975/step) over extended 24-step horizon
        active_storage_rain = (active_storage_rain * 0.975) + eff_rain_h

        if temp_c >= 30.0 and eff_rain_h <= 1e-6:
            cum_evap_cm += 0.02 * (temp_c - 28.0)

        delta_dist = (-0.22 * runoff_coeff * active_storage_rain) + cum_evap_cm
        delta_flow = (1.45 * runoff_coeff * eff_rain_h) + (0.45 * runoff_coeff * active_storage_rain)
        delta_soil = -18.0 * (1.0 - 0.55 * soil_sat) * active_storage_rain

        d_adj = max(0.0, min(40.0, base_dist[i] + delta_dist))
        f_adj = max(0.0, min(1000.0, base_flow[i] + delta_flow))
        s_adj = max(850.0, min(4095.0, base_soil[i] + delta_soil))

        fused_dist.append(round(d_adj, 2))
        fused_flow.append(round(f_adj, 2))
        fused_soil.append(round(s_adj, 1))

    deltas = [round(fused_dist[i] - base_dist[i], 2) for i in range(n_steps)]
    max_delta = min(deltas) if min(deltas) < 0 else max(deltas)
    min_proj = min(fused_dist)
    breach_idx = next((i for i, d in enumerate(fused_dist) if d <= critical_clearance_cm), None)
    d_lo, d_hi = _bands(fused_dist)

    return {
        "enabled": True,
        "horizon_steps": n_steps,
        "source": str(weather.get("source", "open-meteo")),
        "is_override": bool(weather.get("is_override", False)),
        "soil_saturation_ratio": round(soil_sat, 3),
        "runoff_coefficient": runoff_coeff,
        "effective_precip_6h_mm": round(eff_6h, 2),
        "effective_precip_24h_mm": round(eff_24h, 2),
        "max_clearance_delta_cm": round(max_delta, 2),
        "hourly_precip_mm": [round(x, 2) for x in precips],
        "hourly_prob_pct": [int(round(x)) for x in probs],
        "prediction_distance": fused_dist,
        "distance_lower": d_lo,
        "distance_upper": d_hi,
        "prediction_flow_rate": fused_flow,
        "prediction_soil_raw": fused_soil,
        "min_projected_clearance_cm": min_proj,
        "breach_step": f"t+{breach_idx + 1}" if breach_idx is not None else None,
        "confidence_zones": DEFAULT_CONFIDENCE_ZONES,
    }
