from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any
from fastapi import APIRouter
import numpy as np

from config import BENI_MTIR_LAT, BENI_MTIR_LON, CRITICAL_CLEARANCE_CM, DEFAULT_STATION_ID, WARNING_CLEARANCE_CM
import database as db
from schemas import McpChatRequest, McpRequest
from services.forecaster import forecaster
from services.gemini_assistant import ask_gemini_with_mcp
from services.weather import build_weather_override, fetch_open_meteo, fuse_weather_with_forecast

router = APIRouter(tags=["MCP Server"])

# =============================================================================
# Barrage Beni M'Tir (Jendouba, Tunisia) — Hydraulic & Standards Reference Data
# Grounded in ICOLD Bulletins 154, 164, 204 | USACE ER 1110-2-1156 | DGBGTH / ONAGRI
# =============================================================================
BENI_MTIR_CAPACITY_MM3 = 73.0  # ~73 million m3 total storage capacity (Oued Ellil)
PROTOTYPE_MAX_CLEARANCE_CM = 40.0

# Mediterranean Seasonal Rule Curve for Barrage Beni M'Tir (Target Fill % by month 1..12)
# Winter (Nov-Feb): keep flood-attenuation buffer; Spring (Apr-Jun): peak conservation;
# Summer/Autumn (Jul-Oct): controlled irrigation & potable drawdown
SEASONAL_RULE_CURVE = {
    1: {"target_fill_pct": 68, "flood_cap_pct": 80, "drought_floor_pct": 42, "regime": "Winter Flood-Control Buffer"},
    2: {"target_fill_pct": 72, "flood_cap_pct": 82, "drought_floor_pct": 45, "regime": "Late-Winter Wet Storage"},
    3: {"target_fill_pct": 78, "flood_cap_pct": 86, "drought_floor_pct": 48, "regime": "Spring Fill Transition"},
    4: {"target_fill_pct": 84, "flood_cap_pct": 90, "drought_floor_pct": 52, "regime": "Spring Conservation Peak"},
    5: {"target_fill_pct": 86, "flood_cap_pct": 92, "drought_floor_pct": 52, "regime": "Pre-Summer Full Conservation"},
    6: {"target_fill_pct": 80, "flood_cap_pct": 90, "drought_floor_pct": 46, "regime": "Early Summer Irrigation Release"},
    7: {"target_fill_pct": 70, "flood_cap_pct": 88, "drought_floor_pct": 40, "regime": "Peak Summer Drawdown"},
    8: {"target_fill_pct": 60, "flood_cap_pct": 85, "drought_floor_pct": 35, "regime": "Late Summer Deficit Guard"},
    9: {"target_fill_pct": 55, "flood_cap_pct": 82, "drought_floor_pct": 32, "regime": "Autumn Low-Pool & Flash-Flood Prep"},
    10: {"target_fill_pct": 58, "flood_cap_pct": 80, "drought_floor_pct": 34, "regime": "Autumn First-Storm Buffer"},
    11: {"target_fill_pct": 62, "flood_cap_pct": 78, "drought_floor_pct": 38, "regime": "Medjerda Wet-Season Flood Buffer"},
    12: {"target_fill_pct": 66, "flood_cap_pct": 78, "drought_floor_pct": 40, "regime": "Winter Flood-Control Buffer"},
}

MCP_RESOURCES = [
    {
        "uri": "civilea://dam/beni-mtir/profile",
        "name": "Barrage Beni M'Tir Hydraulic & Medjerda Cascade Profile",
        "description": "Official Tunisian basin specifications (73M m3, Oued Ellil, Fernana hydro, Bouhertma-Boussalem-Sidi Salem cascade) & CIVILEA twin scaling.",
        "mimeType": "application/json",
    },
    {
        "uri": "civilea://standards/icold-dgbgth-eap",
        "name": "ICOLD Bulletins 154/164/204 & DGBGTH Emergency Action Matrix",
        "description": "Operational thresholds, EAP Levels 0-3 notification chain (DGBGTH, ONAGRI, Protection Civile Jendouba/Beja, CRDA), and USACE ER 1110-2-1156 gate ramping.",
        "mimeType": "application/json",
    },
    {
        "uri": "civilea://dam/beni-mtir/seasonal-rule-curve",
        "name": "Barrage Beni M'Tir 12-Month Mediterranean Rule Curve",
        "description": "Monthly flood-control ceiling, conservation target, and ONAGRI drought floor percentages.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS = [
    {
        "name": "daily_dgbgth_briefing",
        "description": "Generate an official DGBGTH / ONAGRI daily shift handover briefing for Barrage Beni M'Tir.",
        "arguments": [{"name": "station_id", "description": "Dam station ID (default 0)", "required": False}],
    },
    {
        "name": "storm_crisis_decision",
        "description": "Run a full ICOLD Bulletin 204 storm decision workflow (Weather -> 24-Step What-If -> Rapid Drawdown Safety -> EAP Level).",
        "arguments": [
            {"name": "precip_next_6h_mm", "description": "Forecast or simulated 6h storm rainfall in mm", "required": True},
            {"name": "proposed_valve_pct", "description": "Candidate pre-release sluice valve % (e.g. 55 or 75)", "required": False},
        ],
    },
    {
        "name": "icold_piping_audit",
        "description": "Execute an ICOLD Bulletin 164 internal erosion, seepage, and auscultation sensor cross-verification audit.",
        "arguments": [{"name": "station_id", "description": "Dam station ID (default 0)", "required": False}],
    },
]

MCP_TOOLS = [
    {
        "name": "get_dam_status",
        "description": "Retrieve latest live telemetry, 73M m3 Beni M'Tir storage equivalent, Fog M6 Open-Set class, and Pure vs. Weather-Fused 24-step Cloud v3.2 horizon.",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
    {
        "name": "get_beni_mtir_weather",
        "description": "Fetch live Open-Meteo upcoming 24-hour hourly rainfall & probability for Barrage Beni M'Tir, or simulate a controlled test weather override.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "override_precip_6h_mm": {"type": "number", "description": "Optional simulated 6h rain total (mm) for drill testing"},
                "override_rain_prob_pct": {"type": "integer", "description": "Optional simulated rain probability (0-100%)"},
                "override_temp_c": {"type": "number", "description": "Optional simulated air temperature (C)"},
            },
        },
    },
    {
        "name": "get_sensor_health",
        "description": "Inspect all 6 physical sensors (metrological tolerances, remote calibration offsets, live health status, and ICOLD auscultation verification).",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
    {
        "name": "assess_internal_erosion_piping",
        "description": "ICOLD Bulletin 164 assessment: cross-check embankment soil saturation, TDS turbidity/fines proxy, rainfall absence, and outflow vs. head to flag early piping, suffusion, or concentrated leak erosion.",
        "inputSchema": {
            "type": "object",
            "properties": {"station_id": {"type": "string", "default": "0"}},
        },
    },
    {
        "name": "check_rapid_drawdown_stability",
        "description": "ICOLD Rapid Drawdown & USACE ER 1110-2-1156 check: evaluate upstream slope pore-pressure stability (FoS >= 1.3) and generate a safe stepwise gate ramping schedule before executing a large sluice opening.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "default": "0"},
                "target_valve_pct": {"type": "integer", "minimum": 0, "maximum": 100, "default": 75},
                "duration_hours": {"type": "number", "minimum": 0.5, "maximum": 48, "default": 6.0},
            },
            "required": ["target_valve_pct"],
        },
    },
    {
        "name": "evaluate_eap_emergency_level",
        "description": "ICOLD Bulletins 154/204 & Tunisia DGBGTH Medjerda EAP classifier: determine official Alert Level (0 Normal, 1 Early Warning, 2 Developing Emergency, 3 Imminent Failure), inter-dam transfer directives (Bouhertma/Sidi Salem), and exact Tunisian agency notifications.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "default": "0"},
                "override_precip_6h_mm": {"type": "number"},
                "override_rain_prob_pct": {"type": "integer"},
            },
        },
    },
    {
        "name": "evaluate_drought_water_allocation",
        "description": "USACE Seasonal Rule Curve & Tunisia ONAGRI Water Security assessment: compare storage % against Beni M'Tir monthly rule curve, check TDS quality, and prioritize Potable (Medjerda-Cap Bon) vs. Environmental vs. Lower Medjerda Irrigation vs. Fernana Hydropower.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "default": "0"},
                "month": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Optional month override (1-12) for seasonal planning"},
            },
        },
    },
    {
        "name": "simulate_what_if_scenario",
        "description": "ICOLD Bulletin 204 ODSS What-If Simulator (ZERO DB writes): compare Do-Nothing vs. Pre-Release over the 24-step Cloud v3.2 + SCS Weather Fusion horizon for any storm rainfall and candidate sluice opening.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "default": "0"},
                "precip_next_6h_mm": {"type": "number", "minimum": 0, "maximum": 300, "default": 45.0},
                "precip_next_24h_mm": {"type": "number", "minimum": 0, "maximum": 600},
                "rain_probability_pct": {"type": "integer", "minimum": 0, "maximum": 100, "default": 90},
                "proposed_valve_pct": {"type": "integer", "minimum": 0, "maximum": 100, "default": 60},
            },
        },
    },
    {
        "name": "recommend_sluice_action",
        "description": "Executive Decision Brief: synthesize EAP Level, 24-step Weather-Fused Breach, ICOLD Piping Index, Rapid Drawdown Gate Ramping, and Seasonal Rule Curve into one auditable sluice valve recommendation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "station_id": {"type": "string", "default": "0"},
                "override_precip_6h_mm": {"type": "number"},
                "override_rain_prob_pct": {"type": "integer"},
            },
        },
    },
]


def _as_float_list(val: Any) -> list[float]:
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


def _fill_and_volume(dist_cm: float) -> tuple[float, float]:
    fill_pct = max(0.0, min(100.0, ((PROTOTYPE_MAX_CLEARANCE_CM - dist_cm) / PROTOTYPE_MAX_CLEARANCE_CM) * 100.0))
    vol_mm3 = round((fill_pct / 100.0) * BENI_MTIR_CAPACITY_MM3, 2)
    return round(fill_pct, 1), vol_mm3


def _soil_saturation(soil_raw: float) -> float:
    # Aligned with calibrated ESP32 capacitive soil range: 4050 = dry air (0%), 2250 or below = saturated (100%)
    return max(0.0, min(1.0, (4050.0 - soil_raw) / (4050.0 - 2250.0)))


def _resolve_weather_from_args(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("override_precip_6h_mm") is not None or args.get("override_rain_prob_pct") is not None:
        p6 = float(args.get("override_precip_6h_mm") or 0.0)
        return build_weather_override(
            precip_next_6h_mm=p6,
            precip_next_24h_mm=float(args["override_precip_24h_mm"]) if args.get("override_precip_24h_mm") is not None else None,
            rain_probability_pct=int(args.get("override_rain_prob_pct") if args.get("override_rain_prob_pct") is not None else (85 if p6 > 0 else 0)),
            temperature_c=float(args.get("override_temp_c") or 15.0),
        )
    return fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)


def _compute_piping_assessment(state: dict[str, Any]) -> dict[str, Any]:
    dist = float(state.get("distance_cm") if state.get("distance_cm") is not None else 28.0)
    flow = float(state.get("flow_rate_l_min") if state.get("flow_rate_l_min") is not None else 10.0)
    rain = float(state.get("rain_raw") if state.get("rain_raw") is not None else 0.0)
    soil = float(state.get("soil_raw") if state.get("soil_raw") is not None else 2600.0)
    tds = float(state.get("tds_voltage") if state.get("tds_voltage") is not None else 1.1)
    valve = int(state.get("valve_opening_pct") if state.get("valve_opening_pct") is not None else 0)

    fill_pct, _ = _fill_and_volume(dist)
    soil_sat = _soil_saturation(soil)
    is_dry_sky = rain <= 150.0 or rain >= 3600.0  # handles both Segura (0=dry) & inverted FR-04 ADC (4095=dry)

    flags: list[str] = []
    mechanisms: list[str] = []
    score = 0

    # Indicator 1: Unexplained embankment saturation under dry skies & elevated reservoir head
    if is_dry_sky and soil_sat >= 0.72 and fill_pct >= 55.0:
        score += 35
        flags.append(f"Dry-sky embankment saturation ({round(soil_sat*100)}% wet soil at {fill_pct}% pool fill without active rainfall)")
        mechanisms.append("Concentrated Leak / Phreatic Seepage Emergence")

    # Indicator 2: Elevated TDS/turbidity proxy (suspended fines / sediment transport)
    if tds >= 2.45:
        score += 40 if is_dry_sky else 25
        flags.append(f"High TDS/conductivity proxy ({tds:.2f} V) indicating possible sediment/fines transport in seepage")
        mechanisms.append("Backward Erosion Piping / Suffusion")
    elif tds >= 2.05:
        score += 15
        flags.append(f"Moderately elevated TDS ({tds:.2f} V) — watch for rising trend against reservoir head")

    # Indicator 3: Disproportionate outflow relative to sluice valve opening
    expected_flow = max(5.0, valve * 1.15)
    if flow > expected_flow * 1.9 and flow > 35.0:
        score += 30
        flags.append(f"Unexplained discharge excess ({flow:.1f} L/min vs ~{expected_flow:.0f} L/min expected at {valve}% valve)")
        mechanisms.append("Uncontrolled Seepage / Contact Erosion")

    if score >= 65:
        level = "CRITICAL"
    elif score >= 40:
        level = "ELEVATED"
    elif score >= 15:
        level = "WATCH"
    else:
        level = "LOW"

    checklist = [
        "Inspect downstream toe drains and measuring weirs for cloudy/milky water or newly deposited silt cones.",
        "Walk the downstream slope and crest for sinkholes, depressions, soft boggy zones, or bulging.",
        "Verify whether seepage flow recedes proportionally if reservoir pool lowers (check for ICOLD hysteresis).",
        "Cross-check capacitive soil probe and TDS electrode for calibration drift (rule out Fog Class-3 fault).",
    ]
    return {
        "standard_reference": "ICOLD Bulletin 164 (Internal Erosion of Existing Dams, Dikes and Levees)",
        "piping_risk_level": level,
        "risk_score_0_100": min(100, score),
        "soil_saturation_pct": round(soil_sat * 100, 1),
        "tds_voltage": round(tds, 3),
        "reservoir_fill_pct": fill_pct,
        "triggered_indicators": flags if flags else ["No internal erosion red flags active; seepage/TDS within nominal envelope."],
        "suspected_mechanisms": sorted(set(mechanisms)) if mechanisms else ["None detected"],
        "field_inspection_checklist": checklist,
    }


def _compute_rapid_drawdown(state: dict[str, Any], target_valve_pct: int, duration_hours: float = 6.0) -> dict[str, Any]:
    dist = float(state.get("distance_cm") if state.get("distance_cm") is not None else 22.0)
    soil = float(state.get("soil_raw") if state.get("soil_raw") is not None else 2200.0)
    curr_valve = int(state.get("valve_opening_pct") if state.get("valve_opening_pct") is not None else 0)
    soil_sat = _soil_saturation(soil)
    valve_step = target_valve_pct - curr_valve

    # Prototype drawdown estimate mapped to Beni M'Tir m/day equivalent (40 cm twin <-> 52 m hydraulic head)
    est_drawdown_cm_per_hr = max(0.0, (target_valve_pct / 100.0) * 1.15)
    est_beni_mtir_m_per_day = round(est_drawdown_cm_per_hr * (52.0 / 40.0) * 6.0, 2)  # scaled 6h->day drawdown stress

    # Estimate Factor of Safety margin under rapid drawdown (higher pore saturation + faster drawdown lowers FoS)
    est_fos = round(max(0.95, 1.85 - (0.45 * soil_sat) - (0.28 * (target_valve_pct / 100.0) * (0.5 + 0.5 * soil_sat))), 2)
    slope_safe = est_fos >= 1.30
    ramping_violation = abs(valve_step) > 25

    # Build USACE ER 1110-2-1156 safe stepwise gate ramping schedule (max +20% per step)
    schedule: list[dict[str, Any]] = []
    if valve_step > 0:
        cur = curr_valve
        step_idx = 0
        while cur < target_valve_pct:
            cur = min(target_valve_pct, cur + 20)
            step_idx += 1
            schedule.append({
                "step": step_idx,
                "time_offset_min": step_idx * 30,
                "valve_pct": cur,
                "note": "Hold 30 min & verify downstream Oued Ellil / Boussalem river gauge and toe-drain clarity.",
            })
    else:
        schedule.append({"step": 1, "time_offset_min": 0, "valve_pct": target_valve_pct, "note": "Closing/holding valve — no rapid drawdown hazard."})

    status = "UNSAFE_RAPID_DRAWDOWN" if not slope_safe else ("RAMPING_REQUIRED" if ramping_violation else "SAFE")
    advice = (
        f"CAUTION: High embankment saturation ({round(soil_sat*100)}%) lowers estimated upstream slope FoS to {est_fos} (< 1.30 ICOLD minimum). Cap sustained drawdown or step open gradually."
        if not slope_safe
        else (
            f"Slope FoS ({est_fos} >= 1.30) acceptable, but jumping {curr_valve}% -> {target_valve_pct}% exceeds USACE max 20% single-step ramp. Follow the stepwise schedule to protect downstream Fernana/Boussalem."
            if ramping_violation
            else f"Proposed {target_valve_pct}% valve opening satisfies ICOLD slope stability (FoS={est_fos}) and USACE ramping limits."
        )
    )
    return {
        "standard_reference": "ICOLD Rapid Drawdown Slope Stability (FoS >= 1.30) & USACE ER 1110-2-1156 Gate Ramping",
        "stability_status": status,
        "current_clearance_cm": round(dist, 2),
        "current_valve_pct": curr_valve,
        "target_valve_pct": target_valve_pct,
        "duration_hours": duration_hours,
        "embankment_saturation_pct": round(soil_sat * 100, 1),
        "estimated_upstream_slope_fos": est_fos,
        "icold_min_fos": 1.30,
        "estimated_beni_mtir_drawdown_m_day": est_beni_mtir_m_per_day,
        "ramping_schedule": schedule,
        "engineering_advice": advice,
    }


def _compute_eap_level(state: dict[str, Any], weather: dict[str, Any]) -> dict[str, Any]:
    dist = float(state.get("distance_cm") if state.get("distance_cm") is not None else 28.0)
    soil = float(state.get("soil_raw") if state.get("soil_raw") is not None else 2550.0)
    fog_class = int(state.get("fog_class_id") if state.get("fog_class_id") is not None else 0)
    overflow = bool(state.get("overflow_alert", False))
    crit_cm = float(state.get("critical_clearance_cm") or CRITICAL_CLEARANCE_CM)

    fused = fuse_weather_with_forecast(
        dist_ai=_as_float_list(state.get("prediction_distance")),
        flow_ai=_as_float_list(state.get("prediction_flow_rate")),
        soil_ai=_as_float_list(state.get("prediction_soil_raw")),
        current_soil_raw=soil,
        weather=weather,
        critical_clearance_cm=crit_cm,
        empirical_dist_mae=forecaster.empirical_dist_mae,
    )
    piping = _compute_piping_assessment(state)
    fused_min = float(fused.get("min_projected_clearance_cm") or dist)
    fused_breach = fused.get("breach_step")

    reasons: list[str] = []
    if overflow or dist <= 7.5 or (piping["piping_risk_level"] == "CRITICAL" and dist <= crit_cm):
        level, label = 3, "LEVEL 3 — URGENT / IMMINENT FAILURE OR OVERTOPPING"
        reasons.append(f"Overflow failsafe={overflow}, clearance={dist} cm, piping={piping['piping_risk_level']}.")
        agencies = [
            "Protection Civile (Jendouba & Beja) — IMMEDIATE EVACUATION ORDER",
            "National Permanent Commission for Disaster Prevention (Tunis)",
            "DGBGTH Central Crisis Cell & Governor of Jendouba",
            "Fernana Hydro Plant & Boussalem Municipal Emergency Broadcast / Sirens",
        ]
        medjerda = "EMERGENCY: Activate Oued Ellil -> Fernana -> Boussalem inundation corridor evacuation; halt all upstream transfers into Sidi Salem."
    elif dist <= crit_cm or fog_class == 2 or fused_breach is not None or piping["piping_risk_level"] == "CRITICAL":
        level, label = 2, "LEVEL 2 — DEVELOPING EMERGENCY / POTENTIAL FAILURE"
        if dist <= crit_cm:
            reasons.append(f"Current clearance ({dist} cm) breached critical limit ({crit_cm} cm).")
        if fused_breach is not None:
            reasons.append(f"24-step Weather-Fused Cloud v3.2 projects critical breach ({fused_min} cm at {fused_breach}).")
        if piping["piping_risk_level"] == "CRITICAL":
            reasons.append("ICOLD Bulletin 164 Piping Risk reached CRITICAL.")
        agencies = [
            "DGBGTH Jendouba Regional Subdivision & Dam Safety Engineer",
            "Protection Civile Jendouba & Beja (Pre-Alert Standby)",
            "CRDA Jendouba & Medjerda Basin Dispatch (Bouhertma / Sidi Salem)",
        ]
        medjerda = "COORDINATE MEDJERDA CASCADE: Suspend inter-dam transfers from Beni M'Tir & Bouhertma toward Sidi Salem to avoid compounding flood peak at Boussalem; execute ramped pre-release."
    elif dist <= WARNING_CLEARANCE_CM or fog_class in (1, 3) or piping["piping_risk_level"] in ("WATCH", "ELEVATED") or float(weather.get("precip_next_6h_mm") or 0) >= 15.0:
        level, label = 1, "LEVEL 1 — UNUSUAL EVENT / EARLY WARNING VIGILANCE"
        if fog_class == 3:
            reasons.append("Fog M6 isolated a Class-3 hardware fault — requires immediate instrument verification.")
        if dist <= WARNING_CLEARANCE_CM:
            reasons.append(f"Clearance ({dist} cm) entered warning zone (<= {WARNING_CLEARANCE_CM} cm).")
        if float(weather.get("precip_next_6h_mm") or 0) >= 15.0:
            reasons.append(f"Heavy Open-Meteo precipitation forecast ({weather.get('precip_next_6h_mm')} mm / 6h).")
        if piping["piping_risk_level"] in ("WATCH", "ELEVATED"):
            reasons.append(f"ICOLD Piping Index at {piping['piping_risk_level']}.")
        agencies = [
            "DGBGTH Jendouba Dam Operations & Auscultation Team",
            "ONAGRI Daily Dam Observatory Log",
            "Fernana Hydro Intake Operator (Advisory)",
        ]
        medjerda = "VIGILANCE: Increase auscultation & telemetry cadence; keep Fernana intake and Bouhertma dispatch informed."
    else:
        level, label = 0, "LEVEL 0 — NORMAL CONSERVATION OPERATION"
        reasons.append(f"Clearance ({dist} cm), 24-step weather-fused minimum ({fused_min} cm), and piping index ({piping['piping_risk_level']}) all nominal.")
        agencies = ["ONAGRI Routine Daily Reporting (Situation des Barrages)"]
        medjerda = "NOMINAL: Maintain standard Medjerda-Cap Bon potable supply & seasonal conservation releases."

    return {
        "standard_reference": "ICOLD Bulletins 154 & 204 | Tunisia DGBGTH / ONAGRI Medjerda EAP",
        "eap_level": level,
        "eap_label": label,
        "trigger_reasons": reasons,
        "mandatory_notifications": agencies,
        "medjerda_cascade_directive": medjerda,
        "piping_risk_level": piping["piping_risk_level"],
        "weather_fused_min_clearance_cm": fused_min,
        "weather_fused_breach_step": fused_breach,
    }


def _compute_drought_allocation(state: dict[str, Any], weather: dict[str, Any], month: int | None = None) -> dict[str, Any]:
    m = month if (month is not None and 1 <= month <= 12) else datetime.now(timezone.utc).month
    rule = SEASONAL_RULE_CURVE[m]
    dist = float(state.get("distance_cm") if state.get("distance_cm") is not None else 28.0)
    tds = float(state.get("tds_voltage") if state.get("tds_voltage") is not None else 1.1)
    fill_pct, vol_mm3 = _fill_and_volume(dist)
    deviation = round(fill_pct - rule["target_fill_pct"], 1)

    if fill_pct > rule["flood_cap_pct"]:
        tier = "SURPLUS_FLOOD_BUFFER_EXCEEDED"
        allocation = {
            "potable_water_tunis_jendouba": "100% Full Supply",
            "environmental_flow_oued_ellil": "100% + Controlled Flood Attenuation",
            "lower_medjerda_irrigation": "100% + Surplus Transfer Allowed",
            "fernana_hydropower": "MAX TURBINING (Pre-Release Generation)",
        }
    elif fill_pct >= rule["target_fill_pct"] - 10:
        tier = "BALANCED_CONSERVATION"
        allocation = {
            "potable_water_tunis_jendouba": "100% Priority Supply (Medjerda-Cap Bon)",
            "environmental_flow_oued_ellil": "100% Minimum Ecological Flow",
            "lower_medjerda_irrigation": "100% Scheduled Seasonal Quota",
            "fernana_hydropower": "Nominal Peak-Demand Dispatch",
        }
    elif fill_pct >= rule["drought_floor_pct"]:
        tier = "ONAGRI_WATER_STRESS_WATCH"
        allocation = {
            "potable_water_tunis_jendouba": "100% Protected Priority",
            "environmental_flow_oued_ellil": "100% Mandatory Minimum",
            "lower_medjerda_irrigation": "REDUCED 70% Quota (Restrict water-intensive crops)",
            "fernana_hydropower": "RESTRICTED (Run-of-release only, no extra drawdown)",
        }
    else:
        tier = "SEVERE_DROUGHT_RATIONING"
        allocation = {
            "potable_water_tunis_jendouba": "STRICT PRIORITY ONLY (SONEDE Potable Reserve)",
            "environmental_flow_oued_ellil": "Minimum Ecological Survival Flow",
            "lower_medjerda_irrigation": "SUSPENDED / Emergency Tree-Crop Only",
            "fernana_hydropower": "SUSPENDED (Preserve dead-storage head)",
        }

    water_quality = "HIGH_SALINITY_OR_TURBIDITY_WARNING" if tds >= 2.3 else ("MODERATE" if tds >= 1.8 else "GOOD_POTABLE_GRADE")
    return {
        "standard_reference": "USACE Seasonal Rule Curve & Tunisia ONAGRI Water Security Framework",
        "month": m,
        "seasonal_regime": rule["regime"],
        "current_fill_pct": fill_pct,
        "equivalent_volume_mm3": vol_mm3,
        "capacity_mm3": BENI_MTIR_CAPACITY_MM3,
        "rule_curve_target_pct": rule["target_fill_pct"],
        "rule_curve_flood_cap_pct": rule["flood_cap_pct"],
        "rule_curve_drought_floor_pct": rule["drought_floor_pct"],
        "deviation_from_rule_curve_pct": deviation,
        "onagri_stress_tier": tier,
        "tds_water_quality": water_quality,
        "precip_next_24h_mm": weather.get("precip_next_24h_mm", weather.get("precip_next_6h_mm", 0.0)),
        "priority_allocation_plan": allocation,
    }


def _simulate_what_if(state: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    p6 = float(args.get("precip_next_6h_mm", 45.0))
    p24 = float(args["precip_next_24h_mm"]) if args.get("precip_next_24h_mm") is not None else p6
    prob = int(args.get("rain_probability_pct", 90))
    proposed_valve = int(args.get("proposed_valve_pct", 60))
    curr_valve = int(state.get("valve_opening_pct") if state.get("valve_opening_pct") is not None else 0)
    curr_soil = float(state.get("soil_raw") if state.get("soil_raw") is not None else 2200.0)
    crit_cm = float(state.get("critical_clearance_cm") or CRITICAL_CLEARANCE_CM)

    sim_weather = build_weather_override(
        precip_next_6h_mm=p6,
        precip_next_24h_mm=p24,
        rain_probability_pct=prob,
        temperature_c=13.0,
    )

    dist_ai = _as_float_list(state.get("prediction_distance"))
    flow_ai = _as_float_list(state.get("prediction_flow_rate"))
    soil_ai = _as_float_list(state.get("prediction_soil_raw"))

    # If live forecaster loaded and stored horizon < 24, generate fresh stateless 24-step baseline from current state
    if forecaster.loaded and len(dist_ai) < 24:
        d0 = float(state.get("distance_cm") or 22.0)
        f0 = float(state.get("flow_rate_l_min") or 15.0)
        r0 = float(state.get("rain_raw") or 0.0)
        t0 = float(state.get("tds_voltage") or 1.2)
        risk = min(2, max(0, int(state.get("fog_class_id") or 0)))
        win = np.tile(np.array([f0, d0, r0, curr_soil, t0, max(0.0, 40.0 - d0), r0 * 6.0], dtype=np.float32), (36, 1))
        preds = forecaster.predict_horizon(win, layer2_risk=risk)
        dist_ai, flow_ai, soil_ai = preds["distance"], preds["flow"], preds["soil"]

    do_nothing = fuse_weather_with_forecast(
        dist_ai=dist_ai, flow_ai=flow_ai, soil_ai=soil_ai,
        current_soil_raw=curr_soil, weather=sim_weather,
        critical_clearance_cm=crit_cm, empirical_dist_mae=forecaster.empirical_dist_mae,
    )

    # Model pre-release hydraulic relief (+cm clearance saved & +L/min downstream discharge) across 24 steps
    valve_delta = proposed_valve - curr_valve
    n = len(do_nothing["prediction_distance"])
    pre_dist: list[float] = []
    pre_flow: list[float] = []
    cum_relief = 0.0
    for i in range(n):
        # Controlled release builds storage buffer over time (capped physically)
        cum_relief += 0.011 * valve_delta * (0.94**i)
        pre_dist.append(round(max(0.0, min(40.0, do_nothing["prediction_distance"][i] + cum_relief)), 2))
        pre_flow.append(round(max(0.0, min(1000.0, do_nothing["prediction_flow_rate"][i] + max(0.0, 0.85 * valve_delta))), 2))

    min_dn = min(do_nothing["prediction_distance"]) if n else 0.0
    min_pre = min(pre_dist) if n else 0.0
    pre_breach_idx = next((i for i, d in enumerate(pre_dist) if d <= crit_cm), None)
    pre_breach = f"t+{pre_breach_idx + 1}" if pre_breach_idx is not None else None
    drawdown_check = _compute_rapid_drawdown(state, target_valve_pct=proposed_valve)

    return {
        "persisted": False,
        "standard_reference": "ICOLD Bulletin 204 Operational Decision Support System (24-Step What-If)",
        "simulated_weather": {
            "precip_next_6h_mm": sim_weather["precip_next_6h_mm"],
            "precip_next_24h_mm": sim_weather["precip_next_24h_mm"],
            "rain_probability_pct": sim_weather["rain_probability_pct"],
            "runoff_coefficient": do_nothing["runoff_coefficient"],
        },
        "strategy_a_do_nothing": {
            "valve_pct": curr_valve,
            "min_clearance_cm": min_dn,
            "breach_step": do_nothing["breach_step"],
            "prediction_distance": do_nothing["prediction_distance"],
            "peak_discharge_l_min": max(do_nothing["prediction_flow_rate"]) if n else 0.0,
        },
        "strategy_b_pre_release": {
            "valve_pct": proposed_valve,
            "min_clearance_cm": min_pre,
            "breach_step": pre_breach,
            "prediction_distance": pre_dist,
            "peak_discharge_l_min": max(pre_flow) if n else 0.0,
        },
        "comparison": {
            "clearance_saved_cm": round(min_pre - min_dn, 2),
            "breach_prevented": (do_nothing["breach_step"] is not None) and (pre_breach is None),
            "rapid_drawdown_status": drawdown_check["stability_status"],
            "recommended_ramping_steps": len(drawdown_check["ramping_schedule"]),
            "boussalem_peak_shaving_note": (
                "Pre-release creates safe flood-attenuation headroom before storm peak arrives; apply stepwise ramping to avoid downstream flashiness at Boussalem."
                if valve_delta > 0
                else "No additional pre-release simulated."
            ),
        },
    }


@router.post("/mcp")
def mcp_handler(req: McpRequest):
    if req.method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "civilea-dam-mcp", "version": "2.0.0"},
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
            },
        }

    # --- RESOURCES (MCP 2024-11-05) ---
    if req.method == "resources/list":
        return {"jsonrpc": "2.0", "id": req.id, "result": {"resources": MCP_RESOURCES}}

    if req.method == "resources/read":
        uri = req.params.get("uri")
        if uri == "civilea://dam/beni-mtir/profile":
            data = {
                "name": "Barrage Beni M'Tir",
                "river": "Oued Ellil (Medjerda Basin)",
                "governorate": "Jendouba, Tunisia",
                "coordinates": {"lat": BENI_MTIR_LAT, "lon": BENI_MTIR_LON},
                "storage_capacity_mm3": BENI_MTIR_CAPACITY_MM3,
                "hydropower_station": "Fernana Hydroelectric Plant",
                "downstream_cascade": ["Oued Ellil", "Fernana", "Boussalem Floodplain", "Sidi Salem Dam (650M m3)", "Medjerda-Cap Bon Canal"],
                "governing_authorities": ["DGBGTH (Ministry of Agriculture)", "ONAGRI", "CRDA Jendouba", "SONEDE"],
                "prototype_twin_scaling": {"max_clearance_cm": 40.0, "warning_cm": WARNING_CLEARANCE_CM, "critical_cm": CRITICAL_CLEARANCE_CM},
            }
        elif uri == "civilea://standards/icold-dgbgth-eap":
            data = {
                "standards": [
                    "ICOLD Bulletin 154: Dam Safety Management — Operational Phase",
                    "ICOLD Bulletin 164: Internal Erosion of Existing Dams, Dikes and Levees",
                    "ICOLD Bulletin 204: Flood Risk Assessment & Operational Decision Support",
                    "USACE ER 1110-2-1156: Safety of Dams — Policy, Rule Curves & Gate Ramping",
                    "WMO Flash Flood Guidance System (FFGS) & NWP Hydrological Coupling",
                    "Tunisia DGBGTH / ONAGRI Medjerda Flood & Drought Operating Protocol",
                ],
                "eap_levels": {
                    "0": "Normal Conservation — ONAGRI daily logging",
                    "1": "Unusual Event / Vigilance — DGBGTH Jendouba + Auscultation team + Fernana advisory",
                    "2": "Developing Emergency — Protection Civile Jendouba/Beja + CRDA + Halt Bouhertma/Beni M'Tir transfers to Sidi Salem",
                    "3": "Imminent Failure / Overtopping — Public sirens + Immediate evacuation of Oued Ellil / Boussalem corridor",
                },
                "rapid_drawdown_min_fos": 1.30,
                "max_single_step_valve_ramp_pct": 20,
            }
        elif uri == "civilea://dam/beni-mtir/seasonal-rule-curve":
            data = {"dam": "Barrage Beni M'Tir", "monthly_rule_curve": SEASONAL_RULE_CURVE}
        else:
            return {"jsonrpc": "2.0", "id": req.id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}
        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "result": {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}]},
        }

    # --- PROMPTS (MCP 2024-11-05) ---
    if req.method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req.id, "result": {"prompts": MCP_PROMPTS}}

    if req.method == "prompts/get":
        name = req.params.get("name")
        args = req.params.get("arguments", {}) or {}
        if name == "daily_dgbgth_briefing":
            sid = args.get("station_id", "0")
            msg = (
                f"Generate the daily DGBGTH / ONAGRI operational shift briefing for Barrage Beni M'Tir (station_id={sid}). "
                "Call get_dam_status, get_beni_mtir_weather, get_sensor_health, and evaluate_drought_water_allocation, "
                "then report storage in million m3, rule-curve deviation, 24-step Cloud v3.2 horizon confidence zones, "
                "and any sensor maintenance items."
            )
        elif name == "storm_crisis_decision":
            p6 = args.get("precip_next_6h_mm", 45)
            v = args.get("proposed_valve_pct", 60)
            msg = (
                f"Execute an ICOLD Bulletin 204 storm crisis evaluation for an incoming {p6} mm / 6h storm over Beni M'Tir "
                f"with candidate sluice opening {v}%. Call simulate_what_if_scenario, check_rapid_drawdown_stability, "
                "evaluate_eap_emergency_level, and recommend_sluice_action. State clearly whether pre-release prevents a 12 cm breach, "
                "give the safe USACE gate ramping schedule, and list mandatory Tunisian DGBGTH/Protection Civile notifications."
            )
        elif name == "icold_piping_audit":
            sid = args.get("station_id", "0")
            msg = (
                f"Perform an ICOLD Bulletin 164 internal erosion & seepage safety audit for station_id={sid}. "
                "Call assess_internal_erosion_piping and get_sensor_health, distinguish physical seepage indicators from "
                "Fog M6 Class-3 sensor faults, and produce a prioritized field inspection checklist for the downstream toe."
            )
        else:
            return {"jsonrpc": "2.0", "id": req.id, "error": {"code": -32602, "message": f"Unknown prompt: {name}"}}
        return {
            "jsonrpc": "2.0",
            "id": req.id,
            "result": {
                "description": f"CIVILEA guided operational prompt: {name}",
                "messages": [{"role": "user", "content": {"type": "text", "text": msg}}],
            },
        }

    # --- TOOLS (MCP 2024-11-05) ---
    if req.method == "tools/list":
        return {"jsonrpc": "2.0", "id": req.id, "result": {"tools": MCP_TOOLS}}

    if req.method == "tools/call":
        tool_name = req.params.get("name")
        args = req.params.get("arguments", {}) or {}
        try:
            result = _execute_mcp_tool(str(tool_name), args)
        except KeyError:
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

    # --- EXTERNAL GEMINI LLM GROUNDED ON MCP TOOLS ---
    if req.method == "assistant/ask":
        question = str(req.params.get("question", "")).strip()
        if not question:
            return {"jsonrpc": "2.0", "id": req.id, "error": {"code": -32602, "message": "Missing question parameter"}}
        station_id = str(req.params.get("station_id", DEFAULT_STATION_ID))
        prev_id = req.params.get("previous_interaction_id")
        chat_res = ask_gemini_with_mcp(
            question=question,
            mcp_tools=MCP_TOOLS,
            tool_executor=_execute_mcp_tool,
            station_id=station_id,
            previous_interaction_id=str(prev_id) if prev_id else None,
        )
        return {"jsonrpc": "2.0", "id": req.id, "result": chat_res}

    return {
        "jsonrpc": "2.0",
        "id": req.id,
        "error": {"code": -32601, "message": f"Unsupported method: {req.method}"},
    }


def _execute_mcp_tool(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic single-source executor shared by JSON-RPC tools/call and Gemini LLM tool loop."""
    station_id = str(args.get("station_id", DEFAULT_STATION_ID))

    if tool_name == "get_dam_status":
        state = db.get_latest_dashboard_state(station_id)
        weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
        dist = float(state.get("distance_cm") or 28.0)
        fill_pct, vol_mm3 = _fill_and_volume(dist)
        fused = fuse_weather_with_forecast(
            dist_ai=_as_float_list(state.get("prediction_distance")),
            flow_ai=_as_float_list(state.get("prediction_flow_rate")),
            soil_ai=_as_float_list(state.get("prediction_soil_raw")),
            current_soil_raw=float(state.get("soil_raw") if state.get("soil_raw") is not None else 2550.0),
            weather=weather,
            critical_clearance_cm=float(state.get("critical_clearance_cm") or CRITICAL_CLEARANCE_CM),
            empirical_dist_mae=forecaster.empirical_dist_mae,
        )
        return {
            **state,
            "fill_pct": fill_pct,
            "beni_mtir_equivalent_mm3": vol_mm3,
            "weather_summary": weather,
            "weather_fused_forecast": fused,
        }
    if tool_name == "get_beni_mtir_weather":
        return _resolve_weather_from_args(args)
    if tool_name == "get_sensor_health":
        return db.fetch_sensors(station_id)
    if tool_name == "assess_internal_erosion_piping":
        state = db.get_latest_dashboard_state(station_id)
        return _compute_piping_assessment(state)
    if tool_name == "check_rapid_drawdown_stability":
        state = db.get_latest_dashboard_state(station_id)
        target_v = int(args.get("target_valve_pct", 75))
        dur = float(args.get("duration_hours", 6.0))
        return _compute_rapid_drawdown(state, target_valve_pct=target_v, duration_hours=dur)
    if tool_name == "evaluate_eap_emergency_level":
        state = db.get_latest_dashboard_state(station_id)
        weather = _resolve_weather_from_args(args)
        return _compute_eap_level(state, weather)
    if tool_name == "evaluate_drought_water_allocation":
        state = db.get_latest_dashboard_state(station_id)
        weather = fetch_open_meteo(BENI_MTIR_LAT, BENI_MTIR_LON)
        month_arg = int(args["month"]) if args.get("month") is not None else None
        return _compute_drought_allocation(state, weather, month=month_arg)
    if tool_name == "simulate_what_if_scenario":
        state = db.get_latest_dashboard_state(station_id)
        return _simulate_what_if(state, args)
    if tool_name == "recommend_sluice_action":
        state = db.get_latest_dashboard_state(station_id)
        weather = _resolve_weather_from_args(args)
        eap = _compute_eap_level(state, weather)
        drought = _compute_drought_allocation(state, weather)
        dist = float(state.get("distance_cm") or 28.0)

        if eap["eap_level"] >= 3:
            valve, urgency = 80, "EAP_LEVEL_3_CRITICAL"
        elif eap["eap_level"] == 2:
            valve, urgency = 65, "EAP_LEVEL_2_PROACTIVE_RELEASE"
        elif eap["eap_level"] == 1:
            valve, urgency = 45, "EAP_LEVEL_1_VIGILANCE"
        elif drought["onagri_stress_tier"] in ("ONAGRI_WATER_STRESS_WATCH", "SEVERE_DROUGHT_RATIONING"):
            valve, urgency = 10, "DROUGHT_CONSERVATION"
        else:
            valve, urgency = 20, "NOMINAL"

        drawdown = _compute_rapid_drawdown(state, target_valve_pct=valve)
        return {
            "station_id": station_id,
            "urgency": urgency,
            "eap_level": eap["eap_level"],
            "recommended_valve_pct": valve,
            "rationale": f"{eap['eap_label']} (dist={dist} cm, fused_min={eap['weather_fused_min_clearance_cm']} cm, breach={eap['weather_fused_breach_step']}, ONAGRI={drought['onagri_stress_tier']}). {drawdown['engineering_advice']}",
            "ramping_schedule": drawdown["ramping_schedule"],
            "medjerda_cascade_directive": eap["medjerda_cascade_directive"],
            "mandatory_notifications": eap["mandatory_notifications"],
            "piping_risk_level": eap["piping_risk_level"],
            "rule_curve_status": drought["onagri_stress_tier"],
        }
    raise KeyError(tool_name)


@router.post("/mcp/chat")
def mcp_gemini_chat(req: McpChatRequest):
    """Natural-language operator Q&A powered by Gemini LLM strictly grounded on CIVILEA's 9 MCP tools."""
    return ask_gemini_with_mcp(
        question=req.question,
        mcp_tools=MCP_TOOLS,
        tool_executor=_execute_mcp_tool,
        station_id=req.station_id,
        previous_interaction_id=req.previous_interaction_id,
    )
