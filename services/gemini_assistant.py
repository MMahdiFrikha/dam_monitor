"""External Gemini LLM assistant strictly grounded on CIVILEA's 9 deterministic MCP tools
and ICOLD / USACE / DGBGTH / ONAGRI dam safety resources using the official google-genai SDK.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from config import DEFAULT_STATION_ID, GEMINI_API_KEY, GEMINI_MODEL

SYSTEM_INSTRUCTION = """You are the CIVILEA Dam Safety Operations Assistant for Barrage Beni M'Tir (Jendouba, Tunisia; 73M m3 design capacity, ~60M m3 effective 2026 storage, Oued Ellil -> Fernana -> Bouhertma -> Boussalem -> Sidi Salem Medjerda cascade).

STRICT GROUNDING RULES:
1. NEVER invent, guess, or estimate live sensor telemetry, storage volumes, forecast clearance values, rainfall totals, or EAP alert levels. ALWAYS call the provided MCP tools first to obtain verified live numbers.
2. Base every engineering recommendation strictly on the returned MCP tool outputs and the embedded ICOLD Bulletins 154/164/204, USACE EM 1110-2-1902 (FoS >= 1.30) & ER 1110-2-1156 (<= 20%/hr gate ramp), WMO FFGS, and DGBGTH / ONAGRI rules.
3. CIVILEA operates as an advisory BI Digital Shadow: NEVER claim you physically opened or actuated a spillway gate. Always state that final gate actions require human engineer approval.
4. Keep answers clear, concise, and structured for a dam safety operator (headline verdict, key figures from tools, concrete next steps)."""


def _build_gemini_tools(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert CIVILEA MCP tool definitions to Gemini Interactions API FunctionParam dicts."""
    out: list[dict[str, Any]] = []
    for t in mcp_tools:
        out.append(
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            }
        )
    return out


def _deterministic_route(
    question: str,
    station_id: str,
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic fallback router when GEMINI_API_KEY is not configured or unavailable."""
    q = question.strip().lower()
    mm_match = re.search(r"(\d+(?:\.\d+)?)\s*mm", q)
    pct_match = re.search(r"(\d{1,3})\s*%", q)
    rain_mm = float(mm_match.group(1)) if mm_match else None
    valve_pct = min(100, max(0, int(pct_match.group(1)))) if pct_match else None

    if any(k in q for k in ("piping", "erosion", "seepage", "icold 164", "tds")):
        tname, args = "assess_internal_erosion_piping", {"station_id": station_id}
    elif any(k in q for k in ("drawdown", "ramp", "fos", "slope", "usace")):
        tname, args = "check_rapid_drawdown_stability", {
            "station_id": station_id,
            "target_valve_pct": valve_pct if valve_pct is not None else 70,
            "duration_hours": 6.0,
        }
    elif any(k in q for k in ("what if", "what-if", "simulat", "storm")) or rain_mm is not None:
        tname, args = "simulate_what_if_scenario", {
            "station_id": station_id,
            "precip_next_6h_mm": rain_mm if rain_mm is not None else 55.0,
            "rain_probability_pct": 90,
            "proposed_valve_pct": valve_pct if valve_pct is not None else 60,
        }
    elif any(k in q for k in ("eap", "emergency", "alert level", "dgbgth", "medjerda")):
        tname, args = "evaluate_eap_emergency_level", {"station_id": station_id}
    elif any(k in q for k in ("drought", "allocat", "onagri", "rule curve", "irrigat")):
        tname, args = "evaluate_drought_water_allocation", {"station_id": station_id}
    elif any(k in q for k in ("weather", "rain", "meteo", "temp")):
        tname, args = "get_beni_mtir_weather", {}
    elif any(k in q for k in ("sensor", "calibrat", "hardware", "health", "probe")):
        tname, args = "get_sensor_health", {"station_id": station_id}
    elif any(k in q for k in ("status", "volume", "level", "telemetry")):
        tname, args = "get_dam_status", {"station_id": station_id}
    else:
        tname, args = "recommend_sluice_action", {"station_id": station_id}

    res = tool_executor(tname, args)
    summary = (
        res.get("rationale")
        or res.get("engineering_advice")
        or res.get("summary")
        or f"Executed deterministic MCP tool `{tname}` for station {station_id}."
    )
    return {
        "answer": str(summary),
        "mode": "deterministic_mcp_fallback",
        "model": None,
        "grounded": True,
        "tools_called": [tname],
        "tool_results": [{"tool": tname, "arguments": args, "result": res}],
        "interaction_id": None,
    }


def ask_gemini_with_mcp(
    question: str,
    mcp_tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    station_id: str = DEFAULT_STATION_ID,
    previous_interaction_id: str | None = None,
    max_tool_rounds: int = 4,
) -> dict[str, Any]:
    """Answer an operator question via Gemini Interactions API grounded strictly on CIVILEA MCP tools."""
    if not GEMINI_API_KEY:
        return _deterministic_route(question, station_id, tool_executor)

    try:
        from google import genai  # official google-genai SDK (>= 3.8.0)
    except Exception:
        return _deterministic_route(question, station_id, tool_executor)

    client = genai.Client(api_key=GEMINI_API_KEY)
    gemini_tools = _build_gemini_tools(mcp_tools)
    tools_called: list[str] = []
    tool_results: list[dict[str, Any]] = []

    try:
        create_kwargs: dict[str, Any] = {
            "model": GEMINI_MODEL,
            "input": f"[station_id={station_id}] {question}",
            "system_instruction": SYSTEM_INSTRUCTION,
            "tools": gemini_tools,
        }
        if previous_interaction_id:
            create_kwargs["previous_interaction_id"] = previous_interaction_id

        interaction = client.interactions.create(**create_kwargs)

        for _ in range(max_tool_rounds):
            steps = getattr(interaction, "steps", None) or []
            fn_calls = [s for s in steps if getattr(s, "type", None) == "function_call"]
            if not fn_calls:
                break

            result_steps: list[dict[str, Any]] = []
            for call in fn_calls:
                cname = getattr(call, "name", "")
                cargs = dict(getattr(call, "arguments", None) or {})
                if "station_id" not in cargs and cname != "get_beni_mtir_weather":
                    cargs["station_id"] = station_id
                try:
                    out = tool_executor(cname, cargs)
                    is_err = False
                except Exception as exc:
                    out = {"error": str(exc)}
                    is_err = True
                tools_called.append(cname)
                tool_results.append({"tool": cname, "arguments": cargs, "result": out})
                result_steps.append(
                    {
                        "type": "function_result",
                        "call_id": getattr(call, "id", cname),
                        "name": cname,
                        "result": json.dumps(out, default=str),
                        "is_error": is_err,
                    }
                )

            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                previous_interaction_id=interaction.id,
                system_instruction=SYSTEM_INSTRUCTION,
                tools=gemini_tools,
                input=result_steps,
            )

        answer_text = (getattr(interaction, "output_text", None) or "").strip()
        if not answer_text:
            return _deterministic_route(question, station_id, tool_executor)

        return {
            "answer": answer_text,
            "mode": "gemini_mcp_grounded",
            "model": GEMINI_MODEL,
            "grounded": True,
            "tools_called": tools_called,
            "tool_results": tool_results,
            "interaction_id": getattr(interaction, "id", None),
        }
    except Exception as err:
        fallback = _deterministic_route(question, station_id, tool_executor)
        fallback["gemini_warning"] = str(err)
        return fallback
