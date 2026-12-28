import json
from fastapi.testclient import TestClient
import app as dam_app
from services.weather import build_weather_override, fuse_weather_with_forecast

client = TestClient(dam_app.app)


def test_home_endpoint():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "3.4.0"
    assert body["horizon_steps"] == 24
    assert body["mcp_capabilities"] == {"tools": 9, "resources": 3, "prompts": 3}


def test_v33_persistence_endpoints():
    # Station config GET & PATCH (works with or without live DB)
    s_res = client.get("/station/0")
    assert s_res.status_code == 200
    assert s_res.json()["station_id"] == "0"

    p_res = client.patch("/station/0", json={"critical_clearance_cm": 12.0, "warning_clearance_cm": 22.0})
    assert p_res.status_code == 200

    # Actions list + status update endpoint
    a_list = client.get("/actions?station_id=0&limit=10")
    assert a_list.status_code == 200
    assert "actions" in a_list.json()

    # Events & read-all endpoints
    e_list = client.get("/events?station_id=0&limit=20")
    assert e_list.status_code == 200
    assert "events" in e_list.json() and "unread_count" in e_list.json()

    r_all = client.post("/events/read-all?station_id=0")
    assert r_all.status_code == 200

    # Real archive telemetry history & expert historical analytics endpoints
    h_res = client.get("/telemetry/history?station_id=0&limit=24")
    assert h_res.status_code == 200
    assert "records" in h_res.json()

    ha_res = client.get("/analytics/history?station_id=0&range=all")
    assert ha_res.status_code == 200
    ha_body = ha_res.json()
    assert "records" in ha_body and "class_distribution" in ha_body and "expert_verdict" in ha_body


def test_scs_weather_fusion_24_steps():
    base_d = [round(22.0 - 0.08 * i, 2) for i in range(24)]
    base_f = [10.0] * 24
    base_s = [2500.0] * 24

    sunny = build_weather_override(precip_next_6h_mm=0.0, rain_probability_pct=0, temperature_c=18.0)
    f_sun = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=2500.0, weather=sunny)
    assert len(f_sun["prediction_distance"]) == 24
    assert f_sun["prediction_distance"] == base_d
    assert len(f_sun["distance_lower"]) == 24 and len(f_sun["distance_upper"]) == 24
    # Confidence band must expand monotonically from t+1 to t+24
    w0 = f_sun["distance_upper"][0] - f_sun["distance_lower"][0]
    w23 = f_sun["distance_upper"][23] - f_sun["distance_lower"][23]
    assert w23 > w0 * 10

    storm = build_weather_override(precip_next_6h_mm=45.0, rain_probability_pct=95, temperature_c=12.0)
    f_dry = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=3700.0, weather=storm)
    f_wet = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=1000.0, weather=storm)
    assert f_wet["prediction_distance"][5] < f_dry["prediction_distance"][5] < base_d[5]


def test_weather_preview_24_steps():
    if not dam_app.forecaster.loaded:
        return
    calm_row = [0.0, 29.7, 0.0, 2550.0, 1.1, 10.3, 0.0]
    res = client.post(
        "/forecast/weather-preview",
        json={
            "sequence": calm_row * 36,
            "layer2_risk": 0,
            "weather_override": {"precip_next_6h_mm": 45.0, "rain_probability_pct": 95, "temperature_c": 12.0},
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["horizon_steps"] == 24
    assert len(body["pure_ai_forecast"]["prediction_distance"]) == 24
    assert len(body["weather_fused_forecast"]["prediction_distance"]) == 24
    assert body["weather_fused_forecast"]["max_clearance_delta_cm"] < -2.0


def test_mcp_v2_full_protocol():
    # Tools (9)
    t_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()
    names = {t["name"] for t in t_res["result"]["tools"]}
    expected = {
        "get_dam_status", "get_beni_mtir_weather", "get_sensor_health",
        "assess_internal_erosion_piping", "check_rapid_drawdown_stability",
        "evaluate_eap_emergency_level", "evaluate_drought_water_allocation",
        "simulate_what_if_scenario", "recommend_sluice_action",
    }
    assert expected == names

    # Resources (3)
    r_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "resources/list"}).json()
    assert len(r_list["result"]["resources"]) == 3
    r_read = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "civilea://dam/beni-mtir/profile"}},
    ).json()
    assert "Beni M'Tir" in r_read["result"]["contents"][0]["text"]

    # Prompts (3)
    p_list = client.post("/mcp", json={"jsonrpc": "2.0", "id": 4, "method": "prompts/list"}).json()
    assert len(p_list["result"]["prompts"]) == 3
    p_get = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 5, "method": "prompts/get", "params": {"name": "storm_crisis_decision", "arguments": {"precip_next_6h_mm": 50}}},
    ).json()
    assert "ICOLD Bulletin 204" in p_get["result"]["messages"][0]["content"]["text"]

    # Call ICOLD / USACE / DGBGTH tools
    for tool_name, args in [
        ("assess_internal_erosion_piping", {"station_id": "0"}),
        ("check_rapid_drawdown_stability", {"station_id": "0", "target_valve_pct": 75}),
        ("evaluate_eap_emergency_level", {"station_id": "0", "override_precip_6h_mm": 50, "override_rain_prob_pct": 95}),
        ("evaluate_drought_water_allocation", {"station_id": "0", "month": 8}),
        ("simulate_what_if_scenario", {"station_id": "0", "precip_next_6h_mm": 50, "proposed_valve_pct": 65}),
        ("recommend_sluice_action", {"station_id": "0", "override_precip_6h_mm": 50, "override_rain_prob_pct": 95}),
    ]:
        c_res = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": tool_name, "arguments": args}},
        )
        assert c_res.status_code == 200, tool_name
        parsed = json.loads(c_res.json()["result"]["content"][0]["text"])
        assert isinstance(parsed, dict) and len(parsed) > 2, tool_name


def test_constellation_schema_and_gemini_mcp_chat():
    import database as db
    from datetime import datetime, timezone

    # 1. Conformed dim_time attributes (Mediterranean winter wet vs summer dry)
    w = db.compute_dim_time_fields(datetime(2026, 1, 15, 14, 30, tzinfo=timezone.utc))
    assert w["time_id"] == 202601151430 and w["season"] == "Winter" and w["is_wet_season"] is True
    s = db.compute_dim_time_fields(datetime(2026, 7, 20, 9, 5, tzinfo=timezone.utc))
    assert s["time_id"] == 202607200905 and s["season"] == "Summer" and s["is_wet_season"] is False

    # 2. Plain degenerate event_batch_id (no fact-to-fact FK dependency)
    b1, b2 = db.make_event_batch_id("0"), db.make_event_batch_id("0")
    assert b1.startswith("b-0-") and b1 != b2

    # 3. Seasonal filter on /analytics/history
    ha = client.get("/analytics/history?station_id=0&range=all&season=Winter")
    assert ha.status_code == 200
    assert ha.json()["season_filter"] == "Winter"
    assert "seasonal_distribution" in ha.json()

    # 4. External Gemini LLM + MCP grounded chat endpoint (/mcp/chat & JSON-RPC assistant/ask)
    chat = client.post("/mcp/chat", json={"question": "Check internal erosion piping risk", "station_id": "0"})
    assert chat.status_code == 200
    cbody = chat.json()
    assert cbody["grounded"] is True
    assert "assess_internal_erosion_piping" in cbody["tools_called"]
    assert len(cbody["answer"]) > 10

    rpc_ask = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 99, "method": "assistant/ask", "params": {"question": "What if a 60 mm storm hits with 65% gate opening?", "station_id": "0"}},
    )
    assert rpc_ask.status_code == 200
    rbody = rpc_ask.json()["result"]
    assert rbody["grounded"] is True and "simulate_what_if_scenario" in rbody["tools_called"]


if __name__ == "__main__":
    test_home_endpoint()
    test_v33_persistence_endpoints()
    test_scs_weather_fusion_24_steps()
    test_weather_preview_24_steps()
    test_mcp_v2_full_protocol()
    test_constellation_schema_and_gemini_mcp_chat()
    print("ALL_BACKEND_V3_4_CONSTELLATION_GEMINI_MCP_TESTS_PASSED")
