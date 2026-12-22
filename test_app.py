import json
from fastapi.testclient import TestClient
import app as dam_app
from services.weather import build_weather_override, fuse_weather_with_forecast

client = TestClient(dam_app.app)


def test_home_endpoint():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "3.1.0"
    assert body["mcp_endpoint"] == "/mcp"
    assert "Beni M'Tir" in body["reference_dam"]


def test_scs_weather_fusion_physics():
    base_d = [22.0, 21.8, 21.6, 21.4, 21.2, 21.0]
    base_f = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    base_s = [2500.0, 2510.0, 2520.0, 2530.0, 2540.0, 2550.0]

    # 1. Zero rain (sunny 18 C) -> exact identity with Pure AI
    sunny = build_weather_override(precip_next_6h_mm=0.0, rain_probability_pct=0, temperature_c=18.0)
    f_sun = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=2500.0, weather=sunny)
    assert f_sun["prediction_distance"] == base_d
    assert f_sun["prediction_flow_rate"] == base_f
    assert f_sun["prediction_soil_raw"] == base_s
    assert f_sun["max_clearance_delta_cm"] == 0.0

    # 2. Extreme storm (45 mm / 95%): saturated soil MUST cause deeper surge drawdown than dry soil
    storm = build_weather_override(precip_next_6h_mm=45.0, rain_probability_pct=95, temperature_c=13.0)
    f_dry = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=3700.0, weather=storm)
    f_wet = fuse_weather_with_forecast(base_d, base_f, base_s, current_soil_raw=1000.0, weather=storm)
    assert f_wet["runoff_coefficient"] > f_dry["runoff_coefficient"]
    assert f_wet["prediction_distance"][-1] < f_dry["prediction_distance"][-1] < base_d[-1]
    assert f_wet["prediction_flow_rate"][-1] > f_dry["prediction_flow_rate"][-1] > base_f[-1]
    assert f_dry["prediction_soil_raw"][-1] < base_s[-1]


def test_predict_fault_class3_blocked():
    payload = {
        "sequence": [20.0] * 252,
        "layer2_risk": 3,
        "station_id": "0",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "blocked_by_fault_gatekeeper"


def test_weather_preview_stateless_and_override():
    if not dam_app.forecaster.loaded:
        return

    calm_row = [0.0, 29.7, 0.0, 2550.0, 1.1, 10.3, 0.0]
    res_sun = client.post(
        "/forecast/weather-preview",
        json={
            "sequence": calm_row * 36,
            "layer2_risk": 0,
            "weather_override": {"precip_next_6h_mm": 0.0, "rain_probability_pct": 0, "temperature_c": 18.0},
        },
    )
    assert res_sun.status_code == 200
    b_sun = res_sun.json()
    assert b_sun["persisted"] is False
    assert b_sun["distance_model_used"] == "Residual-XGBoost (v3.0)"
    assert b_sun["weather_context"]["is_override"] is True
    assert b_sun["pure_ai_forecast"]["prediction_distance"] == b_sun["weather_fused_forecast"]["prediction_distance"]

    res_storm = client.post(
        "/forecast/weather-preview",
        json={
            "sequence": calm_row * 36,
            "layer2_risk": 0,
            "weather_override": {"precip_next_6h_mm": 45.0, "rain_probability_pct": 95, "temperature_c": 12.0},
        },
    )
    assert res_storm.status_code == 200
    b_storm = res_storm.json()
    assert b_storm["weather_fused_forecast"]["prediction_distance"][-1] < b_storm["pure_ai_forecast"]["prediction_distance"][-1]
    assert b_storm["weather_fused_forecast"]["max_clearance_delta_cm"] < -2.0


def test_dashboard_latest_weather_override():
    res = client.get("/dashboard/latest?override_precip_6h_mm=45&override_rain_prob_pct=95&override_temp_c=12")
    assert res.status_code == 200
    body = res.json()
    assert body["weather"]["source"] == "test-override"
    assert body["weather"]["is_override"] is True
    assert body["weather_fused_forecast"]["enabled"] is True
    assert body["weather_fused_forecast"]["max_clearance_delta_cm"] < 0


def test_mcp_tools_list_and_call():
    list_res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_res.status_code == 200
    tools = list_res.json()["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"get_dam_status", "get_beni_mtir_weather", "get_sensor_health", "recommend_sluice_action"} <= names

    call_res = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_dam_status", "arguments": {"station_id": "0"}}},
    )
    assert call_res.status_code == 200
    text = call_res.json()["result"]["content"][0]["text"]
    parsed = json.loads(text)
    assert parsed["station_id"] == "0"


if __name__ == "__main__":
    test_home_endpoint()
    test_scs_weather_fusion_physics()
    test_predict_fault_class3_blocked()
    test_weather_preview_stateless_and_override()
    test_dashboard_latest_weather_override()
    test_mcp_tools_list_and_call()
    print("ALL_BACKEND_V3_1_TESTS_PASSED")
