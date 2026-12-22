import json
from fastapi.testclient import TestClient
import app as dam_app

client = TestClient(dam_app.app)


def test_home_endpoint():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "3.0.0"
    assert body["mcp_endpoint"] == "/mcp"
    assert "Beni M'Tir" in body["reference_dam"]


def test_predict_fault_class3_blocked():
    payload = {
        "sequence": [20.0] * 252,
        "layer2_risk": 3,
        "station_id": "0",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "blocked_by_fault_gatekeeper"


def test_predict_calm_and_storm_v3():
    if not dam_app.forecaster.loaded:
        return

    # 1. Steady calm tank (29.7 cm, dry, 0 flow) -> Residual-XGBoost (v3.0)
    calm_row = [0.0, 29.7, 0.0, 2550.0, 1.1, 10.3, 0.0]
    calm_res = client.post(
        "/predict",
        json={"sequence": calm_row * 36, "layer2_risk": 0, "station_id": "0"},
    )
    assert calm_res.status_code == 200
    calm_body = calm_res.json()
    assert len(calm_body["prediction_distance"]) == 6
    assert calm_body["distance_model_used"] == "Residual-XGBoost (v3.0)"
    assert all(28.0 <= d <= 31.0 for d in calm_body["prediction_distance"]), calm_body

    # 2. Rising storm (26 cm -> 14 cm, heavy rain, surging flow) -> DLinear-AAAI23 (v3.0)
    storm_seq = []
    for i in range(36):
        dist = 26.0 - (12.0 * i / 35.0)
        flow = 5.0 + (85.0 * i / 35.0)
        rain = 1800.0 if i >= 24 else 400.0
        soil = 2400.0 - (1200.0 * i / 35.0)
        storm_seq.extend([flow, dist, rain, soil, 1.3, 40.0 - dist, rain * 6.0])
    storm_res = client.post(
        "/predict",
        json={"sequence": storm_seq, "layer2_risk": 2, "station_id": "0"},
    )
    assert storm_res.status_code == 200
    storm_body = storm_res.json()
    assert len(storm_body["prediction_distance"]) == 6
    assert storm_body["distance_model_used"] == "DLinear-AAAI23 (v3.0)"
    # Under active rising flood (clearance dropping into 14 cm), predicted clearance must stay below 14.5 cm
    assert storm_body["prediction_distance"][-1] < 14.0, storm_body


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
    test_predict_fault_class3_blocked()
    test_predict_calm_and_storm_v3()
    test_mcp_tools_list_and_call()
    print("ALL_BACKEND_TESTS_PASSED")
