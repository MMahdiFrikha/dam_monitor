import json
from fastapi.testclient import TestClient
import app as dam_app

client = TestClient(dam_app.app)


def test_home_endpoint():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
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


def test_predict_real_models():
    if not dam_app.models.loaded:
        return
    payload = {
        "sequence": [25.0, 0.0, 30.0, 4000.0, 2.2, 0.35, 0.0] * 36,
        "layer2_risk": 1,
        "station_id": "0",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert len(body["prediction_distance"]) == 6
    assert body["distance_model_used"] == "LightGBM"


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
    test_predict_real_models()
    test_mcp_tools_list_and_call()
    print("ALL_BACKEND_TESTS_PASSED")
