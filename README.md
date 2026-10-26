# CIVILEA — Cloud Inference API & Model Service (`dam_monitor`)

> **Dedicated cloud-layer microservice** for the CIVILEA Dam Monitoring System, providing stateless, high-speed HTTP inference, feature normalization, and temporal sequence scaling for real-time hydrological risk assessment.

---

## 1. Architectural Motivation: Why Decouple `dam_monitor`?

The root CIVILEA repository hosts the complete end-to-end ecosystem: embedded C++ firmware for the ESP32, physical breadboard schematics, Edge Isolation Forest models, KNIME data pre-processing workflows, raw multi-gigabyte historical training datasets, and Fog orchestration scripts.

Deploying that monolithic repository directly to cloud hosting platforms like **Render** introduces severe deployment bottlenecks. Separating the serving layer into this standalone repository (`dam_monitor`) solves those operational constraints:

```
┌────────────────────────────────────────────────────────┐
│                   CIVILEA Monorepo                     │
│  • Raw Datasets (MB/GB)       • ESP32 C++ Firmware     │
│  • Training / KNIME Pipelines • Hardware Schematics    │
└──────────────────────────┬─────────────────────────────┘
                           │ Extracts trained weights
                           ▼
┌────────────────────────────────────────────────────────┐
│             dam_monitor (This Repository)              │
│  • Clean Inference Wrapper    • Lightweight Dependencies│
│  • Serialized JSON Artifacts  • Production Web Server  │
└──────────────────────────┬─────────────────────────────┘
                           │ Git Push
                           ▼
┌────────────────────────────────────────────────────────┐
│                   Render Cloud Web                     │
│  • Fast Dependency Resolution • Low Memory Footprint   │
│  • Instant Build & Cold-Start • Stateless Autoscaling  │
└────────────────────────────────────────────────────────┘

```

### Key Benefits of Decoupling for Render

| Metric | Monolithic Repository | Decoupled `dam_monitor` |
| --- | --- | --- |
| **Git Clone Overhead** | Heavy (includes Git LFS, datasets, CAD/hardware assets) | **Minimal (< a few MB)**: Only app code & model artifacts |
| **Render Build Time** | 5–10+ minutes (compiling heavy training libs, torch, CUDA) | **Under 60 seconds**: Installs only runtime inference packages |
| **Free-Tier Memory Cap** | High risk of hitting Render's 512 MB RAM limit during build | **Protected**: Strips training overhead to stay within limits |
| **Cold Start / Boot** | Slow dependency resolution and bulky image extraction | **Instant startup** with production WSGI/ASGI servers |
| **Separation of Concerns** | Tangled firmware, research, and production code | **Clean isolation**: The API serves inference as a microservice |

---

## 2. What This Repository Contains

This repository is stripped of training pipelines and focuses exclusively on **serving models in production**:

* **RESTful Inference Endpoints:** Exposes routes to receive real-time telemetry from the Fog gateway or frontend client.
* **Pre-trained Serialized Models:** Lightweight JSON/joblib artifacts (e.g., `queensland_master_xgboost.json`, `segura_flood_risk_xgboost.json`, LightGBM regressors).
* **Telemetry Transformation & Scaling:** Logic supporting continuous feature normalization and sequence windowing (e.g., 36 timesteps / 252 values) to match training distributions.
* **Production Deployment Config:** Configured with `render.yaml` / Procfile using production-ready servers (`uvicorn` or `gunicorn`).

---

## 3. Telemetry Input Specification

The API accepts continuous 5-dimensional environmental and hydrodynamic readings captured from the physical sensor array:

```json
{
  "tds_v": 1.45,
  "discharge_rate_Lmin": 142.3,
  "water_clearance_cm": 18.2,
  "rain_raw": 1280,
  "soil_raw": 2150
}

```

### Feature Dictionary

| Parameter | Type | Unit / Range | Hydrological Significance |
| --- | --- | --- | --- |
| `tds_v` | Float | $0.0 - 3.3\text{ V}$ | Water turbidity & sediment density (erosion/mudslide indicator) |
| `discharge_rate_Lmin` | Float | $\text{L/min}$ | Kinetic inflow speed measured via flow turbine interrupt |
| `water_clearance_cm` | Float | $\text{cm}$ | Distance from sensor to water level (calibrated via ultrasonic echo) |
| `rain_raw` | Integer | $0 - 4095$ (ADC) | Inverted precipitation intensity ($0$ = torrential rain, $4095$ = bone dry) |
| `soil_raw` | Integer | $0 - 4095$ (ADC) | Surrounding geological saturation and surface runoff capacity |

> **Note on Functional Safety:** Deterministic hardware safety overrides (such as the XKC-Y25-PNP float switch) are intentionally isolated from the ML input matrix to ensure the model focuses purely on predictive trend classification without learning mathematical shortcuts.

---

## 4. Output Response & Classification States

The service returns an immediate risk evaluation and multi-horizon trajectory:

```json
{
  "status": "success",
  "prediction": {
    "flood_risk_level": 1,
    "classification_label": "Warning",
    "confidence": 0.942,
    "anomaly_flag": false
  },
  "horizon_forecast": {
    "water_clearance_cm_t12": 15.4,
    "trend": "rising"
  }
}

```

* **Class 0 (Nominal / Safe):** Normal water clearance, stable baseline infiltration.
* **Class 1 (Warning):** Elevated inflow discharge, ground saturation, transitional swell.
* **Class 2 (Critical Surge):** Severe dam overtopping threat; triggers high-priority alert routing.
* **Class 3 (Hardware Fault / Outlier):** Isolates sensor noise, probe short-circuits, and ultrasonic ghost echoes from genuine flood events.

---

## 5. Local Setup & Execution

### Prerequisites

* Python 3.10+
* Virtual environment (`venv` or `conda`)

### 1. Clone & Enter Repository

```bash
git clone https://github.com/MMahdiFrikha/dam_monitor.git
cd dam_monitor

```

### 2. Configure Environment & Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

```

### 3. Run Local Server

```bash
# If using FastAPI / Uvicorn:
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# If using Flask / Gunicorn:
python app.py

```

### 4. Health Check

```bash
curl http://localhost:8000/health

```

---

## 6. Render Deployment Guide

To deploy this repository as a Web Service on [Render](https://render.com):

1. **Create Web Service:** Connect your GitHub account and select `MMahdiFrikha/dam_monitor`.
2. **Environment Configuration:**
* **Runtime:** `Python 3`
* **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
* **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT` *(or `gunicorn app:app -b 0.0.0.0:$PORT` depending on your WSGI file)*


3. **Instance Type:** Free or Starter tier (requires minimal memory due to the isolated inference scope).
4. **Deploy:** Push changes to `main` to trigger automated CI/CD builds on Render.

---

## 7. Related Ecosystem Repositories

* **CIVILEA Master Architecture:** End-to-end system design, ESP32 firmware, 3-tier Edge–Fog–Cloud topology, and offline KNIME model training pipelines.
