from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import DATABASE_URL, REFERENCE_DAM_NAME
from routers import dashboard, mcp, predict
from services.forecaster import forecaster

app = FastAPI(
    title="CIVILEA Cloud Forecaster & Dam Intelligence API",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router)
app.include_router(dashboard.router)
app.include_router(mcp.router)


@app.get("/", tags=["Health"])
def home():
    return {
        "status": "CIVILEA Cloud Forecaster running",
        "version": "3.1.0",
        "forecaster_bundle": "v3.1-pickle-free (Residual-XGB + DLinear + L1-Flow + SCS Weather Fusion)",
        "models_loaded": forecaster.loaded,
        "db_configured": bool(DATABASE_URL),
        "reference_dam": REFERENCE_DAM_NAME,
        "mcp_endpoint": "/mcp",
    }
