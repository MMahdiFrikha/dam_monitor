from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import DATABASE_URL, GEMINI_API_KEY, GEMINI_MODEL, REFERENCE_DAM_NAME
import database as db
from routers import dashboard, mcp, predict
from services.forecaster import forecaster


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.ensure_schema()
    yield


app = FastAPI(
    title="CIVILEA Cloud Forecaster & Dam Intelligence API",
    version="3.4.0",
    lifespan=lifespan,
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
        "version": "3.4.0",
        "horizon_steps": forecaster.horizon_steps,
        "forecaster_bundle": "v3.2-pickle-free-24step (Residual-XGB + DLinear + L1-Flow + SCS Weather Fusion)",
        "models_loaded": forecaster.loaded,
        "db_configured": bool(DATABASE_URL),
        "reference_dam": REFERENCE_DAM_NAME,
        "mcp_endpoint": "/mcp",
        "mcp_chat_endpoint": "/mcp/chat",
        "mcp_version": "2.0.0",
        "gemini_llm_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "constellation_schema": "5-dim (dim_time + SCD2 dim_sensor) x 5-fact (zero fact-to-fact FKs)",
        "mcp_capabilities": {"tools": len(mcp.MCP_TOOLS), "resources": len(mcp.MCP_RESOURCES), "prompts": len(mcp.MCP_PROMPTS)},
    }
