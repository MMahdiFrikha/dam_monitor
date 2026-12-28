import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATABASE_URL = os.getenv("DATABASE_URL")
DEFAULT_STATION_ID = os.getenv("DEFAULT_STATION_ID", "0")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")

# Reference Dam: Barrage Beni M'Tir (Jendouba, Tunisia)
REFERENCE_DAM_NAME = "Barrage Beni M'Tir · Prototype Twin"
BENI_MTIR_LAT = 36.7469
BENI_MTIR_LON = 8.7419
CRITICAL_CLEARANCE_CM = 12.0
WARNING_CLEARANCE_CM = 22.0
