import os
import pathlib
from dotenv import find_dotenv, load_dotenv

_PROJECT_DIR = pathlib.Path(__file__).resolve().parents[1]

# Konfigurasi direktori cache & kredensial CrewAI yang aman di Windows
_CACHE_DIR = _PROJECT_DIR / ".crewai_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_CACHE_DIR)
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"

import crewai_core.settings
crewai_core.settings.DEFAULT_CONFIG_PATH = _CACHE_DIR / "settings.json"

load_dotenv(_PROJECT_DIR / ".env")
load_dotenv(find_dotenv(usecwd=True))
