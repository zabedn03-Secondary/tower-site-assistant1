"""Central configuration: paths, models and retrieval settings.

The runtime dataset is read from ./data (a copy of Tower_Site_Workshop/{knowledge_base,data,images}), or from
../Tower_Site_Workshop if ./data is absent; the original is never modified.
Override its location with the TOWER_DATA_DIR environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------- paths
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent                     # tower_site_assistant/
# Runtime dataset: ./data inside the project (a copy of the workshop's knowledge_base/, data/, images/, committed so
# the hosted app has it); falls back to the sibling Tower_Site_Workshop folder
_DEFAULT_DATA = PROJECT_DIR / "data" if (PROJECT_DIR / "data" / "knowledge_base").exists() \
    else PROJECT_DIR.parent / "Tower_Site_Workshop"
DATA_DIR = Path(os.getenv("TOWER_DATA_DIR", _DEFAULT_DATA)).resolve()

KNOWLEDGE_DIR = DATA_DIR / "knowledge_base"
KNOWLEDGE_FILES = ["equipment_manual.txt", "troubleshooting_guide.txt", "safety_escalation_sop.txt"]
SITE_REGISTER = DATA_DIR / "data" / "site_register.csv"
INCIDENT_HISTORY = DATA_DIR / "data" / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_DIR / "data" / "artifact_catalogue.json"
# Ground truth: never indexed or used at runtime, and never copied into the project/repo.
# Read from the original workshop folder (override with TOWER_EVAL_DIR).
EVALUATION_DIR = Path(os.getenv("TOWER_EVAL_DIR", PROJECT_DIR.parent / "Tower_Site_Workshop" / "evaluation")).resolve()

IMAGES_DIR = DATA_DIR / "images"                     # supplied artifacts (read-only)

OUTPUT_DIR = PROJECT_DIR / "outputs"
INDEX_DIR = OUTPUT_DIR / "index"
CACHE_DIR = OUTPUT_DIR / "cache"
UPLOAD_DIR = OUTPUT_DIR / "uploads"                  # images uploaded through the app
MODEL_CACHE_DIR = PROJECT_DIR / ".models"

# Image files the tools may open: supplied artifacts + app uploads only
ALLOWED_IMAGE_ROOTS = [IMAGES_DIR, UPLOAD_DIR]
ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
OCR_CONFIDENCE_THRESHOLD = 0.80                      # below this -> Gemini vision fallback

# API key: project .env first, then the Module 8 .env used in Hands-on 1-3
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parent / ".env")

# ---------------------------------------------------------------- models
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"           # FlashRank, local cross-encoder
LLM_TIMEOUT_SECONDS = 60       # fail fast instead of hanging on network problems
LLM_MAX_RETRIES = 2

# ---------------------------------------------------------------- retrieval
TOP_K = 3                      # fixed K for both systems (evaluation and agent context)
CANDIDATES_PER_RETRIEVER = 8   # BM25 and FAISS candidates before fusion (advanced only)
HYBRID_WEIGHTS = (0.5, 0.5)    # (BM25, FAISS) weights for reciprocal rank fusion

# ---------------------------------------------------------------- domain identifiers
MODELS = ["NS-200", "NS-220", "GL-100"]
WARNING_CODES = ["A-17", "A-71", "A-18", "H-08", "P-04"]


def require_api_key() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set. Add it to a .env file (see README) or the environment.")
