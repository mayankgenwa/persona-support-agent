"""
config.py
─────────
Central configuration hub for the Persona-Adaptive Support Agent.
All environment variables, model names, thresholds, and constants
are defined here so no magic numbers are scattered across modules.
"""

import os
from dotenv import load_dotenv

# Load .env file from project root
load_dotenv()

# ─── API Credentials ──────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

# ─── Model Identifiers ────────────────────────────────────────────────────────
GEMINI_MODEL: str       = "gemini-2.5-flash"
EMBEDDING_MODEL: str    = "all-MiniLM-L6-v2"

# ─── RAG Pipeline Settings ────────────────────────────────────────────────────
CHUNK_SIZE: int         = 400    # Characters per document chunk
CHUNK_OVERLAP: int      = 40     # Character overlap between consecutive chunks
TOP_K_RESULTS: int      = 3      # Number of nearest-neighbour chunks to retrieve
CHROMA_DB_DIR: str      = "./chroma_db"   # Persistent vector store directory
DATA_DIR: str           = "./data"        # Knowledge base document directory

# ─── Escalation Thresholds ────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: float = 0.45   # Minimum cosine similarity score to proceed

# Keywords that always require a human agent regardless of confidence score
SENSITIVE_KEYWORDS: list[str] = [
    "refund",
    "billing dispute",
    "duplicate charge",
    "unauthorized charge",
    "overcharged",
    "cancel subscription",
    "account deletion",
    "legal",
    "lawyer",
    "lawsuit",
    "fraud",
    "chargeback",
]

# Number of consecutive Frustrated-User turns that trigger escalation
FRUSTRATION_TURN_LIMIT: int = 3

# ─── Persona Labels ───────────────────────────────────────────────────────────
PERSONA_TECHNICAL:  str = "Technical Expert"
PERSONA_FRUSTRATED: str = "Frustrated User"
PERSONA_EXECUTIVE:  str = "Business Executive"
