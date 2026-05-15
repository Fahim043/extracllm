import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

from dotenv import load_dotenv

load_dotenv()

STORAGE_DIR = BASE_DIR / "storage"
RAW_DIR = STORAGE_DIR / "raw"
PROCESSED_DIR = STORAGE_DIR / "processed"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
QDRANT_STORAGE_DIR = STORAGE_DIR / "qdrant"
DRAFTS_DIR = STORAGE_DIR / "drafts"
EDIT_MEMORY_DIR = STORAGE_DIR / "edit_memory"
SAMPLE_OUTPUTS_DIR = STORAGE_DIR / "sample_outputs"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "legal_evidence_chunks")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")

ENABLE_LLM_STRUCTURED_EXTRACTION = os.getenv(
    "ENABLE_LLM_STRUCTURED_EXTRACTION",
    "true",
).lower() in {"1", "true", "yes", "on"}

OCR_LANGUAGES = os.getenv("OCR_LANGUAGES", "eng+ben")

OCR_PSM = os.getenv("OCR_PSM", "6")

OCR_OEM = os.getenv("OCR_OEM", "3")

for directory in [
    RAW_DIR,
    PROCESSED_DIR,
    OUTPUTS_DIR,
    DRAFTS_DIR,
    EDIT_MEMORY_DIR,
    SAMPLE_OUTPUTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
}

MIN_NATIVE_TEXT_CHARS = 80

LOW_OCR_CONFIDENCE = 0.55
