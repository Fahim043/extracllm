import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import BASE_DIR
from app.document_processing.ocr_engine import get_available_tesseract_languages
from app.document_processing.processor import process_document_from_upload
from app.drafting.generator import generate_grounded_draft
from app.drafting.schemas import DraftGenerateRequest
from app.edit_learning.preference_store import load_preferences
from app.edit_learning.schemas import EditLearningRequest
from app.edit_learning.service import learn_from_edit
from app.llm.ollama_client import check_ollama_health, ollama_generate
from app.retrieval.chunker import build_chunks_from_extraction
from app.retrieval.retriever import retrieve_evidence
from app.retrieval.vector_store import get_qdrant_client, index_chunks


class IndexRequest(BaseModel):
    extraction_json_path: str


class QueryRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    top_k: int = 5


app = FastAPI(
    title="LegalDoc Mentor",
    description=(
        "Evidence-preserving OCR, retrieval, grounded drafting, and transparent "
        "edit learning for messy legal-style documents."
    ),
    version="0.2.0",
)

UI_DIR = BASE_DIR / "app" / "ui"
if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "LegalDoc Mentor",
        "reviewer_path": "/app",
    }


@app.get("/app", response_class=HTMLResponse)
def web_app():
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return index_path.read_text(encoding="utf-8")


@app.post("/documents/extract")
async def extract_document(file: UploadFile = File(...)):
    try:
        result = process_document_from_upload(file)

        chunks = build_chunks_from_extraction(result)
        index_result = index_chunks(chunks)

        result["retrieval_indexing"] = {
            "chunks_created": len(chunks),
            **index_result,
        }

        return JSONResponse(content=result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document extraction failed: {str(e)}",
        )


@app.post("/retrieval/index")
def index_extraction_output(request: IndexRequest):
    path = Path(request.extraction_json_path)

    if not path.exists():
        raise HTTPException(status_code=404, detail="Extraction JSON not found")

    extraction_result = json.loads(path.read_text(encoding="utf-8"))
    chunks = build_chunks_from_extraction(extraction_result)
    result = index_chunks(chunks)

    return {
        "document_id": extraction_result["document_id"],
        "filename": extraction_result["filename"],
        "chunks_created": len(chunks),
        "indexing": result,
    }


@app.post("/retrieval/query")
def query_retrieval(request: QueryRequest):
    result = retrieve_evidence(
        query=request.query,
        document_id=request.document_id,
        top_k=request.top_k,
    )
    return result.model_dump()


@app.post("/drafts/generate")
def generate_draft(request: DraftGenerateRequest):
    try:
        return generate_grounded_draft(request).model_dump()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Draft generation failed: {str(e)}")


@app.post("/drafts/{draft_id}/edit")
def submit_draft_edit(draft_id: str, request: EditLearningRequest):
    try:
        return learn_from_edit(draft_id, request).model_dump()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Edit learning failed: {str(e)}")


@app.get("/edit-learning/preferences")
def list_edit_preferences():
    return {
        "scope": "global",
        "note": "Preferences learned from one document are reused for future documents of the same draft type.",
        "global_preferences": [item.model_dump() for item in load_preferences()],
    }


@app.get("/debug/ocr-languages")
def debug_ocr_languages():
    return get_available_tesseract_languages()


@app.get("/debug/llm")
def debug_llm():
    return check_ollama_health()


@app.get("/debug/qdrant")
def debug_qdrant():
    try:
        client = get_qdrant_client()
        collections = client.get_collections().collections
        return {
            "ok": True,
            "collections": [collection.name for collection in collections],
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
        }


@app.get("/debug/llm-test")
def debug_llm_test():
    response = ollama_generate(
        system="You are a helpful bilingual assistant.",
        prompt="Say one short sentence in English and one short sentence in Bangla.",
        temperature=0.1,
        max_tokens=100,
    )

    return {
        "response": response,
    }
