"""
api.py - FastAPI backend
------------------------
Serves the responsive web UI and JSON endpoints for the Enterprise Knowledge
Ops Agent.

Run: uvicorn api:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

import json
import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

app = FastAPI(
    title="Enterprise Knowledge Ops Agent",
    description="Multi-agent AI system for enterprise document Q&A",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = "web_user"


class ChatResponse(BaseModel):
    answer: str
    trace: list
    grounding_score: float
    flagged: bool
    docs_found: int
    sources: list
    plan: dict


class IngestResponse(BaseModel):
    success: bool
    message: str


class StatsResponse(BaseModel):
    total_queries: int
    passed_queries: int
    flagged_queries: int
    avg_grounding: float
    avg_docs_retrieved: float
    docs_in_folder: int


def _log_file_path() -> Path:
    configured = os.getenv("LOG_FILE")
    return Path(configured) if configured else BASE_DIR / "eval" / "logs.json"


def _safe_document_path(filename: str) -> Path:
    clean_name = Path(filename or "").name
    if not clean_name or clean_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"File type not allowed. Use: {allowed}")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = (DOCS_DIR / clean_name).resolve()
    if DOCS_DIR.resolve() not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid document path")
    return path


def _document_count() -> int:
    if not DOCS_DIR.exists():
        return 0
    return sum(
        1
        for item in DOCS_DIR.iterdir()
        if item.is_file() and item.suffix.lower() in ALLOWED_EXTENSIONS
    )


def run_agent(query: str, session_id: str) -> dict:
    try:
        from agents.memory import memory_save
        from eval.evaluator import log_evaluation
        from graph.agent_graph import app as agent_app
        from guardrails.validators import check_retrieval_quality, validate_input

        validation = validate_input(query)
        if not validation["valid"]:
            return {
                "query": query,
                "final_answer": f"Query rejected: {validation['reason']}",
                "flagged": True,
                "trace": [f"Guardrail: {validation['reason']}"],
                "retrieved_docs": [],
                "retrieval_scores": [],
                "grounding_score": 0.0,
                "sources_used": [],
                "plan": {},
            }

        initial_state = {
            "query": query,
            "session_id": session_id,
            "plan": {},
            "retrieved_docs": [],
            "retrieval_scores": [],
            "draft_answer": "",
            "final_answer": "",
            "grounding_score": 0.0,
            "flagged": False,
            "trace": [],
            "conversation_history": [],
        }

        result = agent_app.invoke(initial_state)

        quality = check_retrieval_quality(result.get("retrieval_scores", []))
        if not quality["sufficient"] and not result.get("flagged"):
            result["final_answer"] = f"Insufficient Information: {quality['reason']}"
            result["flagged"] = True
            result["trace"].append(f"Guardrail: {quality['reason']}")

        result["sources_used"] = sorted({
            doc["source"] for doc in result.get("retrieved_docs", [])
        })

        memory_save(result)
        log_evaluation(result)
        return result

    except Exception as exc:
        return {
            "query": query,
            "final_answer": f"System error: {exc}",
            "flagged": True,
            "trace": [f"Error: {exc}"],
            "retrieved_docs": [],
            "retrieval_scores": [],
            "grounding_score": 0.0,
            "sources_used": [],
            "plan": {},
        }


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web UI."""
    if not TEMPLATE_PATH.exists():
        return HTMLResponse(
            content=(
                "<h2>Error: templates/index.html not found</h2>"
                f"<p>Expected at: {TEMPLATE_PATH}</p>"
            ),
            status_code=404,
        )
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send a query to the multi-agent system."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = run_agent(req.query.strip(), req.session_id or "web_user")
    return ChatResponse(
        answer=result.get("final_answer", ""),
        trace=result.get("trace", []),
        grounding_score=result.get("grounding_score", 0.0),
        flagged=result.get("flagged", False),
        docs_found=len(result.get("retrieved_docs", [])),
        sources=result.get("sources_used", []),
        plan=result.get("plan", {}),
    )


@app.get("/api/logs")
async def get_logs(limit: int = 50):
    """Get recent evaluation logs."""
    log_file = _log_file_path()
    if not log_file.exists():
        return []
    try:
        logs = json.loads(log_file.read_text(encoding="utf-8"))
        return logs[-limit:]
    except Exception:
        return []


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """Get system statistics for the dashboard."""
    logs = []
    log_file = _log_file_path()
    if log_file.exists():
        try:
            logs = json.loads(log_file.read_text(encoding="utf-8"))
        except Exception:
            logs = []

    total = len(logs)
    flagged = sum(1 for entry in logs if entry.get("flagged"))
    avg_grounding = round(
        sum(entry.get("grounding_score", 0) for entry in logs) / max(total, 1), 3
    )
    avg_docs = round(
        sum(entry.get("docs_retrieved", 0) for entry in logs) / max(total, 1), 1
    )

    return StatsResponse(
        total_queries=total,
        passed_queries=total - flagged,
        flagged_queries=flagged,
        avg_grounding=avg_grounding,
        avg_docs_retrieved=avg_docs,
        docs_in_folder=_document_count(),
    )


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a supported document to docs/."""
    filepath = _safe_document_path(file.filename or "")
    content = await file.read()
    filepath.write_bytes(content)

    return {
        "success": True,
        "filename": filepath.name,
        "size_kb": round(len(content) / 1024, 1),
        "message": f"{filepath.name} uploaded. Click Re-ingest to update the knowledge base.",
    }


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_documents():
    """Re-ingest all documents into ChromaDB."""
    try:
        chroma_path = Path(os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db"))).resolve()
        if chroma_path.exists():
            shutil.rmtree(chroma_path)

        from ingest.document_loader import run_ingestion

        run_ingestion(str(DOCS_DIR))
        return IngestResponse(
            success=True,
            message="Documents ingested successfully. Knowledge base updated.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/documents")
async def list_documents():
    """List supported documents in docs/."""
    if not DOCS_DIR.exists():
        return []

    files = []
    for path in sorted(DOCS_DIR.iterdir(), key=lambda item: item.name.lower()):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
            files.append({
                "name": path.name,
                "size_kb": round(path.stat().st_size / 1024, 1),
                "type": path.suffix.lstrip(".").upper(),
            })
    return files


@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Delete a supported document from docs/."""
    filepath = _safe_document_path(filename)
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="File not found")
    filepath.unlink()
    return {"success": True, "message": f"{filepath.name} deleted"}


@app.get("/health")
async def health():
    """Health check used by the web UI."""
    return {
        "status": "healthy",
        "base_dir": str(BASE_DIR),
        "chroma_db": (BASE_DIR / "chroma_db").exists(),
        "docs_folder": DOCS_DIR.exists(),
        "templates": TEMPLATE_PATH.exists(),
        "api_key_set": bool(os.getenv("GOOGLE_API_KEY")),
    }


if __name__ == "__main__":
    import uvicorn

    chroma_path = BASE_DIR / "chroma_db"
    if not chroma_path.exists():
        print("[Setup] Ingesting documents first...")
        from ingest.document_loader import run_ingestion

        run_ingestion(str(DOCS_DIR))
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
