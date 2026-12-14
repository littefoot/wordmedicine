"""
src/server.py
=============

High-Level Intent:
------------------
Standalone local FastAPI server for **World Medicine Atlas**.
Serves the unified `public/` frontend (the exact same formatted, multi-turn,
light-mode UI deployed to Firebase Hosting at `https://worldmedicine.web.app`)
PLUS local Ollama synthesis APIs (`/api/models`, `/api/ask`, `/api/reindex`)
when running on desktop via `start_atlas.cmd`.
"""

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.indexer import PROJECT_ROOT, build_index, load_manifest
from src.rag_engine import (
    detect_ollama_models,
    ensure_db_ready,
    get_work_chunk_counts,
    list_work_passages,
    search_atlas,
    synthesize_with_ollama,
)

PUBLIC_DIR = PROJECT_ROOT / "public"

app = FastAPI(
    title="World Medicine Atlas",
    description="Offline comparative ancient & traditional medicine RAG engine with interactive world map.",
    version="1.1.0",
)


class SearchRequest(BaseModel):
    question: str
    regions: Optional[List[str]] = None
    work_ids: Optional[List[str]] = None
    top_k: int = 8
    max_per_work: int = 2
    use_synonyms: bool = True


class AskRequest(SearchRequest):
    model: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = None


@app.on_event("startup")
def startup_event() -> None:
    ensure_db_ready()


@app.get("/favicon.ico")
def favicon() -> Response:
    """Returns a clean 204 so browsers never log a 404 favicon error."""
    return Response(status_code=204)


@app.get("/api/manifest")
def api_manifest() -> dict:
    manifest = load_manifest()
    counts = get_work_chunk_counts()
    works = []
    regions = []
    seen_regions = set()

    for w in manifest.get("works", []):
        enriched = dict(w)
        enriched["passage_count"] = counts.get(w["id"], 0)
        works.append(enriched)
        if w["region"] not in seen_regions:
            regions.append(w["region"])
            seen_regions.add(w["region"])

    return {
        "works": works,
        "regions": regions,
        "total_works": len(works),
        "total_passages": sum(counts.values()),
    }


@app.get("/api/models")
def api_models() -> dict:
    ollama_models = detect_ollama_models()
    return {
        "ollama_available": len(ollama_models) > 0,
        "ollama_models": ollama_models,
    }


@app.post("/api/search")
def api_search(req: SearchRequest) -> dict:
    return search_atlas(
        question=req.question,
        regions=req.regions,
        work_ids=req.work_ids,
        top_k=req.top_k,
        max_per_work=req.max_per_work,
        use_synonyms=req.use_synonyms,
    )


@app.post("/api/ask")
def api_ask(req: AskRequest) -> dict:
    retrieval = search_atlas(
        question=req.question,
        regions=req.regions,
        work_ids=req.work_ids,
        top_k=req.top_k,
        max_per_work=req.max_per_work,
        use_synonyms=req.use_synonyms,
    )
    hits = retrieval["hits"]

    if req.model:
        try:
            synth = synthesize_with_ollama(
                req.model, req.question, hits, history=req.history
            )
            return {
                "mode": "ollama",
                "answer": synth["answer"],
                "model": synth["model"],
                "llm_elapsed_s": synth["elapsed_s"],
                "hits": hits,
                "terms_used": retrieval["terms_used"],
                "search_ms": retrieval["elapsed_ms"],
            }
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Ollama synthesis failed: {exc}")

    return {
        "mode": "search",
        "answer": None,
        "model": None,
        "llm_elapsed_s": 0.0,
        "hits": hits,
        "terms_used": retrieval["terms_used"],
        "search_ms": retrieval["elapsed_ms"],
    }


@app.get("/api/work/{work_id}/passages")
def api_work_passages(work_id: str, limit: int = 25, offset: int = 0) -> dict:
    return list_work_passages(work_id=work_id, limit=limit, offset=offset)


@app.post("/api/reindex")
def api_reindex() -> dict:
    return build_index(force=True)


# Mount the unified `public/` static web app at root `/` (after all `/api/*` routes)
app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
