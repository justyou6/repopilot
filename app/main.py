"""FastAPI application for RepoPilot — local MVP.

Start:
    cd F:\\repopilot
    .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from . import config
from .agent import run_triage_issue
from .retrieval import dataset_stats, load_split
from .schemas import IssueInput, TriageResponse

logger = logging.getLogger("repopilot")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="RepoPilot",
    description="开源 Issue 智能分诊与知识库 Agent — read-only local MVP",
    version="0.1.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    try:
        train = load_split("train")
        test = load_split("test")
        ds = {"train": dataset_stats(train), "test": dataset_stats(test)}
    except Exception as exc:  # dataset missing should be visible in the UI
        ds = {"error": str(exc)}
    return {
        "status": "ok",
        "service": "RepoPilot",
        "version": "0.1.0",
        "model": config.LLM_MODEL,
        "api_key_configured": bool(config.LLM_API_KEY) and not config.LLM_API_KEY.startswith("REPLACE_WITH"),
        "dataset": ds,
        "note": "Read-only MVP: the assistant drafts replies for humans; it never posts to GitHub.",
    }


@app.get("/api/examples")
def examples() -> dict:
    """A few real test-split issues for quickly trying the UI (ground-truth label hidden)."""
    records = load_split("test")
    rng = random.Random(20261223)
    picked = rng.sample(records, min(8, len(records)))
    return {
        "examples": [
            {
                "example_id": r.issue_id,
                "repo": r.repo,
                "title": r.title,
                "body": (r.body or "")[:2200],
            }
            for r in picked
        ]
    }


@app.post("/api/triage", response_model=TriageResponse)
async def triage(issue: IssueInput) -> TriageResponse:
    """Run the tool-using triage agent for one issue (non-streaming JSON)."""
    if not issue.title.strip():
        raise HTTPException(status_code=422, detail="title must not be empty")
    try:
        return await run_triage_issue(issue)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Triage failed")
        raise HTTPException(status_code=502, detail=f"Agent error: {type(exc).__name__}: {exc}") from exc


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/triage/stream")
async def triage_stream(issue: IssueInput) -> StreamingResponse:
    """SSE status stream: one `status` event, then one `result` (or `error`) event.

    This is a progress stream (not token-by-token LLM streaming).
    """

    async def gen():
        yield _sse("status", {"stage": "accepted", "message": "Issue received. RepoPilot is searching historical issues..."})
        try:
            response = await run_triage_issue(issue)
            yield _sse("result", response.model_dump())
        except Exception as exc:  # stream an error to the browser
            logger.exception("Triage stream failed")
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/eval-summary")
def eval_summary() -> dict:
    """Return the compact evaluation summary written by scripts/run_eval.py."""
    path = config.EVAL_RESULTS
    if not path.exists():
        return {"available": False, "message": "No evaluation run yet. Run scripts/run_eval.py."}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        methods = {
            name: {"metrics": block["metrics"], "wall_seconds": block.get("wall_seconds")}
            for name, block in data.get("methods", {}).items()
        }
        return {
            "available": True,
            "generated_at": data.get("generated_at"),
            "dataset": data.get("dataset"),
            "model": data.get("model"),
            "sample": data.get("sample", {}).get("n"),
            "seed": data.get("sample", {}).get("seed"),
            "methods": methods,
        }
    except Exception as exc:
        return {"available": False, "message": f"Could not read results: {exc}"}
