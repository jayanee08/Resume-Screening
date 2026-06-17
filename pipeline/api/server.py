"""
api/server.py — FastAPI REST Gateway for Resume Screening

ENDPOINTS:
    POST /screen          → full screening, accepts JSON (resume_text + jd_text)
    POST /screen/upload   → full screening, accepts file upload + jd_text form field
    GET  /screen/stream   → streaming via SSE (resume_text + jd_text query params)
    GET  /health          → health check

Run with:
    uvicorn api.server:app --reload --port 8000
"""

import json
import logging
import os
import time
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")  # load pipeline/.env before anything else
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core.config import settings
from graph.resume_pipeline import run_resume_screening, stream_resume_screening
from tools.resume_tools import parse_resume_text

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# =============================================================================
# APP INSTANCE
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[STARTUP] Resume Screening API starting...")
    logger.info(f"[STARTUP] Model    : {settings.llm_model}")
    logger.info(f"[STARTUP] API key  : {'SET' if settings.openai_api_key else 'MISSING'}")
    logger.info("[STARTUP] Swagger  : http://localhost:8000/docs")
    yield


app = FastAPI(
    title       = "Resume Screening Multi-Agent API",
    description = (
        "LangGraph-powered multi-agent system for resume screening. "
        "Runs: Supervisor -> Resume Parser -> Supervisor -> END."
    ),
    version  = "1.0.0",
    docs_url = "/docs",
    redoc_url= "/redoc",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# =============================================================================
# REQUEST / RESPONSE MODELS
# =============================================================================

class ScreenRequest(BaseModel):
    resume_text:    str       = Field(..., description="Raw resume text to screen")
    jd_text:        str       = Field(..., description="Job description text to screen against")
    question_types: list[str] = Field(default=[], description="Question types to generate: 'aptitude', 'coding', 'interview'. API auto-accepts (no HITL).")


class ParsedResumeOut(BaseModel):
    name:             str
    skills:           list[str]
    experience_years: float
    projects:         list[str]
    github_url:       str
    education:        list[str]
    graduation_year:  int


class ScreenResponse(BaseModel):
    status:                str
    timestamp:             str
    execution_time_s:      float
    parsed_resume:         Optional[dict]
    skill_match:           Optional[dict]
    project_assessment:    Optional[dict]
    experience_validation: Optional[dict]
    final_ranking:         Optional[dict]
    questions:             Optional[dict]
    agent_steps:           list[str]
    errors:                list[str]


# =============================================================================
# HEALTH CHECK
# =============================================================================

@app.get("/health", tags=["System"])
async def health():
    return {
        "status"   : "healthy",
        "timestamp": datetime.now().isoformat(),
        "model"    : settings.llm_model,
    }


# =============================================================================
# SCREEN — JSON body
# =============================================================================

@app.post("/screen", response_model=ScreenResponse, tags=["Screening"])
async def screen_resume(req: ScreenRequest):
    """
    Screen a resume against a job description.
    Both fields are plain text strings in the JSON body.
    """
    logger.info("[API] POST /screen")
    start = time.time()

    try:
        from graph.resume_pipeline import resume_question_generation
        thread_id = str(uuid.uuid4())
        state     = run_resume_screening(req.resume_text, req.jd_text, req.question_types, thread_id)

        # Auto-accept HITL if graph paused for question review
        while state.get("__interrupt__"):
            logger.info("[API] Auto-accepting HITL interrupt")
            state = resume_question_generation("accept", "", thread_id)

        return ScreenResponse(
            status                = "success",
            timestamp             = datetime.now().isoformat(),
            execution_time_s      = round(time.time() - start, 2),
            parsed_resume         = state.get("parsed_resume"),
            skill_match           = state.get("skill_match"),
            project_assessment    = state.get("project_assessment"),
            experience_validation = state.get("experience_validation"),
            final_ranking         = state.get("final_ranking"),
            questions             = state.get("questions") or None,
            agent_steps           = state.get("agent_steps", []),
            errors                = state.get("errors", []),
        )
    except Exception as e:
        logger.error(f"[API] /screen failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# SCREEN — file upload
# =============================================================================

@app.post("/screen/upload", response_model=ScreenResponse, tags=["Screening"])
async def screen_resume_upload(
    resume_file: UploadFile = File(..., description="Resume file — PDF, DOCX, or TXT"),
    jd_text:     str        = Form(..., description="Job description text"),
):
    """
    Screen a single resume file against a job description.
    Accepts multipart/form-data with one resume file and jd_text field.
    For multiple files use POST /screen/upload/batch.
    """
    logger.info(f"[API] POST /screen/upload — file={resume_file.filename}")
    start = time.time()

    suffix = Path(resume_file.filename).suffix or ".txt"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(resume_file.file, tmp)
        tmp_path = tmp.name

    try:
        resume_text = parse_resume_text.invoke({"file_path": tmp_path})

        if resume_text.lower().startswith("error"):
            raise HTTPException(status_code=422, detail=resume_text)

        thread_id = str(uuid.uuid4())
        state     = run_resume_screening(resume_text, jd_text, [], thread_id)

        return ScreenResponse(
            status                = "success",
            timestamp             = datetime.now().isoformat(),
            execution_time_s      = round(time.time() - start, 2),
            parsed_resume         = state.get("parsed_resume"),
            skill_match           = state.get("skill_match"),
            project_assessment    = state.get("project_assessment"),
            experience_validation = state.get("experience_validation"),
            final_ranking         = state.get("final_ranking"),
            questions             = state.get("questions") or None,
            agent_steps           = state.get("agent_steps", []),
            errors                = state.get("errors", []),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API] /screen/upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# =============================================================================
# SCREEN — multi-file batch upload
# =============================================================================

@app.post("/screen/upload/batch", tags=["Screening"])
async def screen_batch_upload(
    resume_files: list[UploadFile] = File(..., description="One or more resume files"),
    jd_text:      str              = Form(..., description="Job description text"),
):
    """
    Screen multiple resume files against one job description.
    Returns a list of results — one per file — in submission order.
    Files are processed sequentially; each runs the full agent pipeline.
    """
    logger.info(f"[API] POST /screen/upload/batch — {len(resume_files)} file(s)")
    start     = time.time()
    results   = []
    tmp_paths = []

    # Save all uploads to temp files first
    for f in resume_files:
        suffix = Path(f.filename).suffix or ".txt"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        shutil.copyfileobj(f.file, tmp)
        tmp.close()
        tmp_paths.append((f.filename, tmp.name))

    try:
        for filename, tmp_path in tmp_paths:
            file_start  = time.time()
            logger.info(f"[API BATCH] Processing: {filename}")

            resume_text = parse_resume_text.invoke({"file_path": tmp_path})

            if resume_text.lower().startswith("error"):
                results.append({
                    "filename"        : filename,
                    "status"          : "error",
                    "error"           : resume_text,
                    "parsed_resume"   : None,
                    "agent_steps"     : [],
                    "execution_time_s": round(time.time() - file_start, 2),
                })
                continue

            try:
                state = run_resume_screening(resume_text, jd_text)
                results.append({
                    "filename"          : filename,
                    "status"            : "success",
                    "parsed_resume"     : state.get("parsed_resume"),
                    "skill_match"       : state.get("skill_match"),
                    "project_assessment": state.get("project_assessment"),
                    "agent_steps"       : state.get("agent_steps", []),
                    "errors"            : state.get("errors", []),
                    "execution_time_s"  : round(time.time() - file_start, 2),
                })
            except Exception as e:
                logger.error(f"[API BATCH] Failed for {filename}: {e}")
                results.append({
                    "filename"        : filename,
                    "status"          : "error",
                    "error"           : str(e),
                    "parsed_resume"   : None,
                    "agent_steps"     : [],
                    "execution_time_s": round(time.time() - file_start, 2),
                })

        return {
            "total"            : len(resume_files),
            "successful"       : sum(1 for r in results if r["status"] == "success"),
            "failed"           : sum(1 for r in results if r["status"] == "error"),
            "total_time_s"     : round(time.time() - start, 2),
            "results"          : results,
        }

    finally:
        for _, tmp_path in tmp_paths:
            Path(tmp_path).unlink(missing_ok=True)


# =============================================================================
# SCREEN — streaming SSE
# =============================================================================

@app.get("/screen/stream", tags=["Screening"])
async def screen_stream(resume_text: str, jd_text: str):
    """
    Stream resume screening results as Server-Sent Events.
    Each agent's output arrives as it completes — no waiting for the full pipeline.
    """
    logger.info("[API] GET /screen/stream")

    def generate():
        try:
            for chunk in stream_resume_screening(resume_text, jd_text):
                for node_name, update in chunk.items():
                    event = {
                        "agent" : node_name,
                        "status": "completed",
                        "data"  : {
                            k: v for k, v in update.items()
                            if k not in ["messages"]
                        },
                    }
                    yield f"data: {json.dumps(event)}\n\n"

            yield f"data: {json.dumps({'agent': 'PIPELINE', 'status': 'complete'})}\n\n"

        except Exception as e:
            logger.error(f"[API] stream failed: {e}")
            yield f"data: {json.dumps({'agent': 'PIPELINE', 'status': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type = "text/event-stream",
        headers    = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)
