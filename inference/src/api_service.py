"""Lightweight Per-School Core API Service (lang-learn-api).

Runs inside each school namespace (`school-<slug>`) using only FastAPI, Redis,
and edge-tts (~150MB image vs ~4GB full KServe ML image).

Owns the 11+ non-LLM tenant-isolated endpoints:
  - Exam CRUD & history (/exam_saved_papers, /exam_load_paper, /exam_delete_paper, /exam_history)
  - Deterministic Lesen evaluation + Schreiben persistence (/exam_evaluate)
  - Text pool CRUD (/pool_stats, /pool_list_texts, /pool_add_text, /pool_remove_text)
  - Audio synthesis & school-local audio:* Redis cache (/tts)
  - Prometheus metrics (/metrics) & user feedback (/feedback)
  - Prompt hot-reload (/reload_prompts) & tenant-scoped shared cache clear (/clear_cache)

Also orchestrates per-school exam generation (/exam_generate, /exam_generate_stream)
into the school's private Redis and proxies LLM endpoints to the shared central
inference service while injecting the school's `tenant_id` and `ConfigMap/prompts` template.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

import httpx
import redis as redis_lib
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from .config import REDIS_HOST, REDIS_PORT
from .exam.evaluators import evaluate_reading, evaluate_writing
from .exam.orchestrator import ExamOrchestrator
from .exam.text_pool import TextPool
from .metrics import USER_FEEDBACK
from .prompts import load_prompt
from .tts import synthesize_line

logger = logging.getLogger("lang_learn.api_service")

TENANT_NAMESPACE = os.getenv("TENANT_NAMESPACE", os.getenv("NAMESPACE", "lang-learn"))
SHARED_INFERENCE_URL = os.getenv(
    "SHARED_INFERENCE_URL",
    "http://lang-learn-inference-predictor.lang-learn-platform.svc.cluster.local",
).rstrip("/")
SHARED_REDIS_HOST = os.getenv("SHARED_REDIS_HOST", "")
SHARED_REDIS_PORT = int(os.getenv("SHARED_REDIS_PORT", "6379"))
DELEGATE_WRITING_EVAL = os.getenv("DELEGATE_WRITING_EVAL", "true").lower() in (
    "1",
    "true",
    "yes",
)

app = FastAPI(title="Lang-Learn School Core API", version="1.0.0")
app.mount("/metrics", make_asgi_app())

_orchestrator: Optional[ExamOrchestrator] = None
_text_pool: Optional[TextPool] = None
_audio_redis: Optional[redis_lib.Redis] = None


def _get_orchestrator() -> ExamOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ExamOrchestrator()
    return _orchestrator


def _get_text_pool() -> TextPool:
    global _text_pool
    if _text_pool is None:
        _text_pool = TextPool()
    return _text_pool


def _get_audio_redis() -> Optional[redis_lib.Redis]:
    global _audio_redis
    if _audio_redis is None:
        try:
            client = redis_lib.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                decode_responses=False,
                socket_connect_timeout=2.0,
                socket_keepalive=True,
            )
            client.ping()
            _audio_redis = client
        except Exception as exc:
            logger.warning("Audio Redis cache unavailable: %s", exc)
    return _audio_redis


# ---------------------------------------------------------------------------
# Request models (aligned with BentoML endpoints)
# ---------------------------------------------------------------------------

class ExamGenerateReq(BaseModel):
    module: str = "lesen"
    level: str = "A2"


class ExamSavedPapersReq(BaseModel):
    module: str = ""
    status: str = "all"
    limit: int = 50


class ExamLoadReq(BaseModel):
    paper_id: str


class ExamDeleteReq(BaseModel):
    paper_id: str


class ExamEvaluateReq(BaseModel):
    paper_id: str
    module: str
    answers: Dict[str, Any] = Field(default_factory=dict)
    level: str = "A2"


class ExamHistoryReq(BaseModel):
    limit: int = 20


class PoolListReq(BaseModel):
    teil: str


class PoolAddReq(BaseModel):
    teil: str
    text_data: str


class PoolRemoveReq(BaseModel):
    teil: str
    index: int


class TTSReq(BaseModel):
    text: str
    language: str = "German"
    level: str = "A2"
    speaker: str = "default"


class FeedbackReq(BaseModel):
    endpoint: str
    language: str
    level: str
    rating: str


# ---------------------------------------------------------------------------
# Health & Prompt Cache Endpoints
# ---------------------------------------------------------------------------

@app.get("/healthz")
@app.get("/livez")
def livez() -> dict:
    return {"status": "ok", "tenant": TENANT_NAMESPACE}


@app.get("/readyz")
def readyz() -> dict:
    return {"status": "ready", "tenant": TENANT_NAMESPACE}


@app.post("/reload_prompts")
def reload_prompts() -> dict:
    load_prompt.cache_clear()
    logger.info("[%s] Prompt cache cleared.", TENANT_NAMESPACE)
    return {
        "status": "reloaded",
        "tenant": TENANT_NAMESPACE,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ---------------------------------------------------------------------------
# Feedback & Tenant-Scoped Semantic Cache Clear
# ---------------------------------------------------------------------------

@app.post("/feedback")
def feedback(req: FeedbackReq) -> dict:
    if req.rating not in ("up", "down"):
        return {"error": "rating must be 'up' or 'down'"}
    USER_FEEDBACK.labels(
        endpoint=req.endpoint,
        language=req.language,
        level=req.level,
        rating=req.rating,
    ).inc()
    return {"status": "recorded", "rating": req.rating, "tenant": TENANT_NAMESPACE}


@app.post("/clear_cache")
async def clear_cache() -> dict:
    """Clear only this school tenant's dialogue keys in shared semantic cache."""
    # 1. Try direct Redis tag deletion if SHARED_REDIS_HOST is configured
    if SHARED_REDIS_HOST:
        try:
            r = redis_lib.Redis(
                host=SHARED_REDIS_HOST,
                port=SHARED_REDIS_PORT,
                decode_responses=False,
                socket_connect_timeout=2.0,
            )
            esc_tenant = TENANT_NAMESPACE.replace("-", "\\-").replace(" ", "\\ ")
            res = r.execute_command(
                "FT.SEARCH",
                "lang_learn_idx",
                f"@tenant:{{{esc_tenant}}}",
                "NOCONTENT",
                "LIMIT",
                "0",
                "1000",
            )
            keys = [k for k in (res[1:] if isinstance(res, list) else []) if isinstance(k, (bytes, str))]
            if keys:
                r.delete(*keys)
            return {"status": "success", "cleared": True, "tenant": TENANT_NAMESPACE}
        except Exception as exc:
            logger.warning("Direct shared Redis clear failed (%s); falling back to inference API", exc)

    # 2. Delegate tenant-scoped clear to shared central inference service
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{SHARED_INFERENCE_URL}/clear_cache",
                json={"tenant_id": TENANT_NAMESPACE},
            )
            return resp.json()
    except Exception as exc:
        logger.error("Failed to clear shared semantic cache for tenant %s: %s", TENANT_NAMESPACE, exc)
        return {"status": "error", "cleared": False, "message": str(exc)}


# ---------------------------------------------------------------------------
# TTS (School-Local Redis Audio Cache + Edge-TTS)
# ---------------------------------------------------------------------------

@app.post("/tts")
async def tts(req: TTSReq) -> Response:
    import hashlib

    key_input = f"{req.text}|{req.language}|{req.level}|{req.speaker}".encode()
    audio_key = f"audio:{hashlib.md5(key_input).hexdigest()}"

    r = _get_audio_redis()
    if r is not None:
        try:
            cached = r.get(audio_key)
            if cached:
                return Response(content=cached, media_type="audio/mpeg")
        except Exception as exc:
            logger.warning("Audio cache read failed: %s", exc)

    audio = await synthesize_line(req.text, req.language, req.level, req.speaker)
    if audio and r is not None:
        try:
            r.setex(audio_key, 2_592_000, audio)
        except Exception as exc:
            logger.warning("Audio cache write failed: %s", exc)

    return Response(content=audio, media_type="audio/mpeg")


# ---------------------------------------------------------------------------
# Exam CRUD, Evaluation & History (School-Local Redis)
# ---------------------------------------------------------------------------

@app.post("/exam_saved_papers")
def exam_saved_papers(req: Optional[ExamSavedPapersReq] = None) -> dict:
    body = req or ExamSavedPapersReq()
    mod = body.module.strip().lower() if body.module else None
    papers = _get_orchestrator().list_saved_papers(
        module=mod, status=body.status, limit=body.limit
    )
    return {"papers": papers}


@app.post("/exam_load_paper")
def exam_load_paper(req: ExamLoadReq) -> dict:
    paper = _get_orchestrator().load_saved_paper(paper_id=req.paper_id)
    if not paper:
        return {"error": f"Paper '{req.paper_id}' not found in storage.", "found": False}
    return {"paper": paper, "found": True}


@app.post("/exam_delete_paper")
def exam_delete_paper(req: ExamDeleteReq) -> dict:
    success = _get_orchestrator().delete_saved_paper(paper_id=req.paper_id)
    return {"success": success, "paper_id": req.paper_id}


@app.get("/exam_history")
@app.post("/exam_history")
def exam_history(req: Optional[ExamHistoryReq] = None, limit: int = 20) -> dict:
    lim = req.limit if req is not None else limit
    history = _get_orchestrator().get_history(limit=lim)
    return {"history": history}


@app.post("/exam_evaluate")
async def exam_evaluate(req: ExamEvaluateReq) -> dict:
    orch = _get_orchestrator()
    mod = req.module.strip().lower()
    paper_data = orch.storage.get_paper(req.paper_id) or {
        "paper_id": req.paper_id,
        "module": mod,
        "level": req.level,
        "teils": {},
    }

    if mod == "lesen":
        result_dict = evaluate_reading(paper_data, req.answers).model_dump()
    elif mod == "schreiben":
        if DELEGATE_WRITING_EVAL and SHARED_INFERENCE_URL:
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(
                        f"{SHARED_INFERENCE_URL}/exam_evaluate_writing",
                        json={"paper": paper_data, "answers": req.answers},
                    )
                    resp.raise_for_status()
                    result_dict = resp.json()
            except Exception as exc:
                logger.warning("Delegated Schreiben eval failed (%s), using local evaluator", exc)
                result_dict = evaluate_writing(paper_data, req.answers).model_dump()
        else:
            result_dict = evaluate_writing(paper_data, req.answers).model_dump()
    else:
        return {"error": f"Unsupported module for evaluation: '{req.module}'"}

    orch.storage.store_submission(result_dict["submission_id"], result_dict)
    orch.storage.mark_paper_completed(req.paper_id)
    return result_dict


@app.post("/exam_generate")
async def exam_generate(req: Optional[ExamGenerateReq] = None) -> dict:
    body = req or ExamGenerateReq()
    return await _get_orchestrator().generate_paper(module=body.module, level=body.level)


@app.post("/exam_generate_stream")
async def exam_generate_stream(req: Optional[ExamGenerateReq] = None) -> StreamingResponse:
    body = req or ExamGenerateReq()

    async def _gen():
        async for event in _get_orchestrator().generate_paper_stream(
            module=body.module, level=body.level
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Text Pool Management (School-Local Redis)
# ---------------------------------------------------------------------------

@app.post("/pool_stats")
def pool_stats() -> dict:
    return {"success": True, "stats": _get_text_pool().get_pool_stats()}


@app.post("/pool_list_texts")
def pool_list_texts(req: PoolListReq) -> dict:
    texts = _get_text_pool().list_texts(req.teil)
    summaries = []
    for i, t in enumerate(texts):
        summary = {
            "index": i,
            "title": t.get("title", t.get("sender", f"Text {i+1}")),
            "full_data": t,
        }
        if "text" in t:
            summary["text"] = t["text"]
            summary["word_count"] = len(t["text"].split())
            summary["preview"] = (
                t["text"][:150] + "..." if len(t["text"]) > 150 else t["text"]
            )
        elif "directory" in t:
            summary["floors"] = len(t["directory"])
            summary["directory"] = t["directory"]
            summary["preview"] = f"Kaufhaus directory with {len(t['directory'])} floors"
        elif "ads" in t:
            summary["ad_count"] = len(t["ads"])
            summary["ads"] = t["ads"]
            summary["preview"] = ", ".join(a.get("title", "") for a in t["ads"][:3]) + "..."
        for key in ("sender", "recipient", "subject"):
            if key in t:
                summary[key] = t[key]
        summaries.append(summary)
    return {"success": True, "teil": req.teil, "count": len(texts), "texts": summaries}


@app.post("/pool_add_text")
def pool_add_text(req: PoolAddReq) -> dict:
    parsed = json.loads(req.text_data)
    new_count = _get_text_pool().add_text(req.teil, parsed)
    return {"success": True, "teil": req.teil, "count": new_count}


@app.post("/pool_remove_text")
def pool_remove_text(req: PoolRemoveReq) -> dict:
    success = _get_text_pool().remove_text(req.teil, req.index)
    return {"success": success, "teil": req.teil, "removed_index": req.index}


# ---------------------------------------------------------------------------
# Shared LLM Inference Proxy Endpoints (Injects school prompt_template & tenant_id)
# ---------------------------------------------------------------------------

def _inject_school_context(endpoint: str, payload: dict) -> dict:
    enriched = dict(payload)
    enriched.setdefault("tenant_id", TENANT_NAMESPACE)
    prompt_map = {
        "scenario_dialogue": "scenario_dialogue.txt",
        "scenario_dialogue_stream": "scenario_dialogue.txt",
        "explain_word": "explain_word.txt",
        "explain_word_stream": "explain_word.txt",
        "practice_check": "practice_check.txt",
    }
    if not enriched.get("prompt_template") and endpoint in prompt_map:
        try:
            enriched["prompt_template"] = load_prompt(prompt_map[endpoint])
        except FileNotFoundError:
            pass
    return enriched


@app.post("/scenario_dialogue")
@app.post("/explain_word")
@app.post("/practice_check")
async def proxy_llm_json(request: Request) -> JSONResponse:
    endpoint = request.url.path.lstrip("/")
    payload = _inject_school_context(endpoint, await request.json())
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(f"{SHARED_INFERENCE_URL}/{endpoint}", json=payload)
        return JSONResponse(content=resp.json(), status_code=resp.status_code)


@app.post("/scenario_dialogue_stream")
@app.post("/explain_word_stream")
async def proxy_llm_stream(request: Request) -> StreamingResponse:
    endpoint = request.url.path.lstrip("/")
    payload = _inject_school_context(endpoint, await request.json())

    async def _stream():
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST", f"{SHARED_INFERENCE_URL}/{endpoint}", json=payload
            ) as resp:
                async for chunk in resp.aiter_raw():
                    yield chunk

    return StreamingResponse(_stream(), media_type="text/event-stream")


@app.post("/stt")
async def proxy_stt(audio: UploadFile = File(...), language: str = Form("de")) -> JSONResponse:
    content = await audio.read()
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{SHARED_INFERENCE_URL}/stt",
            files={"audio": (audio.filename or "audio.webm", content, audio.content_type or "audio/webm")},
            data={"language": language},
        )
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
