from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.config import ALLOWED_MODELS
from backend.schemas import EmailRequest, SearchRequest, TravelRequest, ValidateKeyRequest
from backend.tracing import classify_error, stream_workflow
from backend.workflows import extract_email, make_model, plan_travel, run_search_agent

app = FastAPI(
    title="Groq BYOK Agentic AI Demo",
    version="1.0.0",
    description="GenAI, single-agent, and multi-agent demos with safe progressive traces.",
)


def require_key(x_groq_api_key: Annotated[str | None, Header()] = None) -> str:
    if not x_groq_api_key or len(x_groq_api_key.strip()) < 8:
        raise HTTPException(status_code=401, detail="A Groq API key is required.")
    return x_groq_api_key.strip()


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "models": ALLOWED_MODELS}


@app.post("/api/validate-key")
async def validate_key(
    payload: ValidateKeyRequest,
    x_groq_api_key: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    key = require_key(x_groq_api_key)
    try:
        model = make_model(key, payload.model, temperature=0)
        await model.ainvoke("Reply with exactly: OK")
        return JSONResponse({"success": True, "model": payload.model, "message": "Groq key is valid."})
    except Exception as exc:
        code, message = classify_error(exc)
        status = 401 if code == "invalid_api_key" else 429 if code == "rate_limited" else 400
        return JSONResponse({"success": False, "error": {"code": code, "message": message}}, status_code=status)


@app.post("/api/stream/extract-email")
async def extract_email_stream(
    request: Request,
    payload: EmailRequest,
    x_groq_api_key: Annotated[str | None, Header()] = None,
):
    key = require_key(x_groq_api_key)
    return stream_workflow(
        request,
        "email extraction",
        payload.model,
        {"characters": len(payload.raw_email)},
        lambda emitter: extract_email(key, payload, emitter),
    )


@app.post("/api/stream/search-agent")
async def search_agent_stream(
    request: Request,
    payload: SearchRequest,
    x_groq_api_key: Annotated[str | None, Header()] = None,
):
    key = require_key(x_groq_api_key)
    return stream_workflow(
        request,
        "ReAct web research",
        payload.model,
        {"question_characters": len(payload.question)},
        lambda emitter: run_search_agent(key, payload, emitter),
    )


@app.post("/api/stream/travel-plan")
async def travel_plan_stream(
    request: Request,
    payload: TravelRequest,
    x_groq_api_key: Annotated[str | None, Header()] = None,
):
    key = require_key(x_groq_api_key)
    return stream_workflow(
        request,
        "multi-agent travel planning",
        payload.model,
        {
            "origin": payload.origin,
            "destination": payload.destination,
            "dates": f"{payload.start_date} to {payload.end_date}",
            "travelers": payload.travelers,
        },
        lambda emitter: plan_travel(key, payload, emitter),
    )

