from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable
from uuid import uuid4

from fastapi import Request
from starlette.responses import StreamingResponse

from backend.config import HEARTBEAT_SECONDS, MAX_TRACE_PREVIEW

BLOCKED_KEYS = ("api_key", "authorization", "prompt", "messages", "reasoning", "stack", "traceback")
SECRET_PATTERNS = (
    re.compile(r"gsk_[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]+"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_text(value: str, limit: int = MAX_TRACE_PREVIEW) -> str:
    cleaned = value
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned


def sanitize_detail(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [sanitize_detail(item) for item in value[:20]]
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in list(value.items())[:30]:
            normalized = str(key).lower()
            if any(blocked in normalized for blocked in BLOCKED_KEYS):
                continue
            safe[str(key)] = sanitize_detail(item)
        return safe
    return redact_text(str(value))


def sanitize_result(value: Any) -> Any:
    """Redact secrets without truncating a validated terminal result."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        cleaned = value
        for pattern in SECRET_PATTERNS:
            cleaned = pattern.sub("[REDACTED]", cleaned)
        return cleaned
    if isinstance(value, list):
        return [sanitize_result(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): sanitize_result(item)
            for key, item in value.items()
            if not any(blocked in str(key).lower() for blocked in BLOCKED_KEYS)
        }
    return sanitize_result(str(value))


class TraceEmitter:
    def __init__(self, workflow: str, model: str) -> None:
        self.workflow = workflow
        self.model = model
        self.run_id = str(uuid4())
        self.sequence = 0
        self.started = time.monotonic()
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def event(
        self,
        event_type: str,
        title: str,
        *,
        stage_id: str | None = None,
        agent: str | None = None,
        detail: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> dict[str, Any]:
        self.sequence += 1
        return {
            "run_id": self.run_id,
            "sequence": self.sequence,
            "event_type": event_type,
            "timestamp": utc_now(),
            "stage_id": stage_id,
            "agent": agent,
            "title": title,
            "detail": sanitize_result(detail or {}) if event_type == "result" else sanitize_detail(detail or {}),
            "duration_ms": duration_ms,
        }

    async def emit(self, event_type: str, title: str, **kwargs: Any) -> None:
        await self.queue.put(self.event(event_type, title, **kwargs))


def classify_error(exc: Exception) -> tuple[str, str]:
    status = getattr(exc, "status_code", None)
    message = str(exc).lower()
    if status == 401 or "invalid api key" in message or "authentication" in message:
        return "invalid_api_key", "The Groq API key was rejected. Check the key and try again."
    if status == 403:
        return "model_not_allowed", "This Groq project cannot use the selected model. Choose another model or update its permissions."
    if status == 429 or "rate limit" in message:
        return "rate_limited", "Groq rate limit reached. Wait briefly and try again."
    if isinstance(exc, asyncio.TimeoutError) or "timeout" in message:
        return "timeout", "The operation timed out. Try a narrower request."
    if "recursion limit" in message:
        return "iteration_limit", "The agent reached its maximum number of steps before completing."
    if isinstance(exc, ValueError):
        return "validation_error", redact_text(str(exc), 240)
    return "workflow_failed", "The workflow could not complete. Please retry."


def encode_sse(event: dict[str, Any]) -> str:
    return f"event: {event['event_type']}\ndata: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def stream_workflow(
    request: Request,
    workflow_name: str,
    model: str,
    input_summary: dict[str, Any],
    workflow: Callable[[TraceEmitter], Awaitable[dict[str, Any]]],
) -> StreamingResponse:
    async def generate() -> AsyncIterator[str]:
        emitter = TraceEmitter(workflow_name, model)
        yield encode_sse(
            emitter.event(
                "run_started",
                f"Started {workflow_name}",
                detail={"workflow": workflow_name, "model": model, "input_summary": input_summary},
            )
        )
        task = asyncio.create_task(workflow(emitter))
        final_status = "completed"

        try:
            while True:
                if await request.is_disconnected():
                    final_status = "cancelled"
                    task.cancel()
                    break
                if task.done() and emitter.queue.empty():
                    try:
                        result = task.result()
                        yield encode_sse(emitter.event("result", "Validated result ready", detail={"data": result}))
                    except asyncio.CancelledError:
                        final_status = "cancelled"
                    except Exception as exc:  # The client gets a deliberately sanitized error.
                        final_status = "failed"
                        code, message = classify_error(exc)
                        yield encode_sse(
                            emitter.event(
                                "error",
                                "Workflow failed",
                                detail={"code": code, "message": message},
                            )
                        )
                    break
                try:
                    queued = await asyncio.wait_for(emitter.queue.get(), timeout=HEARTBEAT_SECONDS)
                    yield encode_sse(queued)
                except asyncio.TimeoutError:
                    yield encode_sse(emitter.event("heartbeat", "Still working"))
        finally:
            if not task.done():
                task.cancel()
            duration = int((time.monotonic() - emitter.started) * 1000)
            if final_status != "cancelled":
                yield encode_sse(
                    emitter.event(
                        "run_completed",
                        f"Run {final_status}",
                        detail={"status": final_status},
                        duration_ms=duration,
                    )
                )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
