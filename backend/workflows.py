from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, TypeVar
from urllib.parse import urlparse

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_groq import ChatGroq

from backend.config import MAX_SEARCH_ITERATIONS
from backend.schemas import (
    EmailExtraction,
    EmailRequest,
    ItineraryDraft,
    ReviewedTravelPlan,
    SearchRequest,
    Source,
    TravelRequest,
)
from backend.search import dedupe_sources, search_web
from backend.tracing import TraceEmitter, classify_error

T = TypeVar("T")


def make_model(api_key: str, model: str, *, temperature: float = 0.1) -> ChatGroq:
    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=temperature,
        timeout=90,
        max_retries=1,
    )


async def invoke_with_trace_retry(
    operation: Callable[[], Awaitable[T]],
    emitter: TraceEmitter,
    *,
    stage_id: str,
    agent: str,
    attempts: int = 2,
) -> T:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            last_error = exc
            code, _ = classify_error(exc)
            if attempt >= attempts or code in {"invalid_api_key", "model_not_allowed", "rate_limited"}:
                raise
            await emitter.emit(
                "retry",
                f"Retrying {agent}",
                stage_id=stage_id,
                agent=agent,
                detail={"attempt": attempt + 1, "reason": code},
            )
            await asyncio.sleep(0.35 * attempt)
    assert last_error is not None
    raise last_error


def message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def final_agent_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    return message_text(messages[-1]) if messages else ""


async def extract_email(api_key: str, payload: EmailRequest, emitter: TraceEmitter) -> dict[str, Any]:
    stage = "email_extraction"
    started = time.monotonic()
    await emitter.emit("stage_started", "Validating pasted email", stage_id=stage, agent="email_extractor")
    await emitter.emit(
        "validation_completed",
        "Email input accepted",
        stage_id=stage,
        agent="email_extractor",
        detail={"characters": len(payload.raw_email)},
    )
    await emitter.emit(
        "model_started",
        "Extracting structured email fields",
        stage_id=stage,
        agent="email_extractor",
        detail={"model": payload.model, "instruction": "Extract subject, cleaned content, and intent"},
    )
    model = make_model(api_key, payload.model, temperature=0)
    structured = model.with_structured_output(EmailExtraction, method="json_schema")
    messages = [
        ("system", "You extract email fields accurately. Do not invent a subject. Remove signatures and quoted reply history from content."),
        ("human", payload.raw_email),
    ]
    extraction = await invoke_with_trace_retry(
        lambda: structured.ainvoke(messages),
        emitter,
        stage_id=stage,
        agent="email_extractor",
    )
    if not isinstance(extraction, EmailExtraction):
        extraction = EmailExtraction.model_validate(extraction)
    await emitter.emit("validation_started", "Checking structured response", stage_id=stage, agent="email_extractor")
    result = extraction.model_dump()
    await emitter.emit(
        "validation_completed",
        "Structured email fields validated",
        stage_id=stage,
        agent="email_extractor",
        detail={"fields": list(result)},
    )
    await emitter.emit(
        "stage_completed",
        "Email extraction complete",
        stage_id=stage,
        agent="email_extractor",
        detail={"output": {"subject": result["subject"], "intent": result["intent"]}},
        duration_ms=int((time.monotonic() - started) * 1000),
    )
    return result


def build_search_tool(emitter: TraceEmitter, stage: str, source_store: list[Source], query_store: list[str]):
    @tool("web_search")
    async def web_search_tool(query: str) -> str:
        """Search the public web for current, factual information and return titled sources."""
        if len(query_store) >= MAX_SEARCH_ITERATIONS:
            return json.dumps({"error": "Search iteration limit reached; synthesize the answer now."})
        iteration = len(query_store) + 1
        query_store.append(query)
        started = time.monotonic()
        await emitter.emit(
            "tool_started",
            f"Web search {iteration}",
            stage_id=stage,
            agent="web_search_agent" if stage == "search" else "destination_researcher",
            detail={"tool": "DuckDuckGo", "query": query, "iteration": iteration},
        )
        try:
            results = await search_web(query)
        except Exception:
            await emitter.emit(
                "retry",
                "Search provider did not respond",
                stage_id=stage,
                agent="web_search_agent" if stage == "search" else "destination_researcher",
                detail={"attempt": 3, "reason": "search_unavailable"},
            )
            raise
        source_store.extend(results)
        await emitter.emit(
            "tool_completed",
            f"Found {len(results)} web results",
            stage_id=stage,
            agent="web_search_agent" if stage == "search" else "destination_researcher",
            detail={
                "query": query,
                "result_count": len(results),
                "sources": [{"title": item.title, "domain": urlparse(item.url).netloc, "url": item.url} for item in results],
            },
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return json.dumps([item.model_dump() for item in results], ensure_ascii=False)

    return web_search_tool


async def run_search_agent(api_key: str, payload: SearchRequest, emitter: TraceEmitter) -> dict[str, Any]:
    stage = "search"
    started = time.monotonic()
    sources: list[Source] = []
    queries: list[str] = []
    await emitter.emit(
        "stage_started",
        "Starting ReAct research loop",
        stage_id=stage,
        agent="web_search_agent",
        detail={"maximum_iterations": MAX_SEARCH_ITERATIONS},
    )
    await emitter.emit(
        "model_started",
        "Agent is deciding what evidence it needs",
        stage_id=stage,
        agent="web_search_agent",
        detail={"model": payload.model, "instruction": "Research and answer with source citations"},
    )
    model = make_model(api_key, payload.model)
    search_tool = build_search_tool(emitter, stage, sources, queries)
    agent = create_agent(
        model,
        tools=[search_tool],
        name="web_search_agent",
        system_prompt=(
            "You are a careful web research agent. Use web_search for current or factual claims. "
            "Run no more than six searches. Synthesize a concise answer and cite source URLs from tool results."
        ),
    )
    result = await invoke_with_trace_retry(
        lambda: agent.ainvoke(
            {"messages": [HumanMessage(content=payload.question)]},
            config={"recursion_limit": 16},
        ),
        emitter,
        stage_id=stage,
        agent="web_search_agent",
    )
    answer = final_agent_text(result)
    unique_sources = dedupe_sources(sources)
    await emitter.emit("validation_started", "Checking answer and sources", stage_id=stage, agent="web_search_agent")
    await emitter.emit(
        "validation_completed",
        "Research output assembled",
        stage_id=stage,
        agent="web_search_agent",
        detail={"searches": len(queries), "unique_sources": len(unique_sources)},
    )
    await emitter.emit(
        "stage_completed",
        "Web research complete",
        stage_id=stage,
        agent="web_search_agent",
        detail={"output": answer, "search_queries": queries},
        duration_ms=int((time.monotonic() - started) * 1000),
    )
    return {
        "answer": answer,
        "sources": [item.model_dump() for item in unique_sources],
        "search_queries": queries,
        "iterations": len(queries),
    }


def travel_requirements(payload: TravelRequest) -> dict[str, Any]:
    return {
        "origin": payload.origin,
        "destination": payload.destination,
        "start_date": payload.start_date.isoformat(),
        "end_date": payload.end_date.isoformat(),
        "travelers": payload.travelers,
        "budget": payload.budget,
        "currency": payload.currency.upper(),
        "interests": payload.interests,
        "pace": payload.pace,
        "notes": payload.notes,
    }


async def plan_travel(api_key: str, payload: TravelRequest, emitter: TraceEmitter) -> dict[str, Any]:
    requirements = travel_requirements(payload)
    sources: list[Source] = []
    queries: list[str] = []
    model = make_model(api_key, payload.model)

    research_stage = "destination_researcher"
    research_started = time.monotonic()
    await emitter.emit("stage_started", "Researching destination", stage_id=research_stage, agent=research_stage)
    await emitter.emit(
        "model_started",
        "Researcher is selecting current travel evidence",
        stage_id=research_stage,
        agent=research_stage,
        detail={"model": payload.model, "instruction": "Research attractions, transport, and practical constraints"},
    )
    search_tool = build_search_tool(emitter, research_stage, sources, queries)
    researcher = create_agent(
        model,
        tools=[search_tool],
        name=research_stage,
        system_prompt=(
            "You are a destination researcher. Search for current attractions, local transport, closures or rules, "
            "neighborhood guidance, and practical travel tips. Use no more than six searches. Cite URLs. "
            "Do not claim live prices or availability."
        ),
    )
    research_result = await invoke_with_trace_retry(
        lambda: researcher.ainvoke(
            {"messages": [HumanMessage(content=f"Research this trip:\n{json.dumps(requirements, ensure_ascii=False)}")]},
            config={"recursion_limit": 16},
        ),
        emitter,
        stage_id=research_stage,
        agent=research_stage,
    )
    research = final_agent_text(research_result)
    unique_sources = dedupe_sources(sources)
    await emitter.emit(
        "stage_completed",
        "Destination research complete",
        stage_id=research_stage,
        agent=research_stage,
        detail={"output": research, "source_count": len(unique_sources)},
        duration_ms=int((time.monotonic() - research_started) * 1000),
    )
    await emitter.emit(
        "handoff",
        "Research handed to itinerary planner",
        stage_id="itinerary_planner",
        agent="itinerary_planner",
        detail={"from": research_stage, "to": "itinerary_planner", "artifacts": ["research", "sources", "requirements"]},
    )

    planner_stage = "itinerary_planner"
    planner_started = time.monotonic()
    await emitter.emit("stage_started", "Building day-by-day itinerary", stage_id=planner_stage, agent=planner_stage)
    await emitter.emit(
        "model_started",
        "Planner is balancing time, pace, and interests",
        stage_id=planner_stage,
        agent=planner_stage,
        detail={"model": payload.model, "instruction": "Create a feasible structured itinerary"},
    )
    planner = model.with_structured_output(ItineraryDraft, method="json_schema")
    planner_messages = [
        (
            "system",
            "You are an itinerary planner. Produce one day for every trip date, respect the requested pace, "
            "group nearby activities, and use only evidence supplied by the researcher. Do not invent bookings.",
        ),
        (
            "human",
            f"Requirements:\n{json.dumps(requirements, ensure_ascii=False)}\n\nResearch:\n{research}",
        ),
    ]
    draft = await invoke_with_trace_retry(
        lambda: planner.ainvoke(planner_messages),
        emitter,
        stage_id=planner_stage,
        agent=planner_stage,
    )
    if not isinstance(draft, ItineraryDraft):
        draft = ItineraryDraft.model_validate(draft)
    draft_data = draft.model_dump()
    await emitter.emit(
        "stage_completed",
        "Draft itinerary complete",
        stage_id=planner_stage,
        agent=planner_stage,
        detail={"output": draft_data},
        duration_ms=int((time.monotonic() - planner_started) * 1000),
    )
    await emitter.emit(
        "handoff",
        "Draft handed to budget reviewer",
        stage_id="budget_reviewer",
        agent="budget_reviewer",
        detail={"from": planner_stage, "to": "budget_reviewer", "artifacts": ["draft_itinerary", "research", "requirements"]},
    )

    reviewer_stage = "budget_reviewer"
    reviewer_started = time.monotonic()
    await emitter.emit("stage_started", "Reviewing feasibility and budget", stage_id=reviewer_stage, agent=reviewer_stage)
    await emitter.emit(
        "model_started",
        "Reviewer is checking schedule and estimated costs",
        stage_id=reviewer_stage,
        agent=reviewer_stage,
        detail={"model": payload.model, "instruction": "Review feasibility and return the final estimated plan"},
    )
    reviewer = model.with_structured_output(ReviewedTravelPlan, method="json_schema")
    reviewer_messages = [
        (
            "system",
            "You are a travel budget and quality reviewer. Correct infeasible scheduling, estimate costs by category "
            "in the requested currency, compare the estimate with the stated budget, and explicitly say all prices and "
            "availability are estimates requiring verification. Never imply a booking was made.",
        ),
        (
            "human",
            f"Requirements:\n{json.dumps(requirements, ensure_ascii=False)}\n\n"
            f"Research:\n{research}\n\nDraft:\n{json.dumps(draft_data, ensure_ascii=False)}",
        ),
    ]
    reviewed = await invoke_with_trace_retry(
        lambda: reviewer.ainvoke(reviewer_messages),
        emitter,
        stage_id=reviewer_stage,
        agent=reviewer_stage,
    )
    if not isinstance(reviewed, ReviewedTravelPlan):
        reviewed = ReviewedTravelPlan.model_validate(reviewed)
    reviewed_data = reviewed.model_dump()
    await emitter.emit("validation_started", "Validating final travel plan", stage_id=reviewer_stage, agent=reviewer_stage)
    await emitter.emit(
        "validation_completed",
        "Final travel plan validated",
        stage_id=reviewer_stage,
        agent=reviewer_stage,
        detail={"days": len(reviewed.days), "currency": reviewed.currency},
    )
    await emitter.emit(
        "stage_completed",
        "Travel plan reviewed",
        stage_id=reviewer_stage,
        agent=reviewer_stage,
        detail={"output": reviewed_data},
        duration_ms=int((time.monotonic() - reviewer_started) * 1000),
    )
    return {
        "requirements": requirements,
        "research": research,
        "draft_itinerary": draft_data,
        "final_plan": reviewed_data,
        "sources": [item.model_dump() for item in unique_sources],
        "search_queries": queries,
    }

