import asyncio
from datetime import date, timedelta

from langchain.messages import AIMessage

from backend.schemas import (
    BudgetItem,
    EmailExtraction,
    EmailRequest,
    ItineraryDay,
    ItineraryDraft,
    ReviewedTravelPlan,
    SearchRequest,
    Source,
    TravelRequest,
)
from backend.tracing import TraceEmitter
from backend import workflows


def drain_events(emitter: TraceEmitter):
    events = []
    while not emitter.queue.empty():
        events.append(emitter.queue.get_nowait())
    return events


def test_email_workflow_with_mocked_groq(monkeypatch):
    class FakeStructured:
        async def ainvoke(self, _messages):
            return EmailExtraction(
                subject="Demo",
                content="Please send the report.",
                intent="request",
                intent_explanation="The sender asks for a report.",
            )

    class FakeModel:
        def with_structured_output(self, _schema, **_kwargs):
            return FakeStructured()

    monkeypatch.setattr(workflows, "make_model", lambda *_args, **_kwargs: FakeModel())
    emitter = TraceEmitter("email", "model")
    result = asyncio.run(
        workflows.extract_email(
            "test-key-not-secret",
            EmailRequest(raw_email="Subject: Demo\n\nPlease send the report."),
            emitter,
        )
    )
    events = drain_events(emitter)
    assert result["intent"] == "request"
    assert events[0]["event_type"] == "stage_started"
    assert events[-1]["event_type"] == "stage_completed"


def test_search_tool_stops_after_six_iterations(monkeypatch):
    async def fake_search(query, **_kwargs):
        return [Source(title=query, url=f"https://example.com/{query}")]

    monkeypatch.setattr(workflows, "search_web", fake_search)

    async def run():
        emitter = TraceEmitter("search", "model")
        sources, queries = [], []
        search_tool = workflows.build_search_tool(emitter, "search", sources, queries)
        for index in range(6):
            await search_tool.ainvoke({"query": f"query-{index}"})
        seventh = await search_tool.ainvoke({"query": "query-7"})
        return queries, seventh

    queries, seventh = asyncio.run(run())
    assert len(queries) == 6
    assert "iteration limit" in seventh.lower()


def test_travel_agent_handoffs_with_mocked_groq(monkeypatch):
    draft = ItineraryDraft(
        overview="A compact trip",
        days=[ItineraryDay(day=1, date="2026-08-15", title="Arrival", activities=["Check in"])],
    )
    reviewed = ReviewedTravelPlan(
        overview="Reviewed trip",
        days=draft.days,
        budget_breakdown=[BudgetItem(category="Stay", estimated_cost=500, note="Estimate")],
        total_estimate=500,
        currency="USD",
        risks=["Availability may change"],
        recommendations=["Book early"],
        disclaimer="All prices and availability are estimates.",
    )

    class FakeRunnable:
        def __init__(self, output):
            self.output = output

        async def ainvoke(self, _messages):
            return self.output

    class FakeModel:
        def with_structured_output(self, schema, **_kwargs):
            return FakeRunnable(draft if schema is ItineraryDraft else reviewed)

    class FakeAgent:
        async def ainvoke(self, _input, config=None):
            return {"messages": [AIMessage(content="Current destination research with sources.")]}

    monkeypatch.setattr(workflows, "make_model", lambda *_args, **_kwargs: FakeModel())
    monkeypatch.setattr(workflows, "create_agent", lambda *_args, **_kwargs: FakeAgent())

    payload = TravelRequest(
        origin="Mumbai",
        destination="Tokyo",
        start_date=date.today() + timedelta(days=30),
        end_date=date.today() + timedelta(days=30),
        travelers=2,
        budget=2000,
        currency="USD",
        interests=["Food"],
    )
    emitter = TraceEmitter("travel", payload.model)
    result = asyncio.run(workflows.plan_travel("test-key-not-secret", payload, emitter))
    events = drain_events(emitter)
    handoffs = [event for event in events if event["event_type"] == "handoff"]
    completed_agents = [event["agent"] for event in events if event["event_type"] == "stage_completed"]

    assert len(handoffs) == 2
    assert completed_agents == ["destination_researcher", "itinerary_planner", "budget_reviewer"]
    assert result["final_plan"]["total_estimate"] == 500
