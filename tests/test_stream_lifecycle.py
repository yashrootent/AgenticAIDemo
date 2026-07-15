from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from backend.tracing import stream_workflow
from frontend.sse import parse_sse_lines

demo_app = FastAPI()


@demo_app.post("/success")
async def success(request: Request):
    async def workflow(emitter):
        await emitter.emit("stage_started", "Working", stage_id="demo", agent="demo_agent")
        await emitter.emit("stage_completed", "Done", stage_id="demo", agent="demo_agent")
        return {"content": "complete result " * 100}

    return stream_workflow(request, "test", "model", {"safe": True}, workflow)


@demo_app.post("/failure")
async def failure(request: Request):
    async def workflow(_emitter):
        raise RuntimeError("internal secret implementation detail")

    return stream_workflow(request, "test", "model", {}, workflow)


def events_from(path: str):
    response = TestClient(demo_app).post(path)
    assert response.status_code == 200
    return list(parse_sse_lines(response.text.splitlines()))


def test_success_stream_has_one_result_and_ordered_lifecycle():
    events = events_from("/success")
    kinds = [event["event_type"] for event in events]
    assert kinds[0] == "run_started"
    assert kinds[-2:] == ["result", "run_completed"]
    assert kinds.count("result") == 1
    assert kinds.count("error") == 0
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
    assert len(events[-2]["detail"]["data"]["content"]) > 600


def test_failure_stream_is_sanitized_and_terminal():
    events = events_from("/failure")
    kinds = [event["event_type"] for event in events]
    assert kinds[-2:] == ["error", "run_completed"]
    assert kinds.count("error") == 1
    assert "internal secret" not in str(events)
