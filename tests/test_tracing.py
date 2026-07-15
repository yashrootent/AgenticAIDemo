import json

from backend.tracing import TraceEmitter, encode_sse, redact_text, sanitize_detail


def test_trace_sequence_is_monotonic():
    emitter = TraceEmitter("demo", "model")
    first = emitter.event("run_started", "Start")
    second = emitter.event("stage_started", "Stage")
    assert first["sequence"] == 1
    assert second["sequence"] == 2
    assert first["run_id"] == second["run_id"]


def test_trace_removes_sensitive_keys_and_values():
    detail = sanitize_detail(
        {
            "api_key": "test-secret-value",
            "Authorization": "Bearer top-secret",
            "prompt": "hidden instructions",
            "query": "look up " + "Bearer " + "definitely-not-a-real-token",
            "nested": {"reasoning": "private", "safe": "visible"},
        }
    )
    serialized = json.dumps(detail)
    assert "secretsecret" not in serialized
    assert "hidden instructions" not in serialized
    assert "private" not in serialized
    assert "[REDACTED]" in serialized
    assert detail["nested"]["safe"] == "visible"


def test_redact_text_truncates_previews():
    assert redact_text("x" * 20, limit=8) == "xxxxxxx…"


def test_sse_encoding_contains_event_and_json_data():
    emitter = TraceEmitter("demo", "model")
    encoded = encode_sse(emitter.event("heartbeat", "Still working"))
    assert encoded.startswith("event: heartbeat\ndata: {")
    assert encoded.endswith("\n\n")


def test_terminal_result_is_redacted_but_not_truncated():
    emitter = TraceEmitter("demo", "model")
    long_content = "safe " * 500
    event = emitter.event(
        "result",
        "Ready",
        detail={"data": {"content": long_content, "api_key": "test-secret-value"}},
    )
    assert event["detail"]["data"]["content"] == long_content
    assert "api_key" not in event["detail"]["data"]
