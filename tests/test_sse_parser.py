from frontend.sse import parse_sse_lines


def test_parser_reads_multiple_sse_events():
    lines = [
        "event: run_started",
        'data: {"sequence": 1, "title": "Start"}',
        "",
        "event: run_completed",
        'data: {"sequence": 2, "title": "Done"}',
        "",
    ]
    events = list(parse_sse_lines(lines))
    assert [event["event_type"] for event in events] == ["run_started", "run_completed"]
    assert [event["sequence"] for event in events] == [1, 2]


def test_parser_supports_multiline_data():
    lines = ["event: note", 'data: {"text":', 'data: "hello"}', ""]
    assert list(parse_sse_lines(lines))[0]["text"] == "hello"

