from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

import requests


def parse_sse_lines(lines: Iterable[str | bytes]) -> Iterator[dict[str, Any]]:
    event_name = "message"
    data_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        line = line.rstrip("\r")
        if not line:
            if data_lines:
                event = json.loads("\n".join(data_lines))
                event.setdefault("event_type", event_name)
                yield event
            event_name = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        event = json.loads("\n".join(data_lines))
        event.setdefault("event_type", event_name)
        yield event


def stream_events(
    backend_url: str,
    path: str,
    api_key: str,
    payload: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    with requests.post(
        f"{backend_url.rstrip('/')}{path}",
        headers={"X-Groq-API-Key": api_key, "Accept": "text/event-stream"},
        json=payload,
        stream=True,
        timeout=(10, 360),
    ) as response:
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = "The backend rejected the request."
            raise RuntimeError(str(detail))
        yield from parse_sse_lines(response.iter_lines(decode_unicode=True))

