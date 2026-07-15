# Groq BYOK Agentic AI Demo

A local Streamlit + FastAPI application that demonstrates three increasingly agentic patterns with a Groq key supplied by the user:

1. Structured email subject/content/intent extraction.
2. A single ReAct-style web research agent using DuckDuckGo.
3. A destination researcher, itinerary planner, and budget reviewer working sequentially.

Every workflow streams safe operational events to Streamlit: stages, tool calls, search queries, sources, handoffs, retries, validation, and timings. It deliberately does **not** expose chain-of-thought, raw prompts, credentials, stack traces, or provider payloads.

## Prerequisites

- Python 3.11 or newer. On this Mac, `/opt/homebrew/bin/python3.11` is available.
- A [Groq API key](https://console.groq.com/keys).
- Internet access for Groq and DuckDuckGo.

## Setup

```bash
./scripts/setup.sh
```

If Python 3.11 is installed somewhere else:

```bash
PYTHON_BIN=/path/to/python3.11 ./scripts/setup.sh
```

## Run

Open two terminals from this directory.

Terminal 1:

```bash
./scripts/start_backend.sh
```

Terminal 2:

```bash
./scripts/start_frontend.sh
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501), enter a Groq key in the sidebar, choose a model, and run any tab.

The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Tests

```bash
./scripts/test.sh
```

Tests use mocks and validation boundaries; no Groq key is required. To smoke-test a real key, use the sidebar validation action and run a small email extraction.

## API and BYOK behavior

- `GET /health`
- `POST /api/validate-key`
- `POST /api/stream/extract-email`
- `POST /api/stream/search-agent`
- `POST /api/stream/travel-plan`

The three workflow endpoints are POST-based Server-Sent Event streams. The key is carried in the `X-Groq-API-Key` header and used only to construct the request-scoped `ChatGroq` client. It is never written to `.env`, server state, trace details, or application logs.

## Trace event lifecycle

Streams start with `run_started`, emit stage/model/tool/handoff/validation events and heartbeats, then emit exactly one `result` or `error`, followed by `run_completed`. Event `sequence` values are monotonically increasing within a run.

## Limitations

- This is a local demonstration, not a production multi-user service.
- Search depends on public DuckDuckGo availability.
- Travel prices and availability are estimates; the app does not book anything.
- Backend workflows are stateless. Streamlit stores completed results only for the active browser session.

