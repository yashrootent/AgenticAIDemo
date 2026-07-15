from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Any, Callable

import requests
import streamlit as st

from frontend.sse import stream_events

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
MODELS = {
    "GPT-OSS 120B · best quality": "openai/gpt-oss-120b",
    "GPT-OSS 20B · faster": "openai/gpt-oss-20b",
}
TERMINAL_EVENTS = {"result", "error", "run_completed"}

st.set_page_config(page_title="Agentic AI Lab", page_icon="✦", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1280px; padding-top: 2rem;}
    .hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(120,120,120,.25); border-radius: 18px;
           background: linear-gradient(135deg, rgba(99,102,241,.13), rgba(14,165,233,.08)); margin-bottom: 1rem;}
    .hero h1 {margin: 0 0 .35rem 0; font-size: 2.25rem;}
    .hero p {margin: 0; opacity: .75;}
    .metric-card {border: 1px solid rgba(120,120,120,.25); border-radius: 12px; padding: .9rem 1rem; min-height: 95px;}
    .trace-event {border-left: 3px solid #6366f1; padding: .2rem .75rem; margin: .35rem 0;}
    .trace-meta {font-size: .78rem; opacity: .65;}
    </style>
    <div class="hero">
      <h1>✦ Agentic AI Lab</h1>
      <p>One Groq key. Three patterns. Every safe operational step visible as it happens.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def initialize_state() -> None:
    defaults = {
        "groq_key": "",
        "key_valid": False,
        "selected_model_label": next(iter(MODELS)),
    }
    for prefix in ("email", "search", "travel"):
        defaults[f"{prefix}_trace"] = []
        defaults[f"{prefix}_result"] = None
        defaults[f"{prefix}_error"] = None
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


def backend_is_healthy() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


with st.sidebar:
    st.header("Bring your own key")
    st.caption("Kept only in this Streamlit session and forwarded per request.")
    entered_key = st.text_input(
        "Groq API key",
        value=st.session_state.groq_key,
        type="password",
        placeholder="gsk_…",
    )
    if entered_key != st.session_state.groq_key:
        st.session_state.groq_key = entered_key
        st.session_state.key_valid = False
    st.selectbox("Model", list(MODELS), key="selected_model_label")
    model = MODELS[st.session_state.selected_model_label]

    left, right = st.columns(2)
    if left.button("Validate", use_container_width=True, disabled=not bool(entered_key)):
        try:
            response = requests.post(
                f"{BACKEND_URL}/api/validate-key",
                headers={"X-Groq-API-Key": entered_key},
                json={"model": model},
                timeout=100,
            )
            body = response.json()
            st.session_state.key_valid = bool(response.ok and body.get("success"))
            if st.session_state.key_valid:
                st.success("Key validated")
            else:
                st.error(body.get("error", {}).get("message", "Key validation failed"))
        except requests.RequestException:
            st.session_state.key_valid = False
            st.error("Backend is unavailable")
    if right.button("Clear", use_container_width=True):
        st.session_state.groq_key = ""
        st.session_state.key_valid = False
        st.rerun()

    if backend_is_healthy():
        st.success("● FastAPI connected")
    else:
        st.error("● FastAPI offline")
    if entered_key and not st.session_state.key_valid:
        st.info("You can run directly or validate the key first.")
    st.divider()
    st.caption("Trace policy")
    st.caption("Shows tools, queries, sources, timings, retries, and handoffs. Hidden reasoning and raw prompts are never displayed.")


EVENT_ICONS = {
    "run_started": "▶️",
    "stage_started": "🧩",
    "model_started": "🧠",
    "tool_started": "🔎",
    "tool_completed": "✅",
    "handoff": "🤝",
    "validation_started": "🔬",
    "validation_completed": "☑️",
    "retry": "🔁",
    "stage_completed": "🏁",
    "result": "✨",
    "error": "⚠️",
    "run_completed": "⏹️",
    "heartbeat": "💓",
}


def event_progress(events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.0
    latest = events[-1].get("event_type")
    if latest == "run_completed":
        return 1.0
    if latest == "error":
        return 1.0
    stages_started = sum(event.get("event_type") == "stage_started" for event in events)
    stages_done = sum(event.get("event_type") == "stage_completed" for event in events)
    if stages_started:
        return min(0.92, (stages_done + 0.35) / stages_started)
    return 0.08


def render_event(event: dict[str, Any]) -> None:
    event_type = event.get("event_type", "message")
    icon = EVENT_ICONS.get(event_type, "•")
    sequence = event.get("sequence", "–")
    title = event.get("title", event_type.replace("_", " ").title())
    duration = event.get("duration_ms")
    meta = f"#{sequence} · {event_type.replace('_', ' ')}"
    if event.get("agent"):
        meta += f" · {event['agent']}"
    if duration is not None:
        meta += f" · {duration / 1000:.2f}s"
    st.markdown(f"<div class='trace-event'><b>{icon} {title}</b><div class='trace-meta'>{meta}</div></div>", unsafe_allow_html=True)
    detail = event.get("detail") or {}
    if detail and event_type not in {"heartbeat", "run_started", "run_completed", "result"}:
        with st.expander("Details", expanded=event_type in {"tool_started", "tool_completed", "handoff", "retry", "error"}):
            if event_type == "error":
                st.error(detail.get("message", "Workflow failed"))
            elif detail.get("sources"):
                remaining = {key: value for key, value in detail.items() if key != "sources"}
                if remaining:
                    st.json(remaining)
                for source in detail["sources"]:
                    st.markdown(f"- [{source.get('title', 'Source')}]({source.get('url', '#')}) · `{source.get('domain', '')}`")
            elif isinstance(detail.get("output"), str):
                st.markdown(detail["output"])
            else:
                st.json(detail)


def render_trace(events: list[dict[str, Any]]) -> None:
    visible = [event for event in events if event.get("event_type") != "heartbeat"]
    for event in visible:
        render_event(event)


def require_key() -> str | None:
    key = st.session_state.groq_key.strip()
    if not key:
        st.error("Add your Groq API key in the sidebar first.")
        return None
    return key


def run_stream(prefix: str, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    key = require_key()
    if not key:
        return None
    payload["model"] = MODELS[st.session_state.selected_model_label]
    st.session_state[f"{prefix}_trace"] = []
    st.session_state[f"{prefix}_result"] = None
    st.session_state[f"{prefix}_error"] = None
    events: list[dict[str, Any]] = []
    result: dict[str, Any] | None = None

    progress = st.progress(0, text="Connecting to FastAPI…")
    timeline = st.empty()
    with st.status("Starting workflow…", expanded=True) as status:
        try:
            for event in stream_events(BACKEND_URL, path, key, payload):
                events.append(event)
                st.session_state[f"{prefix}_trace"] = events.copy()
                kind = event.get("event_type")
                title = event.get("title", "Working…")
                if kind != "heartbeat":
                    status.update(label=title, state="running", expanded=True)
                progress.progress(event_progress(events), text=title)
                with timeline.container():
                    st.subheader("Live execution trace")
                    render_trace(events)
                if kind == "result":
                    result = (event.get("detail") or {}).get("data")
                    st.session_state[f"{prefix}_result"] = result
                elif kind == "error":
                    error = (event.get("detail") or {}).get("message", "Workflow failed")
                    st.session_state[f"{prefix}_error"] = error
            if st.session_state[f"{prefix}_error"]:
                status.update(label="Workflow failed", state="error", expanded=True)
            else:
                status.update(label="Workflow complete", state="complete", expanded=False)
                progress.progress(1.0, text="Complete")
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            message = str(exc) or "Could not reach the backend."
            st.session_state[f"{prefix}_error"] = message
            status.update(label="Connection failed", state="error", expanded=True)
            st.error(message)
    return result


def clear_run(prefix: str) -> None:
    st.session_state[f"{prefix}_trace"] = []
    st.session_state[f"{prefix}_result"] = None
    st.session_state[f"{prefix}_error"] = None


def render_saved_run(prefix: str) -> None:
    events = st.session_state[f"{prefix}_trace"]
    if events:
        with st.expander("Execution trace", expanded=False):
            render_trace(events)
    if st.session_state[f"{prefix}_error"]:
        st.error(st.session_state[f"{prefix}_error"])


def render_email_result(data: dict[str, Any]) -> None:
    st.subheader("Extracted email")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='metric-card'><small>SUBJECT</small><br><b>{}</b></div>".format(data.get("subject") or "Not present"), unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='metric-card'><small>INTENT</small><br><b>{}</b></div>".format(data.get("intent", "")), unsafe_allow_html=True)
    st.markdown("#### Cleaned content")
    st.write(data.get("content", ""))
    st.info(data.get("intent_explanation", ""))


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    st.markdown("#### Sources")
    for index, source in enumerate(sources, 1):
        st.markdown(f"{index}. [{source.get('title', 'Source')}]({source.get('url', '#')})")
        if source.get("snippet"):
            st.caption(source["snippet"])


def render_search_result(data: dict[str, Any]) -> None:
    st.subheader("Grounded answer")
    st.markdown(data.get("answer", ""))
    st.caption(f"{data.get('iterations', 0)} search iteration(s)")
    render_sources(data.get("sources", []))


def render_itinerary(plan: dict[str, Any]) -> None:
    st.markdown(plan.get("overview", ""))
    for day in plan.get("days", []):
        with st.expander(f"Day {day.get('day')} · {day.get('date')} · {day.get('title')}", expanded=True):
            for activity in day.get("activities", []):
                st.markdown(f"- {activity}")
            if day.get("transport"):
                st.caption("Transport: " + " · ".join(day["transport"]))
            if day.get("meals"):
                st.caption("Meals: " + " · ".join(day["meals"]))
            for note in day.get("notes", []):
                st.info(note)


def render_travel_result(data: dict[str, Any]) -> None:
    final = data.get("final_plan", {})
    st.subheader("Reviewed travel plan")
    render_itinerary(final)
    left, right = st.columns([1, 2])
    with left:
        st.metric("Estimated total", f"{final.get('currency', '')} {final.get('total_estimate', 0):,.2f}")
    with right:
        st.markdown("#### Budget estimate")
        for item in final.get("budget_breakdown", []):
            st.write(f"**{item.get('category')}** — {final.get('currency', '')} {item.get('estimated_cost', 0):,.2f}")
            st.caption(item.get("note", ""))
    if final.get("risks"):
        st.warning("\n".join(f"• {item}" for item in final["risks"]))
    if final.get("recommendations"):
        st.success("\n".join(f"• {item}" for item in final["recommendations"]))
    st.info(final.get("disclaimer", "Prices and availability are estimates and must be verified."))
    with st.expander("Researcher output"):
        st.markdown(data.get("research", ""))
    with st.expander("Planner draft"):
        render_itinerary(data.get("draft_itinerary", {}))
    render_sources(data.get("sources", []))


tab_email, tab_search, tab_travel = st.tabs(["01 · Email extractor", "02 · ReAct search agent", "03 · Multi-agent travel"])

with tab_email:
    st.markdown("### GenAI · Structured content extraction")
    st.caption("Paste a complete email. The chain extracts a subject, cleaned body, and intent.")
    with st.form("email_form"):
        raw_email = st.text_area(
            "Raw email",
            height=250,
            placeholder="Subject: Request for revised proposal\n\nHi team,\nCould you send the revised proposal by Friday?…",
        )
        submitted = st.form_submit_button("Extract content", type="primary", use_container_width=True)
    if submitted:
        result = run_stream("email", "/api/stream/extract-email", {"raw_email": raw_email})
        if result:
            render_email_result(result)
    elif st.session_state.email_result:
        render_email_result(st.session_state.email_result)
        render_saved_run("email")
    if st.button("Clear email result", key="clear_email"):
        clear_run("email")
        st.rerun()

with tab_search:
    st.markdown("### Single agent · ReAct web research")
    st.caption("Watch the agent decide, search, observe evidence, and synthesize a grounded answer.")
    with st.form("search_form"):
        question = st.text_input("Research question", placeholder="What changed recently in India's AI governance landscape?")
        submitted = st.form_submit_button("Run search agent", type="primary", use_container_width=True)
    if submitted:
        result = run_stream("search", "/api/stream/search-agent", {"question": question})
        if result:
            render_search_result(result)
    elif st.session_state.search_result:
        render_search_result(st.session_state.search_result)
        render_saved_run("search")
    if st.button("Clear search result", key="clear_search"):
        clear_run("search")
        st.rerun()

with tab_travel:
    st.markdown("### Multi-agent · Research → Plan → Review")
    st.caption("Three named agents hand off evidence and structured artifacts to produce a reviewed itinerary.")
    with st.form("travel_form"):
        col1, col2 = st.columns(2)
        origin = col1.text_input("Origin", placeholder="Mumbai")
        destination = col2.text_input("Destination", placeholder="Tokyo")
        start = col1.date_input("Start date", value=date.today() + timedelta(days=30), min_value=date.today())
        end = col2.date_input("End date", value=date.today() + timedelta(days=35), min_value=date.today())
        travelers = col1.number_input("Travelers", min_value=1, max_value=20, value=2)
        currency = col2.selectbox("Currency", ["INR", "USD", "EUR", "GBP", "JPY", "AUD"])
        budget = col1.number_input("Total budget", min_value=1.0, value=250000.0, step=1000.0)
        pace = col2.selectbox("Pace", ["Relaxed", "Balanced", "Packed"], index=1)
        interests = st.multiselect(
            "Interests",
            ["Food", "History", "Nature", "Art", "Shopping", "Nightlife", "Architecture", "Family activities", "Adventure", "Wellness"],
            default=["Food", "History"],
        )
        notes = st.text_area("Special notes", placeholder="Dietary needs, mobility constraints, must-see places…")
        submitted = st.form_submit_button("Run three-agent planner", type="primary", use_container_width=True)
    if submitted:
        result = run_stream(
            "travel",
            "/api/stream/travel-plan",
            {
                "origin": origin,
                "destination": destination,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "travelers": travelers,
                "budget": budget,
                "currency": currency,
                "interests": interests,
                "pace": pace,
                "notes": notes,
            },
        )
        if result:
            render_travel_result(result)
    elif st.session_state.travel_result:
        render_travel_result(st.session_state.travel_result)
        render_saved_run("travel")
    if st.button("Clear travel result", key="clear_travel"):
        clear_run("travel")
        st.rerun()

