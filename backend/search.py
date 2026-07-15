from __future__ import annotations

import asyncio
from typing import Any

from ddgs import DDGS

from backend.schemas import Source


def _search(query: str, max_results: int) -> list[dict[str, Any]]:
    return list(DDGS().text(query, max_results=max_results))


async def search_web(query: str, max_results: int = 5, retries: int = 2) -> list[Source]:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = await asyncio.to_thread(_search, query, max_results)
            return [
                Source(
                    title=str(item.get("title") or "Untitled result"),
                    url=str(item.get("href") or item.get("url") or ""),
                    snippet=str(item.get("body") or item.get("snippet") or ""),
                )
                for item in raw
                if item.get("href") or item.get("url")
            ]
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                await asyncio.sleep(0.25 * (attempt + 1))
    raise RuntimeError("Web search is temporarily unavailable") from last_error


def dedupe_sources(sources: list[Source]) -> list[Source]:
    seen: set[str] = set()
    unique: list[Source] = []
    for source in sources:
        normalized = source.url.rstrip("/").lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(source)
    return unique

