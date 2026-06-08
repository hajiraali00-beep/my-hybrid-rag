"""
WebSearcher
Uses Tavily API to search the web when document retrieval
doesn't find confident enough results.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional


class WebSearcher:
    def __init__(self):
        self._api_key = os.getenv("TAVILY_API_KEY")
        self._client = None
        if self._api_key:
            try:
                from tavily import TavilyClient
                self._client = TavilyClient(api_key=self._api_key)
            except ImportError:
                pass

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def search(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """
        Search the web for a query.
        Returns list of {title, url, content, score} dicts.
        """
        if not self.is_available:
            return []

        try:
            response = self._client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
                include_answer=True,
            )

            results = []

            # Include the direct answer if available
            if response.get("answer"):
                results.append({
                    "title": "Web Search Summary",
                    "url": "tavily-summary",
                    "content": response["answer"],
                    "score": 1.0,
                    "source_type": "web_summary",
                })

            # Include individual search results
            for r in response.get("results", []):
                results.append({
                    "title": r.get("title", "Web Result"),
                    "url": r.get("url", ""),
                    "content": r.get("content", "")[:800],
                    "score": r.get("score", 0.5),
                    "source_type": "web",
                })

            return results[:max_results + 1]

        except Exception as exc:
            print(f"[WebSearcher] Error: {exc}")
            return []

    def format_for_context(self, results: List[Dict[str, Any]]) -> str:
        """Format web results as a context string for the LLM."""
        if not results:
            return ""

        parts = ["=== Web Search Results ==="]
        for i, r in enumerate(results, start=1):
            source = r.get("url", "web")
            if source == "tavily-summary":
                source = "Web Summary"
            parts.append(f"[Web {i} | {r['title']} | {source}]\n{r['content']}")

        parts.append("=========================")
        return "\n\n".join(parts)
