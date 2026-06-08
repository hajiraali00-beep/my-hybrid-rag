"""
RAGChain — Upgraded
- Groq LLM
- Chat context (short-term memory)
- Long-term memory (user profile + summaries)
- Web search fallback via Tavily
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from groq import AsyncGroq

from src.hybrid_retriever import HybridRetriever
from src.memory_manager import LongTermMemory, ShortTermMemory
from src.web_searcher import WebSearcher

TOP_K = 5
MAX_CONTEXT = 3000
# If the best RAG score is below this threshold, also do a web search
WEB_SEARCH_THRESHOLD = 0.3

SYSTEM_PROMPT = """You are a helpful, friendly AI assistant with memory.

You have access to:
1. Document context — retrieved from the user's uploaded files
2. Web search results — from live internet search (if available)
3. Long-term memory — what you know about this user from past sessions
4. Chat history — the current conversation so far

Rules:
- Prefer document context for answers about uploaded files.
- Use web search results for general knowledge or current information.
- If neither has the answer, say so honestly.
- Use the user's name if you know it.
- Be concise, friendly, and precise.
- When citing, mention the source filename or website briefly.
- Never make up facts not present in the context.

If the user tells you their name or preferences, acknowledge and remember them.
"""

NAME_DETECTION_PROMPT = """Given this user message, extract the user's name if they introduced themselves.
Return ONLY the name if found, or return NONE if no name was given.
Message: {message}
Response:"""


def _build_doc_context(chunks: List[Dict[str, Any]]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "Unknown")
        page = meta.get("page")
        score = chunk.get("score", 0.0)
        content = chunk.get("content", "")[:MAX_CONTEXT // TOP_K]
        header = f"[Doc {i} | {source}"
        if page:
            header += f" | p.{page}"
        header += f" | score:{score:.3f}]"
        parts.append(f"{header}\n{content}")
    return "\n\n---\n\n".join(parts)


class RAGChain:
    def __init__(self, retriever: HybridRetriever):
        self._retriever = retriever
        self._client = AsyncGroq()
        self._web = WebSearcher()
        self._ltm = LongTermMemory()

    def get_short_term_memory(self) -> ShortTermMemory:
        """Create a new short-term memory instance per session."""
        return ShortTermMemory()

    async def _detect_name(self, message: str) -> Optional[str]:
        """Check if the user introduced their name in this message."""
        try:
            resp = await self._client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": NAME_DETECTION_PROMPT.format(message=message)}],
                temperature=0,
                max_tokens=20,
            )
            result = resp.choices[0].message.content.strip()
            if result and result.upper() != "NONE" and len(result) < 50:
                return result
        except Exception:
            pass
        return None

    async def _summarize_session(self, stm: ShortTermMemory) -> str:
        """Generate a short summary of the session for long-term storage."""
        if stm.message_count < 4:
            return ""
        try:
            history_text = stm.to_text()
            resp = await self._client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{
                    "role": "user",
                    "content": f"Summarize this conversation in 2-3 sentences, focusing on what the user was trying to find out:\n\n{history_text}"
                }],
                temperature=0,
                max_tokens=150,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return ""

    async def aquery(
        self,
        question: str,
        stm: ShortTermMemory,
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        """
        Full RAG query with:
        - hybrid document retrieval
        - web search fallback
        - short-term chat context
        - long-term memory context
        """

        # ── 1. Detect if user shared their name ──────────────────────────────
        detected_name = await self._detect_name(question)
        if detected_name:
            self._ltm.update_user_name(user_id, detected_name)

        # ── 2. Hybrid document retrieval ─────────────────────────────────────
        doc_chunks = self._retriever.hybrid_search(question, top_k=TOP_K)
        best_score = doc_chunks[0]["score"] if doc_chunks else 0.0

        # ── 3. Web search fallback ────────────────────────────────────────────
        web_results = []
        web_context = ""
        used_web = False

        if best_score < WEB_SEARCH_THRESHOLD and self._web.is_available:
            web_results = self._web.search(question, max_results=3)
            if web_results:
                web_context = self._web.format_for_context(web_results)
                used_web = True
        elif not doc_chunks and self._web.is_available:
            web_results = self._web.search(question, max_results=3)
            if web_results:
                web_context = self._web.format_for_context(web_results)
                used_web = True

        # ── 4. Build full context ─────────────────────────────────────────────
        context_parts = []

        # Long-term memory
        ltm_context = self._ltm.build_context_string(user_id)
        if ltm_context:
            context_parts.append(ltm_context)

        # Document context
        if doc_chunks:
            context_parts.append("=== Document Context ===\n" + _build_doc_context(doc_chunks))

        # Web context
        if web_context:
            context_parts.append(web_context)

        full_context = "\n\n".join(context_parts)

        # ── 5. Build messages with chat history ───────────────────────────────
        chat_history = stm.get_history()

        user_message = (
            f"{full_context}\n\n---\n\nQuestion: {question}\n\nAnswer:"
            if full_context
            else f"Question: {question}\n\nAnswer:"
        )

        messages = (
            [{"role": "system", "content": SYSTEM_PROMPT}]
            + chat_history
            + [{"role": "user", "content": user_message}]
        )

        # ── 6. Call LLM ───────────────────────────────────────────────────────
        response = await self._client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.2,
            max_tokens=800,
        )

        answer = response.choices[0].message.content.strip()

        # ── 7. Update short-term memory ───────────────────────────────────────
        stm.add("user", question)
        stm.add("assistant", answer)

        # ── 8. Detect preferences (language, topic interests) ─────────────────
        # Simple heuristic: track document topics uploaded
        if doc_chunks:
            sources = list({c["metadata"].get("source", "") for c in doc_chunks if c.get("metadata")})
            if sources:
                self._ltm.update_preference(user_id, "last_documents", ", ".join(sources[:3]))

        return {
            "answer": answer,
            "source_chunks": doc_chunks,
            "web_results": web_results,
            "used_web": used_web,
            "memory_context": ltm_context,
        }

    async def save_session_summary(self, stm: ShortTermMemory, user_id: str, session_id: str) -> None:
        """Call this when a session ends to save summary to long-term memory."""
        summary = await self._summarize_session(stm)
        if summary:
            self._ltm.save_summary(user_id, summary, session_id)
