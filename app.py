"""
Hybrid RAG — Upgraded Chainlit App
- Dense + Sparse hybrid search via Qdrant
- Web search fallback (Tavily)
- Short-term memory (chat history per session)
- Long-term memory (SQLite: name, preferences, summaries)
"""

import os
import uuid
from pathlib import Path
from typing import List, Optional

import chainlit as cl
from dotenv import load_dotenv

from src.document_processor import DocumentProcessor
from src.hybrid_retriever import HybridRetriever
from src.memory_manager import LongTermMemory, ShortTermMemory
from src.rag_chain import RAGChain
from src.web_searcher import WebSearcher
from src.meeting_handler import is_meeting_command, handle_meeting_command
from src.reminder_scheduler import restore_reminders_on_startup

load_dotenv()
restore_reminders_on_startup()

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
doc_processor = DocumentProcessor()


def _file_emoji(ext: str) -> str:
    return {"pdf": "📄", "docx": "📝", "doc": "📝", "txt": "📃", "md": "📋"}.get(ext.lstrip("."), "📎")


# ── Chat start ────────────────────────────────────────────────────────────────

@cl.on_chat_start
async def on_chat_start():
    # Validate required env vars
    missing = [k for k in ["QDRANT_URL", "GROQ_API_KEY"] if not os.getenv(k)]
    if missing:
        await cl.Message(
            content=f"⚠️ **Missing environment variables:** `{'`, `'.join(missing)}`\n\nPlease set them in `.env` and restart.",
        ).send()
        return

    # Initialise components
    retriever = HybridRetriever()
    rag_chain = RAGChain(retriever)
    stm = ShortTermMemory()
    ltm = LongTermMemory()

    # Session ID and user ID
    session_id = str(uuid.uuid4())
    user_id = cl.user_session.get("user_id") or "user_" + session_id[:8]

    # Ensure user exists in long-term memory
    user = ltm.get_or_create_user(user_id)
    user_name = user.get("name")

    # Persist to session
    cl.user_session.set("retriever", retriever)
    cl.user_session.set("rag_chain", rag_chain)
    cl.user_session.set("stm", stm)
    cl.user_session.set("ltm", ltm)
    cl.user_session.set("session_id", session_id)
    cl.user_session.set("user_id", user_id)
    cl.user_session.set("indexed_files", [])

    # Web search status
    web_searcher = WebSearcher()
    web_status = "✅ Tavily web search enabled" if web_searcher.is_available else "⚠️ Web search disabled (no TAVILY_API_KEY)"

    # Greeting
    greeting = f"Hello **{user_name}**! Welcome back 👋" if user_name else "Hello! I don't think we've met — feel free to tell me your name!"

    # Recent summaries
    summaries = ltm.get_recent_summaries(user_id, limit=2)
    memory_note = ""
    if summaries:
        memory_note = f"\n\n🧠 **I remember from last time:** {summaries[0]}"

    await cl.Message(
        content=(
            f"# 🔍 Hybrid RAG — Dense + Sparse Search\n\n"
            f"{greeting}{memory_note}\n\n"
            f"**Capabilities:**\n"
            f"- 📄 Upload **PDF**, **Word**, or **Text** files and ask questions\n"
            f"- 🌐 {web_status}\n"
            f"- 💬 I remember our conversation within this session\n"
            f"- 🧠 I remember you across sessions (name, preferences, past topics)\n"
            f"- 📅 Schedule meetings & notify your team via email\n\n"   
            f"---\n"
            f"Upload documents using the 📎 button, or just ask me anything!"
        ),
        author="Assistant",
    ).send()


# ── Message handler ───────────────────────────────────────────────────────────

@cl.on_message
async def on_message(message: cl.Message):
    rag_chain: RAGChain = cl.user_session.get("rag_chain")
    stm: ShortTermMemory = cl.user_session.get("stm")
    ltm: LongTermMemory = cl.user_session.get("ltm")
    retriever: HybridRetriever = cl.user_session.get("retriever")
    indexed_files: List[str] = cl.user_session.get("indexed_files", [])
    user_id: str = cl.user_session.get("user_id", "default_user")
    session_id: str = cl.user_session.get("session_id", "")

    if not rag_chain:
        await cl.Message(content="Session not initialised. Please refresh.").send()
        return

    # ── File upload handling ──────────────────────────────────────────────────
    if message.elements:
        processing_msg = cl.Message(content="⏳ Processing uploaded files…", author="System")
        await processing_msg.send()

        newly_indexed, errors = [], []

        for element in message.elements:
            if not hasattr(element, "path") or not element.path:
                continue
            ext = Path(element.name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                errors.append(f"`{element.name}` — unsupported format")
                continue
            try:
                chunks = doc_processor.process_file(element.path, element.name)
                retriever.index_documents(chunks)
                newly_indexed.append(element.name)
                indexed_files.append(element.name)
                # Save document preference
                ltm.update_preference(user_id, "last_upload", element.name)
            except Exception as exc:
                errors.append(f"`{element.name}` — {exc}")

        cl.user_session.set("indexed_files", indexed_files)

        parts = []
        if newly_indexed:
            parts.append("✅ **Indexed:**\n" + "\n".join(f"  {_file_emoji(Path(f).suffix)} `{f}`" for f in newly_indexed))
        if errors:
            parts.append("❌ **Errors:**\n" + "\n".join(f"  {e}" for e in errors))
        if indexed_files:
            parts.append(f"📚 **Knowledge base:** {len(indexed_files)} file(s)")

        await cl.Message(content="\n\n".join(parts) + "\n\n💬 Ask me anything about your documents!", author="System").send()
        return

    # ── Question handling ─────────────────────────────────────────────────────
    # ── Meeting commands ──
    if is_meeting_command(message.content):
        reply = handle_meeting_command(message.content)
        await cl.Message(content=reply, author="Assistant").send()
        return
    thinking_msg = cl.Message(content="🔎 Searching…", author="Assistant")
    await thinking_msg.send()

    try:
        result = await rag_chain.aquery(
            question=message.content,
            stm=stm,
            user_id=user_id,
        )
    except Exception as exc:
        await cl.Message(content=f"❌ Error: {exc}", author="System").send()
        return

    answer: str = result["answer"]
    doc_chunks = result["source_chunks"]
    web_results = result["web_results"]
    used_web = result["used_web"]

    # ── Build source elements ─────────────────────────────────────────────────
    elements = []
    source_refs = []

    # Document sources
    for i, chunk in enumerate(doc_chunks, start=1):
        meta = chunk.get("metadata", {})
        doc_name = meta.get("source", "Unknown")
        page = meta.get("page")
        score = chunk.get("score", 0.0)
        search_type = chunk.get("search_type", "hybrid")
        content = chunk.get("content", "")

        label = f"[{i}] {doc_name}"
        if page:
            label += f" · p.{page}"
        label += f" · {score:.3f}"

        detail = (
            f"**Document:** `{doc_name}`\n"
            + (f"**Page:** {page}\n" if page else "")
            + f"**Score:** `{score:.4f}`  |  **Retrieved via:** `{search_type}`\n\n---\n\n{content}"
        )
        elements.append(cl.Text(name=label, content=detail, display="side"))
        source_refs.append(label)

    # Web sources
    for i, wr in enumerate(web_results, start=len(doc_chunks) + 1):
        if wr.get("source_type") == "web_summary":
            continue
        label = f"[W{i}] 🌐 {wr['title'][:40]}"
        detail = f"**Source:** {wr['url']}\n**Title:** {wr['title']}\n\n---\n\n{wr['content']}"
        elements.append(cl.Text(name=label, content=detail, display="side"))
        source_refs.append(label)

    # Append source list to answer
    if source_refs:
        tag = "📄 Document sources" if not used_web else "📄 Document + 🌐 Web sources"
        answer += f"\n\n---\n**{tag}:**\n" + "\n".join(f"- {r}" for r in source_refs)

    if used_web:
        answer += "\n\n*🌐 Web search was used because document results had low confidence.*"

    # Memory indicator
    history_len = stm.message_count
    if history_len > 2:
        answer += f"\n\n*💬 Remembering {history_len} messages from this session.*"

    await cl.Message(content=answer, elements=elements, author="Assistant").send()


# ── Session end ───────────────────────────────────────────────────────────────

@cl.on_chat_end
async def on_chat_end():
    """Save session summary to long-term memory when chat ends."""
    rag_chain: RAGChain = cl.user_session.get("rag_chain")
    stm: ShortTermMemory = cl.user_session.get("stm")
    user_id: str = cl.user_session.get("user_id", "default_user")
    session_id: str = cl.user_session.get("session_id", "")

    if rag_chain and stm and stm.message_count >= 4:
        try:
            await rag_chain.save_session_summary(stm, user_id, session_id)
        except Exception:
            pass
