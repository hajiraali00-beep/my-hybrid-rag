"""
HybridRetriever
Indexes documents into Qdrant with both dense and sparse vectors,
and queries them using Reciprocal Rank Fusion (RRF).

Dense  : sentence-transformers/all-MiniLM-L6-v2  (384-dim, cosine)
Sparse : BM25-style TF-IDF sparse vectors stored as Qdrant SparseVectors
Fusion : Qdrant native RRF via the Query API (prefetch + fusion)
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    SparseVector,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
)
from sentence_transformers import SentenceTransformer

import os
from dotenv import load_dotenv

from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

COLLECTION_NAME = "hybrid_rag"
DENSE_DIM = 384
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ── Sparse (BM25-style) helpers ───────────────────────────────────────────────

_STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "with", "this", "that", "was", "are", "be",
    "as", "by", "from", "not", "we", "i", "you", "he", "she", "they",
    "its", "our", "will", "have", "has", "had", "do", "did", "does",
    "can", "could", "should", "would", "may", "might", "into", "also",
}

_GLOBAL_VOCAB: Dict[str, int] = {}   # token → integer id (vocabulary)
_IDF: Dict[int, float] = {}          # token_id → idf weight
_DOC_COUNT = 0                       # total documents indexed so far
_TOKEN_DOC_FREQ: Dict[int, int] = {} # token_id → number of docs containing it


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _get_token_id(token: str) -> int:
    global _GLOBAL_VOCAB
    if token not in _GLOBAL_VOCAB:
        _GLOBAL_VOCAB[token] = len(_GLOBAL_VOCAB)
    return _GLOBAL_VOCAB[token]


def _build_sparse_vector(text: str, is_query: bool = False) -> SparseVector:
    """
    TF-IDF sparse vector.
    For documents: uses raw TF * IDF.
    For queries:   uses binary presence * IDF.
    """
    tokens = _tokenize(text)
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])

    tf = Counter(tokens)
    total = len(tokens)

    indices: List[int] = []
    values: List[float] = []

    seen = set()
    for token, count in tf.items():
        tid = _get_token_id(token)
        if tid in seen:
            continue
        seen.add(tid)

        tf_score = count / total if not is_query else 1.0
        idf_score = _IDF.get(tid, 1.0)
        weight = tf_score * idf_score

        if weight > 0:
            indices.append(tid)
            values.append(float(weight))

    if not indices:
        return SparseVector(indices=[0], values=[0.0])

    return SparseVector(indices=indices, values=values)


def _update_idf(chunks: List[Dict[str, Any]]) -> None:
    """Recompute IDF after a batch of new documents is added."""
    global _DOC_COUNT, _TOKEN_DOC_FREQ, _IDF
    _DOC_COUNT += len(chunks)
    for chunk in chunks:
        tokens = set(_tokenize(chunk["content"]))
        for token in tokens:
            tid = _get_token_id(token)
            _TOKEN_DOC_FREQ[tid] = _TOKEN_DOC_FREQ.get(tid, 0) + 1

    # Recompute IDF for all tokens
    for tid, df in _TOKEN_DOC_FREQ.items():
        _IDF[tid] = math.log((_DOC_COUNT + 1) / (df + 1)) + 1.0


# ── Retriever ────────────────────────────────────────────────────────────────

class HybridRetriever:
    def __init__(self):
        qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        print(f"DEBUG URL: {qdrant_url}")
        self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None, timeout=60)
        self._encoder = SentenceTransformer(DENSE_MODEL)
        self._ensure_collection()

    # ── Collection management ────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config={
                    "dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                },
            )

    def reset_collection(self) -> None:
        """Drop and recreate the collection (for re-indexing)."""
        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME in existing:
            self.client.delete_collection(COLLECTION_NAME)
        self._ensure_collection()

    # ── Indexing ─────────────────────────────────────────────────────────────

    def index_documents(self, chunks: List[Dict[str, Any]]) -> None:
        """Encode and upsert chunks into Qdrant."""
        if not chunks:
            return

        # Update IDF stats before encoding
        _update_idf(chunks)

        texts = [c["content"] for c in chunks]
        dense_vecs = self._encoder.encode(texts, show_progress_bar=False, batch_size=32)

        points: List[PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vecs):
            sparse_vec = _build_sparse_vector(chunk["content"], is_query=False)
            pid = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=pid,
                    vector={
                        "dense": dense_vec.tolist(),
                        "sparse": sparse_vec,
                    },
                    payload={
                        "content": chunk["content"],
                        "metadata": chunk["metadata"],
                    },
                )
            )

        # Batch upsert
        batch_size = 64
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[i : i + batch_size],
            )

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        prefetch_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search using Qdrant's native Query API with RRF fusion.
        Prefetches 'prefetch_k' results from each (dense + sparse) branch
        and returns the top 'top_k' after fusion.
        """
        dense_query = self._encoder.encode(query, show_progress_bar=False).tolist()
        sparse_query = _build_sparse_vector(query, is_query=True)

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense",
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="sparse",
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        chunks: List[Dict[str, Any]] = []
        for point in results.points:
            payload = point.payload or {}
            chunks.append(
                {
                    "content": payload.get("content", ""),
                    "metadata": payload.get("metadata", {}),
                    "score": getattr(point, "score", 0.0),
                    "search_type": "hybrid (dense + sparse → RRF)",
                    "id": str(point.id),
                }
            )
        return chunks

    # ── Convenience wrappers ─────────────────────────────────────────────────

    def dense_only_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        dense_query = self._encoder.encode(query, show_progress_bar=False).tolist()
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_query,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "content": (p.payload or {}).get("content", ""),
                "metadata": (p.payload or {}).get("metadata", {}),
                "score": getattr(p, "score", 0.0),
                "search_type": "dense only",
                "id": str(p.id),
            }
            for p in results.points
        ]

    def sparse_only_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        sparse_query = _build_sparse_vector(query, is_query=True)
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=sparse_query,
            using="sparse",
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "content": (p.payload or {}).get("content", ""),
                "metadata": (p.payload or {}).get("metadata", {}),
                "score": getattr(p, "score", 0.0),
                "search_type": "sparse only",
                "id": str(p.id),
            }
            for p in results.points
        ]

    @property
    def collection_info(self) -> Dict[str, Any]:
        info = self.client.get_collection(COLLECTION_NAME)
        return {
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": str(info.status),
        }
