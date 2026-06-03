from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.db import DB
from app.services.intent import KEYWORDS
from app.services.vector_store import VectorStore

LOGGER = logging.getLogger(__name__)

# Derive boost patterns from the single source of truth in intent.py
INTENT_BOOST_PATTERNS: dict[str, list[str]] = {
    label: [re.escape(kw.split()[0]) for kw in kws]
    for label, kws in KEYWORDS.items()
}


@dataclass
class CandidateChunk:
    chunk_id: int
    doc_id: str
    section_title: str
    clause_id: str
    chunk_text: str
    start_char: int
    end_char: int
    similarity_score: float


class RetrievalService:
    def __init__(self, embedding_model_name: str) -> None:
        settings = get_settings()
        self.db = DB()
        self.embedder = SentenceTransformer(embedding_model_name)
        self.vector_store = VectorStore(dim=self.embedder.get_sentence_embedding_dimension())
        self.retrieval_multiplier = settings.retrieval_multiplier
        self.intent_pattern_boost = settings.intent_pattern_boost
        self.concept_boost = settings.concept_boost

    def rebuild_index(self) -> int:
        rows = self.db.get_chunks()
        if not rows:
            self.vector_store.rebuild(np.zeros((0, self.embedder.get_sentence_embedding_dimension())), [])
            return 0
        texts = [r['chunk_text'] for r in rows]
        chunk_ids = [int(r['id']) for r in rows]
        embeddings = self.embedder.encode(texts, normalize_embeddings=False, convert_to_numpy=True)
        self.vector_store.rebuild(embeddings, chunk_ids)
        return len(rows)

    def add_to_index(self, chunk_ids: list[int]) -> int:
        """Incrementally encode and add only the specified chunks to the index."""
        if not chunk_ids:
            return 0
        rows = self.db.get_chunks_by_ids(chunk_ids)
        if not rows:
            return 0
        texts = [r['chunk_text'] for r in rows]
        ids = [int(r['id']) for r in rows]
        embeddings = self.embedder.encode(texts, normalize_embeddings=False, convert_to_numpy=True)
        self.vector_store.add(embeddings, ids)
        return len(rows)

    def retrieve(
        self,
        query: str,
        intent_label: str,
        top_k: int,
        doc_ids: Iterable[str] | None,
        concepts: list[str] | None = None,
    ) -> list[CandidateChunk]:
        query_emb = self.embedder.encode([query], normalize_embeddings=False, convert_to_numpy=True)
        raw = self.vector_store.search(query_emb, top_k=max(top_k * self.retrieval_multiplier, 20))
        if not raw:
            return []

        chunk_rows = {int(r['id']): r for r in self.db.get_chunks_by_ids([cid for cid, _ in raw])}
        allowed_doc_ids = set(doc_ids) if doc_ids else None

        candidates: list[CandidateChunk] = []
        for chunk_id, score in raw:
            row = chunk_rows.get(chunk_id)
            if row is None:
                continue
            if allowed_doc_ids and row['doc_id'] not in allowed_doc_ids:
                continue

            boosted_score = self._apply_intent_boost(
                intent_label, row['section_title'], row['chunk_text'], score, concepts,
            )
            candidates.append(
                CandidateChunk(
                    chunk_id=chunk_id,
                    doc_id=row['doc_id'],
                    section_title=row['section_title'],
                    clause_id=row['clause_id'],
                    chunk_text=row['chunk_text'],
                    start_char=int(row['start_char']),
                    end_char=int(row['end_char']),
                    similarity_score=boosted_score,
                )
            )

        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        return candidates[:top_k]

    def _apply_intent_boost(
        self, intent: str, section_title: str, text: str, score: float, concepts: list[str] | None = None,
    ) -> float:
        haystack = f'{section_title} {text}'.lower()
        boost = 0.0

        patterns = INTENT_BOOST_PATTERNS.get(intent, [])
        for pat in patterns:
            if re.search(pat, haystack):
                boost += self.intent_pattern_boost

        if concepts:
            for concept in concepts:
                if concept.lower() in haystack:
                    boost += self.concept_boost

        return min(1.0, score + boost)
