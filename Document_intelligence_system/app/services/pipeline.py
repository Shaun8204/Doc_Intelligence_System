from __future__ import annotations

import logging
import uuid
from pathlib import Path

from app.core.config import get_settings
from app.db import DB
from app.schemas import AskResponse, Citation, EvidenceItem
from app.services.chunking import split_into_chunks
from app.services.document_parser import read_text_from_file
from app.services.intent import IntentService
from app.services.nli import NLIService
from app.services.reranker import RerankerService
from app.services.retrieval import RetrievalService
from app.services.summarizer import SummarizerService

LOGGER = logging.getLogger(__name__)


class DocumentIntelligencePipeline:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.db = DB()
        self.intent = IntentService(settings.intent_model_path, settings.embedding_model)
        self.retrieval = RetrievalService(settings.embedding_model)
        self.reranker = RerankerService(settings.rerank_model)
        self.nli = NLIService(settings.nli_model, settings.nli_entailment_threshold)
        self.summarizer = SummarizerService(settings.summarizer_model)

    def ingest_documents(self, file_paths: list[Path]) -> tuple[list[str], int]:
        ingested_doc_ids: list[str] = []
        total_chunks = 0
        all_new_chunk_ids: list[int] = []
        failed: list[str] = []
        for path in file_paths:
            try:
                doc_id = self._make_doc_id(path)
                raw_text = read_text_from_file(path)
                chunks = split_into_chunks(raw_text)
                self.db.upsert_document(doc_id, path.name, raw_text)
                new_ids = self.db.replace_chunks(
                    doc_id,
                    [(c.section_title, c.clause_id, c.chunk_text, c.start_char, c.end_char) for c in chunks],
                )
                all_new_chunk_ids.extend(new_ids)
                ingested_doc_ids.append(doc_id)
                total_chunks += len(chunks)
                LOGGER.info('Ingested %s with %s chunks', path.name, len(chunks))
            except Exception:
                LOGGER.exception('Failed to ingest %s', path.name)
                failed.append(path.name)

        if failed:
            LOGGER.warning('Failed to ingest %d file(s): %s', len(failed), ', '.join(failed))

        if all_new_chunk_ids:
            try:
                indexed = self.retrieval.add_to_index(all_new_chunk_ids)
                LOGGER.info('Added %s new chunks to FAISS index', indexed)
            except Exception:
                LOGGER.exception('Incremental indexing failed, rebuilding full index')
                try:
                    indexed = self.retrieval.rebuild_index()
                    LOGGER.info('Rebuilt FAISS index with %s chunks', indexed)
                except Exception:
                    LOGGER.exception('Failed to rebuild FAISS index')

        return ingested_doc_ids, total_chunks

    def _empty_response(self, query: str, intent_label: str, intent_conf: float,
                        concepts: list[str], answer: str) -> AskResponse:
        return AskResponse(
            query=query,
            intent_label=intent_label,
            intent_confidence=intent_conf,
            extracted_concepts=concepts,
            final_answer=answer,
            bullet_evidence=[],
            citations=[],
        )

    def ask(self, query: str, doc_ids: list[str] | None, top_k: int | None, top_n: int | None) -> AskResponse:
        k = top_k or self.settings.top_k
        n = top_n or self.settings.top_n
        snippet_len = self.settings.snippet_max_chars

        # Intent classification with fallback
        try:
            intent_label, intent_conf = self.intent.predict(query)
        except Exception:
            LOGGER.exception('Intent prediction failed, defaulting to "other"')
            intent_label, intent_conf = 'other', 0.0

        try:
            concepts = self.intent.extract_concepts(query)
        except Exception:
            LOGGER.exception('Concept extraction failed')
            concepts = []

        # Retrieval
        try:
            candidates = self.retrieval.retrieve(
                query=query, intent_label=intent_label, top_k=k, doc_ids=doc_ids, concepts=concepts,
            )
        except Exception:
            LOGGER.exception('Retrieval failed')
            return self._empty_response(query, intent_label, intent_conf, concepts,
                                        "I couldn't find supporting clauses.")

        reranked = self.reranker.rerank(query, candidates, top_n=n)
        filtered = [pair for pair in reranked if pair[1] >= self.settings.rerank_threshold]

        # NLI evidence selection with fallback
        try:
            filtered = self.nli.filter_evidence(query, filtered)
        except Exception:
            LOGGER.exception('NLI filtering failed, using reranked results as-is')

        if not filtered:
            return self._empty_response(query, intent_label, intent_conf, concepts,
                                        "I couldn't find supporting clauses.")

        # Summarization with fallback
        try:
            final_answer = self.summarizer.summarize_grounded(
                query=query,
                evidence=filtered,
                low_conf_threshold=self.settings.confidence_low_threshold,
            )
        except Exception:
            LOGGER.exception('Summarization failed, returning raw evidence')
            snippets = [f'[{c.clause_id}] {c.chunk_text[:snippet_len]}' for c, _ in filtered[:3]]
            final_answer = 'Summarization unavailable. Raw evidence:\n' + '\n'.join(snippets)

        evidence_items = [
            EvidenceItem(
                clause_id=c.clause_id,
                snippet=c.chunk_text[:snippet_len].replace('\n', ' ') + ('...' if len(c.chunk_text) > snippet_len else ''),
                score=score,
            )
            for c, score in filtered
        ]

        citations = [
            Citation(
                doc_id=c.doc_id,
                clause_id=c.clause_id,
                section_title=c.section_title,
                char_range=(c.start_char, c.end_char),
            )
            for c, _ in filtered
        ]

        return AskResponse(
            query=query,
            intent_label=intent_label,
            intent_confidence=intent_conf,
            extracted_concepts=concepts,
            final_answer=final_answer,
            bullet_evidence=evidence_items,
            citations=citations,
        )

    @staticmethod
    def _make_doc_id(path: Path) -> str:
        return f'{path.stem.lower().replace(" ", "_")}_{uuid.uuid4().hex[:8]}'
