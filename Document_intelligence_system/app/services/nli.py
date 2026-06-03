from __future__ import annotations

import logging

from transformers import pipeline

from app.services.retrieval import CandidateChunk

LOGGER = logging.getLogger(__name__)


class NLIService:
    """Filters reranked evidence using Natural Language Inference.

    Each (query, chunk) pair is classified as entailment / neutral / contradiction.
    Only chunks whose entailment score exceeds the threshold are kept.
    """

    def __init__(self, model_name: str, entailment_threshold: float = 0.5) -> None:
        self.classifier = pipeline('zero-shot-classification', model=model_name)
        self.entailment_threshold = entailment_threshold
        LOGGER.info('Loaded NLI model: %s (threshold=%.2f)', model_name, entailment_threshold)

    def filter_evidence(
        self,
        query: str,
        evidence: list[tuple[CandidateChunk, float]],
    ) -> list[tuple[CandidateChunk, float]]:
        """Return only chunks that are entailed by the query."""
        if not evidence:
            return evidence

        texts = [chunk.chunk_text for chunk, _ in evidence]

        # Batch inference: single call for all chunks
        results = self.classifier(
            texts,
            candidate_labels=[query],
            hypothesis_template='This text answers the question: {}',
            batch_size=8,
        )

        # HF pipeline returns a single dict when there's only one input
        if isinstance(results, dict):
            results = [results]

        kept: list[tuple[CandidateChunk, float]] = []
        for (chunk, rerank_score), result in zip(evidence, results):
            entailment_score = float(result['scores'][0])

            if entailment_score >= self.entailment_threshold:
                kept.append((chunk, rerank_score))
                LOGGER.debug(
                    'NLI KEEP %s (entailment=%.3f, rerank=%.3f)',
                    chunk.clause_id, entailment_score, rerank_score,
                )
            else:
                LOGGER.debug(
                    'NLI DROP %s (entailment=%.3f, rerank=%.3f)',
                    chunk.clause_id, entailment_score, rerank_score,
                )

        LOGGER.info('NLI filter: %d/%d chunks kept', len(kept), len(evidence))
        return kept
