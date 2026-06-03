from __future__ import annotations

from sentence_transformers import CrossEncoder

from app.services.retrieval import CandidateChunk


class RerankerService:
    def __init__(self, model_name: str) -> None:
        self.cross_encoder = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[CandidateChunk], top_n: int) -> list[tuple[CandidateChunk, float]]:
        if not candidates:
            return []
        pairs = [[query, c.chunk_text] for c in candidates]
        scores = self.cross_encoder.predict(pairs)
        scored = list(zip(candidates, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]
