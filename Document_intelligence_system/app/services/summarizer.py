from __future__ import annotations

from transformers import pipeline

from app.core.config import get_settings
from app.services.retrieval import CandidateChunk


class SummarizerService:
    def __init__(self, model_name: str) -> None:
        settings = get_settings()
        self.summarizer = pipeline('summarization', model=model_name, tokenizer=model_name)
        self.max_length = settings.summarizer_max_length
        self.min_length = settings.summarizer_min_length
        self.snippet_max_chars = settings.snippet_max_chars

    def summarize_grounded(
        self,
        query: str,
        evidence: list[tuple[CandidateChunk, float]],
        low_conf_threshold: float,
    ) -> str:
        if not evidence:
            return "I couldn't find supporting clauses."

        avg_conf = sum(score for _, score in evidence) / len(evidence)
        joined = '\n\n'.join([f"[{c.clause_id}] {c.chunk_text}" for c, _ in evidence])

        if avg_conf < low_conf_threshold:
            lines = []
            for c, _ in evidence[:3]:
                snippet = c.chunk_text.strip().replace('\n', ' ')
                lines.append(f'"{snippet[:self.snippet_max_chars]}" ({c.clause_id})')
            return 'Low confidence. Verbatim support:\n' + '\n'.join(lines)

        prompt = (
            'Summarize the evidence only. Do not add facts not present in the text. '
            f'Question: {query}\nEvidence:\n{joined}'
        )
        output = self.summarizer(prompt, max_length=self.max_length, min_length=self.min_length, do_sample=False)
        return output[0]['summary_text']
