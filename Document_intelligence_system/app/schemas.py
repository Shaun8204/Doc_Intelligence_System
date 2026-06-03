from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, field_validator


class ChunkOut(BaseModel):
    doc_id: str
    section_title: str
    clause_id: str
    chunk_text: str
    start_char: int
    end_char: int


class Citation(BaseModel):
    doc_id: str
    clause_id: str
    section_title: str
    char_range: tuple[int, int]


class EvidenceItem(BaseModel):
    clause_id: str
    snippet: str
    score: float


class AskRequest(BaseModel):
    query: str
    doc_ids: Optional[List[str]] = None
    top_k: Optional[int] = None
    top_n: Optional[int] = None

    @field_validator('top_k')
    @classmethod
    def validate_top_k(cls, v: int | None) -> int | None:
        if v is not None and not (1 <= v <= 200):
            raise ValueError('top_k must be between 1 and 200')
        return v

    @field_validator('top_n')
    @classmethod
    def validate_top_n(cls, v: int | None) -> int | None:
        if v is not None and not (1 <= v <= 50):
            raise ValueError('top_n must be between 1 and 50')
        return v


class AskResponse(BaseModel):
    query: str
    intent_label: str
    intent_confidence: float
    extracted_concepts: List[str]
    final_answer: str
    bullet_evidence: List[EvidenceItem]
    citations: List[Citation]


class IngestResponse(BaseModel):
    ingested_docs: List[str]
    chunks_created: int
