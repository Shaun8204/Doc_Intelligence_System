from __future__ import annotations

import re
from dataclasses import dataclass


SECTION_PATTERNS = [
    re.compile(r'^(section|article|clause)\s+[\dA-Za-z.\-]+\s*[:.-]?\s*(.*)$', re.IGNORECASE),
    re.compile(r'^\d+(\.\d+)*\s+[A-Z][\w\s,&\-/]{2,}$'),
]


@dataclass
class Chunk:
    section_title: str
    clause_id: str
    chunk_text: str
    start_char: int
    end_char: int


def _is_section_title(line: str) -> bool:
    striped = line.strip()
    if len(striped) < 4 or len(striped) > 160:
        return False
    if striped.isupper() and len(striped.split()) <= 12:
        return True
    return any(p.match(striped) for p in SECTION_PATTERNS)


def split_into_chunks(text: str, max_chars: int | None = None, overlap: int | None = None) -> list[Chunk]:
    if max_chars is None or overlap is None:
        from app.core.config import get_settings
        settings = get_settings()
        max_chars = max_chars if max_chars is not None else settings.chunk_max_chars
        overlap = overlap if overlap is not None else settings.chunk_overlap
    lines = text.splitlines()
    chunks: list[Chunk] = []
    current_section = 'General'
    buffer = ''
    cursor = 0
    clause_num = 1

    for line in lines:
        clean = line.strip()
        if _is_section_title(clean):
            current_section = clean[:120]
            continue

        if not clean:
            cursor += len(line) + 1
            continue

        candidate = f'{buffer}\n{clean}'.strip() if buffer else clean
        if len(candidate) > max_chars and buffer:
            start = max(0, cursor - len(buffer) - 1)
            end = start + len(buffer)
            chunks.append(
                Chunk(
                    section_title=current_section,
                    clause_id=f'clause_{clause_num:04d}',
                    chunk_text=buffer,
                    start_char=start,
                    end_char=end,
                )
            )
            clause_num += 1
            tail = buffer[-overlap:] if overlap > 0 else ''
            buffer = f'{tail} {clean}'.strip()
        else:
            buffer = candidate

        cursor += len(line) + 1

    if buffer:
        start = max(0, len(text) - len(buffer))
        end = start + len(buffer)
        chunks.append(
            Chunk(
                section_title=current_section,
                clause_id=f'clause_{clause_num:04d}',
                chunk_text=buffer,
                start_char=start,
                end_char=end,
            )
        )

    return chunks
