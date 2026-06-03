from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from pypdf import PdfReader

LOGGER = logging.getLogger(__name__)


def read_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == '.txt':
        text = path.read_text(encoding='utf-8', errors='replace')
        if '\ufffd' in text:
            LOGGER.warning('Replaced undecodable bytes in %s', path.name)
        return text
    if ext == '.pdf':
        try:
            reader = PdfReader(str(path))
            return '\n'.join(page.extract_text() or '' for page in reader.pages)
        except Exception as e:
            raise ValueError(f'Failed to parse PDF {path.name}: {e}') from e
    if ext == '.docx':
        try:
            doc = Document(str(path))
            return '\n'.join(p.text for p in doc.paragraphs)
        except Exception as e:
            raise ValueError(f'Failed to parse DOCX {path.name}: {e}') from e
    raise ValueError(f'Unsupported file type: {ext}')
