from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

from app.core.config import get_settings


class DB:
    def __init__(self) -> None:
        settings = get_settings()
        self.path = Path(settings.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection_timeout = settings.db_connection_timeout
        self._wal_mode = settings.db_wal_mode
        self._init_db()

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path, timeout=self._connection_timeout)
        conn.row_factory = sqlite3.Row
        if self._wal_mode:
            conn.execute('PRAGMA journal_mode=WAL')
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self.connect() as conn:
            conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
            conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    section_title TEXT NOT NULL,
                    clause_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
                )
                '''
            )
            conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_clause_id ON chunks(clause_id)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section_title)')

    def upsert_document(self, doc_id: str, filename: str, raw_text: str) -> None:
        with self.connect() as conn:
            conn.execute(
                '''
                INSERT INTO documents(doc_id, filename, raw_text)
                VALUES(?,?,?)
                ON CONFLICT(doc_id) DO UPDATE SET
                  filename=excluded.filename,
                  raw_text=excluded.raw_text
                ''',
                (doc_id, filename, raw_text),
            )

    def replace_chunks(self, doc_id: str, rows: list[tuple[str, str, str, int, int]]) -> list[int]:
        """Replace chunks for a document and return the new chunk IDs."""
        with self.connect() as conn:
            conn.execute('DELETE FROM chunks WHERE doc_id=?', (doc_id,))
            conn.executemany(
                '''
                INSERT INTO chunks(doc_id, section_title, clause_id, chunk_text, start_char, end_char)
                VALUES (?, ?, ?, ?, ?, ?)
                ''',
                [(doc_id, r[0], r[1], r[2], r[3], r[4]) for r in rows],
            )
            # Return the IDs of newly inserted chunks
            cursor = conn.execute(
                'SELECT id FROM chunks WHERE doc_id=? ORDER BY id', (doc_id,)
            )
            return [row['id'] for row in cursor.fetchall()]

    def get_chunks(self, doc_id: str | None = None) -> list[sqlite3.Row]:
        with self.connect() as conn:
            if doc_id:
                return conn.execute('SELECT * FROM chunks WHERE doc_id=? ORDER BY id', (doc_id,)).fetchall()
            return conn.execute('SELECT * FROM chunks ORDER BY id').fetchall()

    def get_chunks_by_ids(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        placeholders = ','.join(['?'] * len(ids))
        with self.connect() as conn:
            return conn.execute(f'SELECT * FROM chunks WHERE id IN ({placeholders})', ids).fetchall()
