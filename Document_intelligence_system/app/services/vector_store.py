from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.core.config import get_settings


class VectorStore:
    def __init__(self, dim: int = 384) -> None:
        settings = get_settings()
        self.index_path = Path(settings.faiss_index_path)
        self.idmap_path = Path(settings.faiss_idmap_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.index = self._load_or_create()
        self.faiss_id_to_chunk_id: list[int] = self._load_idmap()

    def _load_or_create(self) -> faiss.IndexFlatIP:
        if self.index_path.exists():
            return faiss.read_index(str(self.index_path))
        return faiss.IndexFlatIP(self.dim)

    def _load_idmap(self) -> list[int]:
        if not self.idmap_path.exists():
            return []
        with self.idmap_path.open('r', encoding='utf-8') as f:
            return json.load(f)

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with self.idmap_path.open('w', encoding='utf-8') as f:
            json.dump(self.faiss_id_to_chunk_id, f)

    def rebuild(self, embeddings: np.ndarray, chunk_ids: list[int]) -> None:
        normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        self.index = faiss.IndexFlatIP(normalized.shape[1])
        self.index.add(normalized.astype(np.float32))
        self.faiss_id_to_chunk_id = chunk_ids
        self._save()

    def add(self, embeddings: np.ndarray, chunk_ids: list[int]) -> None:
        """Incrementally add new vectors to the existing index."""
        if embeddings.shape[0] == 0:
            return
        normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        self.index.add(normalized.astype(np.float32))
        self.faiss_id_to_chunk_id.extend(chunk_ids)
        self._save()

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.index.ntotal == 0:
            return []
        q = query_embedding / (np.linalg.norm(query_embedding, axis=1, keepdims=True) + 1e-12)
        scores, indices = self.index.search(q.astype(np.float32), min(top_k, self.index.ntotal))
        results: list[tuple[int, float]] = []
        for i, score in zip(indices[0].tolist(), scores[0].tolist()):
            if i < 0 or i >= len(self.faiss_id_to_chunk_id):
                continue
            results.append((self.faiss_id_to_chunk_id[i], float(score)))
        return results
