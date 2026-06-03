from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    app_env: str = Field(default='dev', alias='APP_ENV')
    log_level: str = Field(default='INFO', alias='LOG_LEVEL')

    db_path: str = Field(default='data/docintel.db', alias='DB_PATH')
    faiss_index_path: str = Field(default='data/faiss.index', alias='FAISS_INDEX_PATH')
    faiss_idmap_path: str = Field(default='data/faiss_ids.json', alias='FAISS_IDMAP_PATH')

    embedding_model: str = Field(default='sentence-transformers/all-MiniLM-L6-v2', alias='EMBEDDING_MODEL')
    rerank_model: str = Field(default='cross-encoder/ms-marco-MiniLM-L-6-v2', alias='RERANK_MODEL')
    summarizer_model: str = Field(default='t5-small', alias='SUMMARIZER_MODEL')
    intent_model_path: str = Field(default='models/intent-distilbert', alias='INTENT_MODEL_PATH')
    nli_model: str = Field(default='cross-encoder/nli-deberta-v3-base', alias='NLI_MODEL')
    nli_entailment_threshold: float = Field(default=0.5, alias='NLI_ENTAILMENT_THRESHOLD')

    top_k: int = Field(default=30, alias='TOP_K')
    top_n: int = Field(default=5, alias='TOP_N')
    rerank_threshold: float = Field(default=0.15, alias='RERANK_THRESHOLD')
    confidence_low_threshold: float = Field(default=0.35, alias='CONFIDENCE_LOW_THRESHOLD')

    # Chunking
    chunk_max_chars: int = Field(default=1200, alias='CHUNK_MAX_CHARS')
    chunk_overlap: int = Field(default=150, alias='CHUNK_OVERLAP')

    # Summarizer
    summarizer_max_length: int = Field(default=130, alias='SUMMARIZER_MAX_LENGTH')
    summarizer_min_length: int = Field(default=25, alias='SUMMARIZER_MIN_LENGTH')
    snippet_max_chars: int = Field(default=220, alias='SNIPPET_MAX_CHARS')

    # Intent / concepts
    concept_diversity: float = Field(default=0.4, alias='CONCEPT_DIVERSITY')
    concept_top_n: int = Field(default=8, alias='CONCEPT_TOP_N')
    fallback_base_score: float = Field(default=0.35, alias='FALLBACK_BASE_SCORE')
    fallback_match_weight: float = Field(default=0.2, alias='FALLBACK_MATCH_WEIGHT')
    fallback_max_score: float = Field(default=0.95, alias='FALLBACK_MAX_SCORE')

    # Boosting
    intent_pattern_boost: float = Field(default=0.05, alias='INTENT_PATTERN_BOOST')
    concept_boost: float = Field(default=0.03, alias='CONCEPT_BOOST')
    retrieval_multiplier: int = Field(default=2, alias='RETRIEVAL_MULTIPLIER')

    # Database
    db_connection_timeout: int = Field(default=10, alias='DB_CONNECTION_TIMEOUT')
    db_wal_mode: bool = Field(default=True, alias='DB_WAL_MODE')


def _load_yaml_config(path: str = 'config.yaml') -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    yaml_cfg = _load_yaml_config()
    flat: dict[str, Any] = {}

    mapping = {
        ('app', 'env'): 'APP_ENV',
        ('app', 'log_level'): 'LOG_LEVEL',
        ('storage', 'db_path'): 'DB_PATH',
        ('storage', 'faiss_index_path'): 'FAISS_INDEX_PATH',
        ('storage', 'faiss_idmap_path'): 'FAISS_IDMAP_PATH',
        ('models', 'embedding_model'): 'EMBEDDING_MODEL',
        ('models', 'rerank_model'): 'RERANK_MODEL',
        ('models', 'summarizer_model'): 'SUMMARIZER_MODEL',
        ('models', 'intent_model_path'): 'INTENT_MODEL_PATH',
        ('models', 'nli_model'): 'NLI_MODEL',
        ('retrieval', 'nli_entailment_threshold'): 'NLI_ENTAILMENT_THRESHOLD',
        ('retrieval', 'top_k'): 'TOP_K',
        ('retrieval', 'top_n'): 'TOP_N',
        ('retrieval', 'rerank_threshold'): 'RERANK_THRESHOLD',
        ('retrieval', 'confidence_low_threshold'): 'CONFIDENCE_LOW_THRESHOLD',
        ('chunking', 'max_chars'): 'CHUNK_MAX_CHARS',
        ('chunking', 'overlap'): 'CHUNK_OVERLAP',
        ('summarizer', 'max_length'): 'SUMMARIZER_MAX_LENGTH',
        ('summarizer', 'min_length'): 'SUMMARIZER_MIN_LENGTH',
        ('summarizer', 'snippet_max_chars'): 'SNIPPET_MAX_CHARS',
        ('intent', 'concept_diversity'): 'CONCEPT_DIVERSITY',
        ('intent', 'concept_top_n'): 'CONCEPT_TOP_N',
        ('intent', 'fallback_base_score'): 'FALLBACK_BASE_SCORE',
        ('intent', 'fallback_match_weight'): 'FALLBACK_MATCH_WEIGHT',
        ('intent', 'fallback_max_score'): 'FALLBACK_MAX_SCORE',
        ('boosting', 'intent_pattern_boost'): 'INTENT_PATTERN_BOOST',
        ('boosting', 'concept_boost'): 'CONCEPT_BOOST',
        ('boosting', 'retrieval_multiplier'): 'RETRIEVAL_MULTIPLIER',
        ('database', 'connection_timeout'): 'DB_CONNECTION_TIMEOUT',
        ('database', 'wal_mode'): 'DB_WAL_MODE',
    }

    for (section, key), env_key in mapping.items():
        if section in yaml_cfg and key in yaml_cfg[section]:
            flat[env_key] = yaml_cfg[section][key]

    return Settings(**flat)
