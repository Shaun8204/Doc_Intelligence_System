from __future__ import annotations

import logging
import re
from pathlib import Path

from keybert import KeyBERT
from transformers import pipeline

from app.core.config import get_settings

LOGGER = logging.getLogger(__name__)

INTENT_LABELS = [
    'termination',
    'payment',
    'liability',
    'confidentiality',
    'governing_law',
    'dispute_resolution',
    'indemnity',
    'renewal',
    'assignment',
    'privacy',
    'other',
]

KEYWORDS = {
    'termination': ['terminate', 'termination', 'early exit', 'end the contract', 'notice period'],
    'payment': ['payment', 'fee', 'invoice', 'pricing', 'compensation'],
    'liability': ['liability', 'damages', 'limitation of liability', 'loss'],
    'confidentiality': ['confidential', 'nda', 'non-disclosure', 'secret'],
    'governing_law': ['governing law', 'jurisdiction', 'venue', 'applicable law'],
    'dispute_resolution': ['dispute', 'arbitration', 'mediation', 'court'],
    'indemnity': ['indemnify', 'indemnification', 'hold harmless'],
    'renewal': ['renew', 'auto-renewal', 'extension', 'term'],
    'assignment': ['assign', 'transfer rights', 'delegation'],
    'privacy': ['privacy', 'personal data', 'gdpr', 'ccpa', 'data processing'],
}


class IntentService:
    def __init__(self, model_path: str, embedding_model_name: str = 'sentence-transformers/all-MiniLM-L6-v2') -> None:
        settings = get_settings()
        self.model_path = model_path
        self.classifier = None

        path = Path(model_path)
        if path.exists() and any(path.iterdir()):
            self.classifier = pipeline('text-classification', model=str(path), tokenizer=str(path), top_k=1)
            LOGGER.info('Loaded fine-tuned intent classifier from %s', model_path)
        else:
            LOGGER.warning('Intent model path %s missing. Falling back to keyword classifier.', model_path)

        self.kw_model = KeyBERT(model=embedding_model_name)
        LOGGER.info('Loaded KeyBERT with %s for concept extraction', embedding_model_name)

        self.concept_diversity = settings.concept_diversity
        self.concept_top_n = settings.concept_top_n
        self.fallback_base_score = settings.fallback_base_score
        self.fallback_match_weight = settings.fallback_match_weight
        self.fallback_max_score = settings.fallback_max_score

    def predict(self, query: str) -> tuple[str, float]:
        if self.classifier is not None:
            out = self.classifier(query)[0][0]
            label = out['label'].lower().replace('label_', '')
            return label if label in INTENT_LABELS else 'other', float(out['score'])

        q = query.lower()
        best_label = 'other'
        best_score = 0.2
        for label, kws in KEYWORDS.items():
            matches = sum(1 for kw in kws if kw in q)
            if matches > 0:
                score = min(self.fallback_max_score,
                            self.fallback_base_score + self.fallback_match_weight * matches)
                if score > best_score:
                    best_label, best_score = label, score
        return best_label, best_score

    def extract_concepts(self, query: str) -> list[str]:
        """Extract semantic keyphrases using KeyBERT.

        Returns up to 8 multi-word concepts ranked by relevance to the query.
        Falls back to simple tokenization if the query is too short for KeyBERT.
        """
        if len(query.split()) < 3:
            tokens = re.findall(r'[A-Za-z][A-Za-z\-]{2,}', query.lower())
            return [t for t in tokens if t not in _STOP_WORDS][:self.concept_top_n]

        keywords = self.kw_model.extract_keywords(
            query,
            keyphrase_ngram_range=(1, 3),
            stop_words='english',
            top_n=self.concept_top_n,
            use_mmr=True,
            diversity=self.concept_diversity,
        )
        concepts = [kw for kw, _score in keywords]
        return concepts if concepts else self._fallback_tokens(query)

    @staticmethod
    def _fallback_tokens(query: str) -> list[str]:
        tokens = re.findall(r'[A-Za-z][A-Za-z\-]{2,}', query.lower())
        return [t for t in tokens if t not in _STOP_WORDS][:8]


_STOP_WORDS = {'what', 'when', 'where', 'does', 'this', 'that', 'with', 'from', 'into', 'about',
               'the', 'and', 'for', 'are', 'was', 'were', 'can', 'how', 'which', 'will'}
