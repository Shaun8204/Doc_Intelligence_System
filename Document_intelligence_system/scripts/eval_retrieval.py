from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.services.retrieval import RetrievalService


def recall_at_k(pred_ids: list[str], gt_ids: set[str]) -> float:
    if not gt_ids:
        return 0.0
    return 1.0 if any(pid in gt_ids for pid in pred_ids) else 0.0


def reciprocal_rank(pred_ids: list[str], gt_ids: set[str]) -> float:
    for i, pid in enumerate(pred_ids, start=1):
        if pid in gt_ids:
            return 1.0 / i
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_file', required=True, help='JSONL: {query, intent, relevant_clause_ids:[...] }')
    parser.add_argument('--k', type=int, default=30)
    args = parser.parse_args()

    settings = get_settings()
    retrieval = RetrievalService(settings.embedding_model)

    rec_scores = []
    mrr_scores = []

    with Path(args.eval_file).open('r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            candidates = retrieval.retrieve(
                query=row['query'],
                intent_label=row.get('intent', 'other'),
                top_k=args.k,
                doc_ids=row.get('doc_ids'),
            )
            pred = [c.clause_id for c in candidates]
            gt = set(row.get('relevant_clause_ids', []))
            rec_scores.append(recall_at_k(pred, gt))
            mrr_scores.append(reciprocal_rank(pred, gt))

    r_at_k = sum(rec_scores) / max(1, len(rec_scores))
    mrr = sum(mrr_scores) / max(1, len(mrr_scores))

    print(f'Recall@{args.k}: {r_at_k:.4f}')
    print(f'MRR: {mrr:.4f}')


if __name__ == '__main__':
    main()
