"""End-to-end pipeline evaluation with before/after comparison.

Measures:
  1. Retrieval Recall@K and MRR (with and without concept boosting)
  2. Evidence Precision (how many reranked chunks are actually relevant)
  3. NLI Filter accuracy (does NLI correctly keep/drop chunks)
  4. Answer Faithfulness (token overlap + ROUGE-L between answer and evidence)
  5. Concept Quality (semantic vs regex concept extraction comparison)

Usage:
    python scripts/eval_pipeline.py --eval_file data/retrieval_eval.jsonl
    python scripts/eval_pipeline.py --eval_file data/retrieval_eval.jsonl --run_full_pipeline
"""
from __future__ import annotations

import argparse
import json
import re
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def recall_at_k(predicted: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    return 1.0 if any(p in relevant for p in predicted) else 0.0


def precision_at_k(predicted: list[str], relevant: set[str]) -> float:
    if not predicted:
        return 0.0
    return sum(1 for p in predicted if p in relevant) / len(predicted)


def reciprocal_rank(predicted: list[str], relevant: set[str]) -> float:
    for i, p in enumerate(predicted, start=1):
        if p in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(predicted: list[str], relevant: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    dcg = 0.0
    for i, p in enumerate(predicted[:k], start=1):
        if p in relevant:
            dcg += 1.0 / np.log2(i + 1)
    ideal_dcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def token_overlap(answer: str, evidence_texts: list[str]) -> float:
    a_tokens = set(answer.lower().split())
    ev_tokens = set(' '.join(evidence_texts).lower().split())
    if not a_tokens:
        return 0.0
    return len(a_tokens & ev_tokens) / len(a_tokens)


def rouge_l(answer: str, reference: str) -> float:
    """ROUGE-L F1 using longest common subsequence."""
    a_tokens = answer.lower().split()
    r_tokens = reference.lower().split()
    if not a_tokens or not r_tokens:
        return 0.0

    m, n = len(a_tokens), len(r_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a_tokens[i - 1] == r_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / m if m > 0 else 0.0
    recall = lcs_len / n if n > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Concept quality comparison
# ---------------------------------------------------------------------------

def regex_concepts(query: str) -> list[str]:
    """Old regex-based concept extraction (for comparison)."""
    stop = {'what', 'when', 'where', 'does', 'this', 'that', 'with', 'from',
            'into', 'about', 'the', 'and', 'for', 'are', 'was', 'were',
            'can', 'how', 'which', 'will'}
    tokens = re.findall(r'[A-Za-z][A-Za-z\-]{2,}', query.lower())
    return [t for t in tokens if t not in stop][:8]


def concept_relevance_score(concepts: list[str], intent: str, relevant_text: str) -> float:
    """How many extracted concepts appear in the relevant clause text."""
    if not concepts:
        return 0.0
    text = relevant_text.lower()
    hits = sum(1 for c in concepts if c.lower() in text)
    return hits / len(concepts)


# ---------------------------------------------------------------------------
# Eval runners
# ---------------------------------------------------------------------------

@dataclass
class EvalRow:
    query: str
    intent: str
    relevant_clause_ids: set[str]
    doc_ids: list[str] | None


def load_eval_data(path: str) -> list[EvalRow]:
    rows = []
    with Path(path).open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append(EvalRow(
                query=d['query'],
                intent=d.get('intent', 'other'),
                relevant_clause_ids=set(d.get('relevant_clause_ids', [])),
                doc_ids=d.get('doc_ids') or None,
            ))
    return rows


def eval_retrieval(eval_rows: list[EvalRow], k: int = 30) -> None:
    """Evaluate retrieval with and without concept boosting."""
    from app.core.config import get_settings
    from app.services.intent import IntentService
    from app.services.retrieval import RetrievalService

    settings = get_settings()
    intent_svc = IntentService(settings.intent_model_path, settings.embedding_model)
    retrieval_svc = RetrievalService(settings.embedding_model)

    print('\n' + '=' * 65)
    print('  RETRIEVAL EVALUATION')
    print('=' * 65)

    # --- Without concept boost (old behavior) ---
    recall_old, mrr_old, prec_old, ndcg_old = [], [], [], []
    for row in eval_rows:
        candidates = retrieval_svc.retrieve(
            query=row.query, intent_label=row.intent,
            top_k=k, doc_ids=row.doc_ids, concepts=None,
        )
        pred = [c.clause_id for c in candidates]
        recall_old.append(recall_at_k(pred, row.relevant_clause_ids))
        mrr_old.append(reciprocal_rank(pred, row.relevant_clause_ids))
        prec_old.append(precision_at_k(pred[:5], row.relevant_clause_ids))
        ndcg_old.append(ndcg_at_k(pred, row.relevant_clause_ids, k=5))

    # --- With concept boost (new behavior) ---
    recall_new, mrr_new, prec_new, ndcg_new = [], [], [], []
    for row in eval_rows:
        concepts = intent_svc.extract_concepts(row.query)
        candidates = retrieval_svc.retrieve(
            query=row.query, intent_label=row.intent,
            top_k=k, doc_ids=row.doc_ids, concepts=concepts,
        )
        pred = [c.clause_id for c in candidates]
        recall_new.append(recall_at_k(pred, row.relevant_clause_ids))
        mrr_new.append(reciprocal_rank(pred, row.relevant_clause_ids))
        prec_new.append(precision_at_k(pred[:5], row.relevant_clause_ids))
        ndcg_new.append(ndcg_at_k(pred, row.relevant_clause_ids, k=5))

    def avg(lst): return sum(lst) / max(1, len(lst))

    print(f'\n{"Metric":<25} {"Before (no concepts)":>20} {"After (KeyBERT)":>20} {"Delta":>10}')
    print('-' * 75)
    for name, old, new in [
        (f'Recall@{k}', avg(recall_old), avg(recall_new)),
        ('MRR', avg(mrr_old), avg(mrr_new)),
        ('Precision@5', avg(prec_old), avg(prec_new)),
        ('NDCG@5', avg(ndcg_old), avg(ndcg_new)),
    ]:
        delta = new - old
        sign = '+' if delta >= 0 else ''
        print(f'{name:<25} {old:>20.4f} {new:>20.4f} {sign}{delta:>9.4f}')


def eval_concepts(eval_rows: list[EvalRow]) -> None:
    """Compare regex vs KeyBERT concept extraction quality."""
    from app.core.config import get_settings
    from app.services.intent import IntentService
    from app.db import DB

    settings = get_settings()
    intent_svc = IntentService(settings.intent_model_path, settings.embedding_model)
    db = DB()

    print('\n' + '=' * 65)
    print('  CONCEPT EXTRACTION COMPARISON')
    print('=' * 65)

    all_chunks = db.get_chunks()
    chunk_text_by_clause = {r['clause_id']: r['chunk_text'] for r in all_chunks}

    regex_scores, keybert_scores = [], []

    print(f'\n{"Query":<50} {"Regex concepts":>30} {"KeyBERT concepts":>40}')
    print('-' * 120)

    for row in eval_rows:
        old_concepts = regex_concepts(row.query)
        new_concepts = intent_svc.extract_concepts(row.query)

        relevant_text = ' '.join(
            chunk_text_by_clause.get(cid, '') for cid in row.relevant_clause_ids
        )

        old_score = concept_relevance_score(old_concepts, row.intent, relevant_text)
        new_score = concept_relevance_score(new_concepts, row.intent, relevant_text)

        regex_scores.append(old_score)
        keybert_scores.append(new_score)

        q_short = row.query[:48]
        old_str = ', '.join(old_concepts[:4])
        new_str = ', '.join(new_concepts[:4])
        print(f'{q_short:<50} {old_str:>30} {new_str:>40}')

    avg_old = sum(regex_scores) / max(1, len(regex_scores))
    avg_new = sum(keybert_scores) / max(1, len(keybert_scores))
    delta = avg_new - avg_old
    sign = '+' if delta >= 0 else ''

    print(f'\n{"Metric":<40} {"Regex":>15} {"KeyBERT":>15} {"Delta":>10}')
    print('-' * 80)
    print(f'{"Avg concept relevance to ground truth":<40} {avg_old:>15.4f} {avg_new:>15.4f} {sign}{delta:>9.4f}')


def eval_nli(eval_rows: list[EvalRow], top_n: int = 5) -> None:
    """Evaluate NLI filtering: does it keep relevant chunks and drop irrelevant ones."""
    from app.core.config import get_settings
    from app.services.intent import IntentService
    from app.services.retrieval import RetrievalService
    from app.services.reranker import RerankerService
    from app.services.nli import NLIService

    settings = get_settings()
    intent_svc = IntentService(settings.intent_model_path, settings.embedding_model)
    retrieval_svc = RetrievalService(settings.embedding_model)
    reranker_svc = RerankerService(settings.rerank_model)
    nli_svc = NLIService(settings.nli_model, settings.nli_entailment_threshold)

    print('\n' + '=' * 65)
    print('  NLI EVIDENCE FILTER EVALUATION')
    print('=' * 65)

    # Track precision before and after NLI
    prec_before, prec_after = [], []
    kept_counts, total_counts = [], []
    correct_keeps, correct_drops = 0, 0
    wrong_keeps, wrong_drops = 0, 0

    for row in eval_rows:
        concepts = intent_svc.extract_concepts(row.query)
        candidates = retrieval_svc.retrieve(
            query=row.query, intent_label=row.intent,
            top_k=30, doc_ids=row.doc_ids, concepts=concepts,
        )
        reranked = reranker_svc.rerank(row.query, candidates, top_n=top_n)
        threshold_filtered = [(c, s) for c, s in reranked if s >= settings.rerank_threshold]

        if not threshold_filtered:
            continue

        # Before NLI
        pred_before = [c.clause_id for c, _ in threshold_filtered]
        prec_before.append(precision_at_k(pred_before, row.relevant_clause_ids))

        # After NLI
        nli_filtered = nli_svc.filter_evidence(row.query, threshold_filtered)
        pred_after = [c.clause_id for c, _ in nli_filtered]
        prec_after.append(precision_at_k(pred_after, row.relevant_clause_ids) if pred_after else 0.0)

        kept_counts.append(len(nli_filtered))
        total_counts.append(len(threshold_filtered))

        # Track correct/incorrect NLI decisions
        nli_kept_ids = {c.clause_id for c, _ in nli_filtered}
        nli_dropped_ids = {c.clause_id for c, _ in threshold_filtered} - nli_kept_ids

        for cid in nli_kept_ids:
            if cid in row.relevant_clause_ids:
                correct_keeps += 1
            else:
                wrong_keeps += 1
        for cid in nli_dropped_ids:
            if cid not in row.relevant_clause_ids:
                correct_drops += 1
            else:
                wrong_drops += 1

    def avg(lst): return sum(lst) / max(1, len(lst))

    print(f'\n{"Metric":<40} {"Before NLI":>15} {"After NLI":>15} {"Delta":>10}')
    print('-' * 80)

    pb, pa = avg(prec_before), avg(prec_after)
    delta = pa - pb
    sign = '+' if delta >= 0 else ''
    print(f'{"Evidence Precision":<40} {pb:>15.4f} {pa:>15.4f} {sign}{delta:>9.4f}')

    print(f'\n  Chunks kept by NLI:    {sum(kept_counts)}/{sum(total_counts)} '
          f'(avg {avg(kept_counts):.1f}/{avg(total_counts):.1f} per query)')

    total_decisions = correct_keeps + correct_drops + wrong_keeps + wrong_drops
    accuracy = (correct_keeps + correct_drops) / max(1, total_decisions)
    print(f'\n  NLI Decision Accuracy: {accuracy:.4f}')
    print(f'    Correct keeps:  {correct_keeps}')
    print(f'    Correct drops:  {correct_drops}')
    print(f'    Wrong keeps:    {wrong_keeps} (irrelevant chunk passed NLI)')
    print(f'    Wrong drops:    {wrong_drops} (relevant chunk rejected by NLI)')


def eval_full_pipeline(eval_rows: list[EvalRow]) -> None:
    """Run full ask() pipeline and evaluate answer quality."""
    from app.services.pipeline import DocumentIntelligencePipeline

    pipeline = DocumentIntelligencePipeline()

    print('\n' + '=' * 65)
    print('  FULL PIPELINE (ANSWER QUALITY) EVALUATION')
    print('=' * 65)

    faithfulness_scores = []
    rouge_scores = []
    results = []

    for row in eval_rows:
        response = pipeline.ask(
            query=row.query, doc_ids=row.doc_ids, top_k=30, top_n=5,
        )

        evidence_texts = [e.snippet for e in response.bullet_evidence]
        evidence_joined = ' '.join(evidence_texts)

        faith = token_overlap(response.final_answer, evidence_texts)
        rl = rouge_l(response.final_answer, evidence_joined)

        faithfulness_scores.append(faith)
        rouge_scores.append(rl)

        # Check if cited clauses match ground truth
        cited = {c.clause_id for c in response.citations}
        citation_hit = 1.0 if cited & row.relevant_clause_ids else 0.0

        results.append({
            'query': row.query,
            'intent_pred': response.intent_label,
            'intent_gt': row.intent,
            'intent_correct': response.intent_label == row.intent,
            'citation_hit': citation_hit,
            'faithfulness': faith,
            'rouge_l': rl,
            'n_evidence': len(response.bullet_evidence),
            'answer_preview': response.final_answer[:100],
        })

    def avg(lst): return sum(lst) / max(1, len(lst))

    intent_acc = avg([1.0 if r['intent_correct'] else 0.0 for r in results])
    citation_acc = avg([r['citation_hit'] for r in results])

    print(f'\n{"Metric":<40} {"Score":>15}')
    print('-' * 55)
    print(f'{"Intent Accuracy":<40} {intent_acc:>15.4f}')
    print(f'{"Citation Hit Rate":<40} {citation_acc:>15.4f}')
    print(f'{"Avg Faithfulness (token overlap)":<40} {avg(faithfulness_scores):>15.4f}')
    print(f'{"Avg ROUGE-L":<40} {avg(rouge_scores):>15.4f}')
    print(f'{"Avg Evidence Chunks per Answer":<40} {avg([r["n_evidence"] for r in results]):>15.1f}')

    print(f'\n  Per-query results:')
    print(f'  {"Query":<45} {"Intent":>6} {"Cite":>6} {"Faith":>7} {"ROUGE":>7}')
    print('  ' + '-' * 71)
    for r in results:
        q = r['query'][:43]
        intent_mark = 'Y' if r['intent_correct'] else 'N'
        cite_mark = 'Y' if r['citation_hit'] else 'N'
        print(f'  {q:<45} {intent_mark:>6} {cite_mark:>6} {r["faithfulness"]:>7.3f} {r["rouge_l"]:>7.3f}')

    # Save predictions for further analysis
    pred_path = Path('data/predictions.jsonl')
    with pred_path.open('w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    print(f'\n  Predictions saved to {pred_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description='End-to-end pipeline evaluation')
    parser.add_argument('--eval_file', default='data/retrieval_eval.jsonl')
    parser.add_argument('--k', type=int, default=30, help='Top-K for retrieval')
    parser.add_argument('--run_full_pipeline', action='store_true',
                        help='Also run full pipeline eval (slower, loads all models)')
    args = parser.parse_args()

    eval_rows = load_eval_data(args.eval_file)
    print(f'Loaded {len(eval_rows)} eval queries from {args.eval_file}')

    eval_retrieval(eval_rows, k=args.k)
    eval_concepts(eval_rows)
    eval_nli(eval_rows)

    if args.run_full_pipeline:
        eval_full_pipeline(eval_rows)

    print('\n' + '=' * 65)
    print('  EVALUATION COMPLETE')
    print('=' * 65)


if __name__ == '__main__':
    main()
