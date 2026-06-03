from __future__ import annotations

import argparse
import json
from pathlib import Path


def token_overlap(answer: str, evidence: list[str]) -> float:
    a = set(answer.lower().split())
    ev = set(' '.join(evidence).lower().split())
    if not a:
        return 0.0
    return len(a.intersection(ev)) / len(a)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions_file', required=True, help='JSONL rows with final_answer and bullet_evidence[].snippet')
    parser.add_argument('--manual_template', default='data/manual_eval_template.csv')
    args = parser.parse_args()

    scores = []
    rows = []

    with Path(args.predictions_file).open('r', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            evidence = [e.get('snippet', '') for e in row.get('bullet_evidence', [])]
            overlap = token_overlap(row.get('final_answer', ''), evidence)
            scores.append(overlap)
            rows.append((row.get('query', ''), row.get('final_answer', ''), overlap))

    avg = sum(scores) / max(1, len(scores))
    print(f'Faithfulness lexical-overlap score: {avg:.4f}')

    template_path = Path(args.manual_template)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    with template_path.open('w', encoding='utf-8') as f:
        f.write('query,answer,is_faithful_0_1,notes\n')
        for q, ans, overlap in rows:
            safe_q = q.replace(',', ' ')
            safe_a = ans.replace(',', ' ')
            f.write(f'{safe_q},{safe_a},,{overlap:.3f}\n')

    print(f'Manual eval template written to {template_path}')


if __name__ == '__main__':
    main()
