# Document Intelligence System

End-to-end contract/policy document intelligence pipeline with grounded answers and citations.

## Architecture

```text
Documents (PDF/TXT/DOCX)
  -> Text Extraction
  -> Hierarchical Chunking (section_title + clause_id + char_range)
  -> SQLite (raw text + chunks + metadata)
  -> Embeddings (Sentence-Transformer)
  -> FAISS Index

Query
  -> Intent Classification (DistilBERT fine-tuned path, keyword fallback)
  -> Concept Extraction
  -> Bi-encoder Retrieval (Top-K)
  -> Intent-based Boosting
  -> Cross-encoder Reranking (Top-N)
  -> Threshold Guardrail / Verbatim Support Mode
  -> Summarizer (T5/BART)
  -> Final Answer + Evidence + Citations
```

## Repo Structure

```text
app/
  core/
  services/
  main.py
  db.py
  schemas.py
ui/
  index.html
models/
data/
scripts/
  train_intent.py
  train_summarizer.py
  eval_retrieval.py
  eval_qa.py
  load_datasets.py
notebooks/
config.yaml
.env.example
requirements.txt
Dockerfile
docker-compose.yml
```

## Setup

1. Create environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Configure env:

```bash
cp .env.example .env
```

3. Run API/UI:

```bash
python -m app.main
```

or

```bash
uvicorn app.main:app --reload
```

4. Open UI:

- http://127.0.0.1:8000/

## API

### `POST /ingest`
Upload one or more files (`.pdf`, `.txt`, `.docx`).

Returns:
- `ingested_docs`
- `chunks_created`

### `POST /ask`
Body:

```json
{
  "query": "Can this contract be terminated early?",
  "doc_ids": null,
  "top_k": 30,
  "top_n": 5
}
```

Returns:
- `final_answer`
- `bullet_evidence` with `clause_id` and snippet
- `citations` list with `(doc_id, clause_id, section_title, char_range)`

### `GET /doc/{doc_id}/chunks`
Returns all chunks for citation drill-down.

## Working Local Demo

1. Start app:

```bash
uvicorn app.main:app --reload
```

2. In UI upload sample docs:
- `data/sample_contract_1.txt`
- `data/sample_contract_2.txt`
- `data/sample_policy_1.txt`

3. Ask:
- `Can this be terminated early?`

Expected behavior:
- Intent predicted as `termination`
- Top termination clauses surfaced
- Grounded answer with citations and expandable chunk text

## Training Scripts

### Intent model (CUAD-based)

```bash
python scripts/train_intent.py --model_name distilbert-base-uncased --output_dir models/intent-distilbert
```

### Summarizer model (baseline CUAD pairs)

```bash
python scripts/train_summarizer.py --dataset cuad --model_name t5-small --output_dir models/summarizer-t5
```

If fine-tuning is expensive, keep default `t5-small` and run inference-only.

### Retrieval evaluation (Recall@K + MRR)

```bash
python scripts/eval_retrieval.py --eval_file data/retrieval_eval.jsonl --k 30
```

`data/retrieval_eval.jsonl` format:

```json
{"query": "Can it be terminated early?", "intent": "termination", "relevant_clause_ids": ["clause_0003"], "doc_ids": ["contract_abc123"]}
```

### QA faithfulness check + manual template

```bash
python scripts/eval_qa.py --predictions_file data/predictions.jsonl
```

Outputs lexical overlap score and writes `data/manual_eval_template.csv`.

## Dataset Support

Implemented loaders / mappings for:
- CUAD (`theatticusproject/cuad`)
- ContractNLI (`lexlms/contractnli` via HF mirror)
- LEDGAR (`coastalchp/ledgar`)

Utility:

```bash
python scripts/load_datasets.py --name cuad
python scripts/load_datasets.py --name contractnli
python scripts/load_datasets.py --name ledgar
```

Optional extension datasets (manual integration): PrivacyQA, OPP-115 / OPPT.

## Configuration

- `.env` controls runtime model and threshold settings
- `config.yaml` mirrors defaults for reproducibility

Priority: environment variables override YAML defaults.

## Docker

```bash
docker compose up --build
```

## Notes on Grounding / Guardrails

- Summarizer only receives selected evidence chunks.
- If rerank scores do not pass threshold, system returns:
  - `I couldn't find supporting clauses.`
- If confidence is low, system switches to verbatim support mode with quoted lines + clause citations.

## Model Defaults

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Intent: `distilbert-base-uncased` fine-tuned and saved to `models/intent-distilbert`
- Summarizer: `t5-small`
