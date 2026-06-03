from __future__ import annotations

import argparse
from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

LABELS = [
    'termination', 'payment', 'liability', 'confidentiality', 'governing_law',
    'dispute_resolution', 'indemnity', 'renewal', 'assignment', 'privacy', 'other'
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def load_cuad() -> DatasetDict:
    ds = load_dataset('theatticusproject/cuad')

    def to_intent(example: dict) -> dict:
        q = str(example.get('question', '')).lower()
        context = str(example.get('context', ''))

        label = 'other'
        mapping = {
            'terminate': 'termination',
            'payment': 'payment',
            'liability': 'liability',
            'confidential': 'confidentiality',
            'governing law': 'governing_law',
            'dispute': 'dispute_resolution',
            'indemn': 'indemnity',
            'renew': 'renewal',
            'assign': 'assignment',
            'privacy': 'privacy',
            'personal data': 'privacy',
        }
        for k, v in mapping.items():
            if k in q:
                label = v
                break

        text = f"Q: {example.get('question', '')} [SEP] C: {context[:600]}"
        return {'text': text, 'label': LABEL2ID[label]}

    mapped = ds.map(to_intent)
    mapped = mapped.remove_columns([c for c in mapped['train'].column_names if c not in {'text', 'label'}])
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='distilbert-base-uncased')
    parser.add_argument('--output_dir', default='models/intent-distilbert')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()

    ds = load_cuad()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(x: dict) -> dict:
        return tokenizer(x['text'], truncation=True, max_length=256)

    ds_tok = ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        load_best_model_at_end=False,
        report_to='none',
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok['train'],
        eval_dataset=ds_tok.get('validation', ds_tok['train'].select(range(min(1000, len(ds_tok['train']))))),
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == '__main__':
    main()
