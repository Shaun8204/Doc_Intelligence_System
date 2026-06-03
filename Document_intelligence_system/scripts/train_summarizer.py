from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments


def build_pairs(dataset_name: str):
    if dataset_name == 'cuad':
        ds = load_dataset('theatticusproject/cuad')

        def map_fn(example: dict) -> dict:
            q = str(example.get('question', ''))
            ctx = str(example.get('context', ''))
            answers = example.get('answers', {})
            texts = answers.get('text', []) if isinstance(answers, dict) else []
            target = texts[0] if texts else 'No supporting clause found.'
            src = f'question: {q} evidence: {ctx[:900]}'
            return {'source': src, 'target': target}

        mapped = ds.map(map_fn)
        cols = [c for c in mapped['train'].column_names if c not in {'source', 'target'}]
        return mapped.remove_columns(cols)

    raise ValueError('Unsupported dataset_name. Use "cuad".')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='cuad')
    parser.add_argument('--model_name', default='t5-small')
    parser.add_argument('--output_dir', default='models/summarizer-t5')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_train_samples', type=int, default=4000)
    args = parser.parse_args()

    ds = build_pairs(args.dataset)
    train_ds = ds['train'].select(range(min(args.max_train_samples, len(ds['train']))))
    eval_ds = ds.get('validation', train_ds.select(range(min(400, len(train_ds)))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    def preprocess(batch: dict) -> dict:
        model_inputs = tokenizer(batch['source'], truncation=True, max_length=512)
        labels = tokenizer(text_target=batch['target'], truncation=True, max_length=128)
        model_inputs['labels'] = labels['input_ids']
        return model_inputs

    train_tok = train_ds.map(preprocess, batched=True)
    eval_tok = eval_ds.map(preprocess, batched=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        learning_rate=3e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        report_to='none',
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        tokenizer=tokenizer,
    )

    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == '__main__':
    main()
