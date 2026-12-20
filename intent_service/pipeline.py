import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn

from .model import IntentClassifier, encode, tokens, vocabulary


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not {'text', 'label'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV requires text,label columns')
        rows = [(row['text'].strip(), row['label'].strip()) for row in reader]
    if not rows or any(not text or not label or not tokens(text) for text, label in rows):
        raise ValueError('Dataset must contain nonempty text and labels')
    return rows


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_artifact(path):
    # Only load artifacts produced by your trusted training pipeline.
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle['schema'] != 1:
        raise ValueError('Unsupported artifact schema')
    model = IntentClassifier(len(bundle['vocab']) + 2, len(bundle['labels']))
    model.load_state_dict(bundle['model'])
    model.eval()
    return model, bundle


def train(data, output, epochs=30, seed=42, resume=None, batch_size=16):
    if epochs < 1 or batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    rows = read_csv(data)
    fingerprint = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    labels = sorted({label for _, label in rows})
    if len(labels) < 2:
        raise ValueError('Training requires at least two labels')
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    vocab = vocabulary(text for text, _ in rows)
    model = IntentClassifier(len(vocab) + 2, len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    generator = torch.Generator().manual_seed(seed)
    start = 0
    if resume:
        _, saved = load_artifact(resume)
        if (saved['data_sha256'], saved['seed'], saved['batch_size']) != (fingerprint, seed, batch_size):
            raise ValueError('Resume requires identical data, seed, and batch size')
        if saved['vocab'] != vocab or saved['labels'] != labels:
            raise ValueError('Resume vocabulary or labels differ')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['shuffle_rng'])
        torch.set_rng_state(saved['torch_rng'])
        start = saved['epoch']
    if epochs <= start:
        raise ValueError('epochs must exceed the checkpoint epoch; it is a total target')
    target = torch.tensor([labels.index(label) for _, label in rows])
    for epoch in range(start, epochs):
        model.train()
        total_loss = 0.0
        order = torch.randperm(len(rows), generator=generator).tolist()
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            ids = encode([rows[index][0] for index in indices], vocab)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(ids), target[indices])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        bundle = dict(schema=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                      vocab=vocab, labels=labels, epoch=epoch + 1, seed=seed,
                      batch_size=batch_size, data_sha256=fingerprint,
                      shuffle_rng=generator.get_state(), torch_rng=torch.get_rng_state())
        atomic_save(bundle, output)
        print(json.dumps({'epoch': epoch + 1, 'train_loss': total_loss / len(rows)}))
    return bundle


def evaluate(model_path, data):
    model, bundle = load_artifact(model_path)
    rows = read_csv(data)
    unknown = {label for _, label in rows} - set(bundle['labels'])
    if unknown:
        raise ValueError('Evaluation contains unknown labels')
    train_hash = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    if train_hash == bundle['data_sha256']:
        raise ValueError('Evaluation data must differ from training data')
    size = len(bundle['labels'])
    confusion = [[0] * size for _ in range(size)]
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            predicted = model(encode([text for text, _ in batch], bundle['vocab'])).argmax(1).tolist()
            for (_, label), guess in zip(batch, predicted):
                confusion[bundle['labels'].index(label)][guess] += 1
    f1 = []
    for index in range(size):
        tp = confusion[index][index]
        denominator = sum(confusion[index]) + sum(row[index] for row in confusion)
        f1.append(2 * tp / denominator if denominator else 0.0)
    return {'samples': len(rows), 'accuracy': sum(confusion[i][i] for i in range(size)) / len(rows),
            'macro_f1': sum(f1) / size, 'labels': bundle['labels'], 'confusion_matrix': confusion}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--data', required=True)
    training.add_argument('--output', default='artifacts/model.pt')
    training.add_argument('--epochs', type=int, default=30)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--batch-size', type=int, default=16)
    training.add_argument('--resume')
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--model', default='artifacts/model.pt')
    evaluation.add_argument('--data', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'train':
        train(**args)
    else:
        print(json.dumps(evaluate(args['model'], args['data']), indent=2))


if __name__ == '__main__':
    main()
