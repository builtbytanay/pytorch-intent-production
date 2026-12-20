import re

import torch
from torch import nn

MAX_TOKENS = 128


def tokens(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)[:MAX_TOKENS]


def vocabulary(texts):
    words = sorted({word for text in texts for word in tokens(text)})
    return {word: index + 2 for index, word in enumerate(words)}


def encode(texts, vocab):
    rows = [[vocab.get(word, 1) for word in tokens(text)] or [1] for text in texts]
    width = max(map(len, rows))
    return torch.tensor([row + [0] * (width - len(row)) for row in rows], dtype=torch.long)


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size, classes, dimension=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dimension, padding_idx=0)
        self.head = nn.Linear(dimension, classes)

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(-1)
        pooled = (self.embedding(ids) * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.head(pooled)
