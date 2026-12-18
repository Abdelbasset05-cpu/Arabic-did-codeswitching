"""Char-TF: our character-level transformer, written layer by layer (no pretraining).

2 pre-LayerNorm encoder blocks, 4-head self-attention (implemented by hand, with a
padding mask), model size 128, feed-forward 256, mean pooling over real characters,
linear output over the 6 varieties. About 286k parameters.
"""
import math
from collections import Counter

import torch
import torch.nn as nn

MAX_LEN, PAD, UNK = 128, 0, 1


def build_vocab(train_texts, extra_chars="", min_count=2):
    """Every character seen at least `min_count` times in training, plus PAD and UNK.

    `extra_chars` adds symbols that do not occur in MADAR (used by the augmentation
    experiment to add the Latin letters of the French/English word lists).
    """
    counts = Counter(ch for t in train_texts for ch in t)
    chars = {ch for ch, n in counts.items() if n >= min_count} | set(extra_chars)
    itos = ["[PAD]", "[UNK]"] + sorted(chars)
    return itos, {ch: i for i, ch in enumerate(itos)}


def encode(texts, stoi, max_len=MAX_LEN):
    X = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [stoi.get(ch, UNK) for ch in t[:max_len]]
        if ids:
            X[i, : len(ids)] = torch.tensor(ids)
    return X


def unknown_char_share(texts, stoi, max_len=MAX_LEN):
    """Percentage of characters that map to [UNK] (38% for code-switched text before the fix)."""
    n = sum(min(len(t), max_len) for t in texts)
    return 100 * (encode(texts, stoi, max_len) == UNK).sum().item() / max(1, n)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv, self.out, self.drop = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))  # no attention to padding
        return self.out((self.drop(scores.softmax(-1)) @ v).transpose(1, 2).reshape(B, L, d))


class EncoderBlock(nn.Module):
    """Pre-LayerNorm block: x + Attn(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d, heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        x = x + self.drop(self.attn(self.ln1(x), pad_mask))
        return x + self.drop(self.ff(self.ln2(x)))


class CharTransformer(nn.Module):
    def __init__(self, vocab_size, n_classes, d=128, heads=4, layers=2, d_ff=256, dropout=0.1, max_len=MAX_LEN):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([EncoderBlock(d, heads, d_ff, dropout) for _ in range(layers)])
        self.ln, self.head, self.drop = nn.LayerNorm(d), nn.Linear(d, n_classes), nn.Dropout(dropout)

    def forward(self, ids):
        pad_mask = ids == PAD
        x = self.drop(self.tok(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))[None])
        for blk in self.blocks:
            x = blk(x, pad_mask)
        keep = (~pad_mask).unsqueeze(-1).float()
        return self.head((self.ln(x) * keep).sum(1) / keep.sum(1).clamp(min=1))  # mean over real characters


if __name__ == "__main__":
    m = CharTransformer(vocab_size=57, n_classes=6)
    print("parameters:", sum(p.numel() for p in m.parameters()))
