"""Next-word and word-combination suggestions with a pretrained BERT fill-mask model."""
from __future__ import annotations

import re

_pipe = None
MODEL = "bert-base-uncased"


def get_pipe(model: str = MODEL):
    global _pipe
    if _pipe is None:
        from transformers import pipeline
        _pipe = pipeline("fill-mask", model=model)
    return _pipe


def _clean(tok: str) -> str | None:
    t = tok.strip()
    if not t or t.startswith("##") or not re.fullmatch(r"[A-Za-z']+", t):
        return None
    return t


def next_words(text: str, k: int = 5, pipe=None):
    """Top-k likely next words after `text` (BERT predicts a [MASK] at the end of the sentence)."""
    p = pipe or get_pipe()
    text = text.strip()
    if not text:
        return []
    out, seen = [], set()
    for r in p(f"{text} {p.tokenizer.mask_token}.", top_k=max(20, 4 * k)):
        w = _clean(r["token_str"])
        if w and w.lower() not in seen:
            seen.add(w.lower())
            out.append({"word": w, "score": float(r["score"])})
        if len(out) == k:
            break
    return out


def combinations(text: str, k: int = 3, pipe=None):
    """Likely two-word continuations: each of the top next words, followed by its own best next word."""
    out = []
    for first in next_words(text, k, pipe):
        nxt = next_words(f"{text} {first['word']}", 1, pipe)
        if nxt:
            out.append({"phrase": f"{first['word']} {nxt[0]['word']}", "score": first["score"] * nxt[0]["score"]})
    return sorted(out, key=lambda d: -d["score"])
