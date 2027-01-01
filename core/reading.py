"""Paced-reading therapy: highlight schedule, speech-follow alignment, reading statistics, HTML."""
from __future__ import annotations

import difflib
import html
import re

from .detector import norm


def words_of(passage: str):
    return re.findall(r"\S+", passage)


def schedule(passage_words, cpm: int):
    """Start time (seconds) of each word at a pace of `cpm` characters per minute (spaces included)."""
    t, out = 0.0, []
    for w in passage_words:
        out.append(t)
        t += (len(w) + 1) * 60.0 / max(cpm, 1)
    return out, t


def render(passage_words, current=None, done=None, missed=None):
    """HTML with the current word highlighted, read words dimmed, missed words underlined."""
    done, missed = done or set(), missed or set()
    parts = []
    for i, w in enumerate(passage_words):
        e = html.escape(w)
        if i == current:
            parts.append(f'<mark style="background:#ffd54f;border-radius:4px;padding:0 3px">{e}</mark>')
        elif i in missed:
            parts.append(f'<span style="text-decoration:underline wavy #d84315" title="skipped">{e}</span>')
        elif i in done:
            parts.append(f'<span style="color:#9aa5b1">{e}</span>')
        else:
            parts.append(e)
    return ('<div style="font-size:1.45rem;line-height:2.1;max-width:46rem;font-family:Georgia,serif">'
            + " ".join(parts) + "</div>")


def align(passage_words, spoken):
    """Map spoken words (with timestamps) onto passage words. Returns {passage_index: spoken Word}, missed indices."""
    p = [norm(w) for w in passage_words]
    s = [norm(w.word) for w in spoken]
    sm = difflib.SequenceMatcher(a=p, b=s, autojunk=False)
    match = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            match[a + k] = spoken[b + k]
    last = max(match) if match else -1
    missed = {i for i in range(last + 1) if i not in match and p[i]}
    return match, missed


def reading_stats(passage_words, match, missed, seconds):
    read = len(match)
    covered = (max(match) + 1) if match else 0
    return {"passage_words": len(passage_words), "words_matched": read, "words_skipped": len(missed),
            "accuracy": read / covered if covered else 0.0, "words_per_minute": 60.0 * read / seconds if seconds > 0 else 0.0}
