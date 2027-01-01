"""Disfluency detection.

Two detectors, both real (nothing is simulated):

1. Rule-based (always available): works on the word timestamps from the transcript and the audio
   loudness.
   - repetition    a whole word repeated ("I I I", "the the"), a phrase repeated ("you could you could"),
                   or a sound/part-word repetition ("g-going", "b- ball", "go going")
   - prolongation  a word held much longer than its length predicts with sound throughout, or
                   stretched letters ("sssso")
   - block         a silent pause of at least 0.8 s in the middle of a phrase (checked against loudness);
                   pauses after a comma must reach 1.5 s and after a sentence end 2.5 s, since shorter
                   ones are normal breathing pauses
   - interjection  filler words ("um", "uh", "er", "hmm")
2. A trained classifier (optional, models/stutter_clf.joblib): MFCC statistics of 3-second windows,
   trained on SEP-28k with scripts/train_classifier.py. It labels windows with the SEP-28k classes.

The summary reports the percentage of words with a disfluency (a word-level version of the %SS
fluency measure used by speech therapists). This is a practice aid, not a clinical diagnosis.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .audio import SR, loudness

FILLERS = {"um", "uh", "er", "erm", "ah", "hmm", "mm", "uhm", "umm", "uhh"}
COMMON_SHORT = {"a", "i", "the", "to", "in", "on", "an", "of", "at", "and", "for", "it", "is", "be", "we", "he", "my", "me",
                "so", "no", "go", "do", "up", "as", "or", "by", "us", "am", "are", "can", "not", "but", "all", "you"}
DOUBLE_OK = {"yeah", "yes", "no", "very", "bye", "ha", "okay", "ok", "really", "well"}
TYPES = ("repetition", "prolongation", "block", "interjection")
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "stutter_clf.joblib")


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9'\-]", "", w.lower()).strip("-'")


def detect(words, audio: np.ndarray | None = None, block_gap: float = 0.8):
    """Rule-based events: list of dicts {type, start, end, text, detail}."""
    ev = []
    toks = [norm(w.word) for w in words]
    # interjections
    for w, t in zip(words, toks):
        if t in FILLERS:
            ev.append(dict(type="interjection", start=w.start, end=w.end, text=w.word, detail="filler word"))
    # Repetitions are found on the content words only: punctuation tokens such as "-" and fillers are
    # skipped, so "which is - which is" and "you could, um, you could" are found.
    content = [k for k, t in enumerate(toks) if t and t not in FILLERS]
    ct = [toks[k] for k in content]

    def same(i, j):  # content positions i and j hold the same word ("AS" the exam is not "as")
        a, b = words[content[i]].word.strip(".,?!;:"), words[content[j]].word.strip(".,?!;:")
        if (len(a) > 1 and a.isupper()) != (len(b) > 1 and b.isupper()):
            return False
        return ct[i] == ct[j]

    def span(i, j, detail):
        a, b = content[i], content[j]
        ev.append(dict(type="repetition", start=words[a].start, end=words[b].end,
                       text=" ".join(w.word for w in words[a:b + 1]), detail=detail))

    # whole-word repetitions (runs of the same word); "yeah, yeah" and "very very" are normal speech
    i = 0
    while i < len(ct):
        j = i
        while j + 1 < len(ct) and same(j + 1, i):
            j += 1
        if j > i and ct[i] not in DOUBLE_OK:
            span(i, j, f"word repeated {j - i + 1} times")
        i = j + 1
    # phrase repetitions: "you could you could", "or you could or you could"
    covered = set()
    for n in (4, 3, 2):
        for i in range(len(ct) - 2 * n + 1):
            if all(same(i + q, i + n + q) for q in range(n)) and len(set(ct[i:i + n])) > 1 \
                    and not covered & set(range(i, i + 2 * n)):
                span(i, i + 2 * n - 1, f"phrase of {n} words repeated")
                covered |= set(range(i, i + 2 * n))
    # restarts: the speaker breaks off with a dash and starts the phrase again ("I'm in my - I'm in the")
    for k, w in enumerate(words[:-1]):
        raw = w.word.strip()
        if not (raw in ("-", "--", "\u2013", "\u2014") or raw.endswith((" -", "\u2014"))):
            continue
        after = [i for i, c in enumerate(content) if c > k]
        if not after:
            continue
        a0 = after[0]
        before = list(range(max(0, a0 - 4), a0))
        for n in (3, 2):
            hit = next((b for b in before if b + n <= a0 and a0 + n <= len(ct)
                        and all(same(b + q, a0 + q) for q in range(n))), None)
            if hit is not None:
                span(hit, a0 + n - 1, "restarted phrase")
                break
    # sound / part-word repetitions
    for k, (w, t) in enumerate(zip(words, toks)):
        raw = re.sub(r"[^a-z\-]", "", w.word.lower())
        parts = raw.split("-")
        nxt = toks[k + 1] if k + 1 < len(words) else ""
        if len(parts) >= 2 and parts[-1] and all(parts[:-1]) and all(len(q) <= 3 for q in parts[:-1]) \
                and parts[-1].startswith(parts[0][0]):
            ev.append(dict(type="repetition", start=w.start, end=w.end, text=w.word, detail="sound repetition"))
        elif raw.endswith("-") and t and nxt.startswith(t):
            ev.append(dict(type="repetition", start=w.start, end=words[k + 1].end, text=f"{w.word} {words[k + 1].word}",
                           detail="part-word repetition"))
        elif 1 <= len(t) <= 3 and len(nxt) > len(t) + 1 and nxt.startswith(t) and t not in COMMON_SHORT:
            ev.append(dict(type="repetition", start=w.start, end=words[k + 1].end, text=f"{w.word} {words[k + 1].word}",
                           detail="part-word repetition"))
    lt, ld = loudness(audio) if audio is not None and len(audio) else (None, None)
    speech_db = np.percentile(ld, 90) if ld is not None else None
    # prolongations: a word held far longer than its length predicts, with sound all the way through
    # (the recogniser sometimes stretches a word's end time over the silence after it; that is not a prolongation)
    for w, t in zip(words, toks):
        dur = w.end - w.start
        spelled = bool(re.search(r"([a-z])\1\1", t))
        if t and t not in FILLERS and (dur > max(0.9, 0.14 * len(t) + 0.45) or spelled):
            if not spelled and ld is not None:
                m = (lt >= w.start) & (lt <= w.end)
                if m.any() and np.mean(ld[m] > speech_db - 20) < 0.7:
                    continue
            ev.append(dict(type="prolongation", start=w.start, end=w.end, text=w.word, detail=f"held {dur:.2f} s"))
    # blocks: long silent gaps inside speech. Pauses at sentence ends and commas are normal breathing
    # pauses, so they must be much longer before they count.
    if len(words) > 1:
        for a, b in zip(words[:-1], words[1:]):
            gap = b.start - a.end
            end = a.word.strip()[-1:] if a.word.strip() else ""
            need = max(2.5, 3 * block_gap) if end in ".?!" else (max(1.5, 2 * block_gap) if end in ",;:" else block_gap)
            if gap >= need:
                silent = True
                if ld is not None:
                    m = (lt >= a.end) & (lt <= b.start)
                    silent = (not m.any()) or np.median(ld[m]) < speech_db - 20
                if silent:
                    detail = f"pause before '{b.word}'"
                    if ld is not None and m.any():
                        voiced = float(np.mean(ld[m] > speech_db - 20))
                        if voiced >= 0.2:
                            detail += f"; {voiced:.0%} of it has sound but no words: possibly a stutter the transcript left out, listen to check"
                    ev.append(dict(type="block", start=a.end, end=b.start, text=f"... ({gap:.1f} s) ...", detail=detail))
    return merge(ev)


def merge(events):
    """Merge overlapping events of the same type (one stutter found by two rules counts once)."""
    out = []
    for e in sorted(events, key=lambda e: (e["type"], e["start"])):
        if out and out[-1]["type"] == e["type"] and e["start"] <= out[-1]["end"] + 0.05:
            out[-1]["end"] = max(out[-1]["end"], e["end"])
            if e["text"] not in out[-1]["text"]:
                out[-1]["text"] += " " + e["text"]
        else:
            out.append(dict(e))
    return sorted(out, key=lambda e: e["start"])


def summarize(words, events, seconds: float):
    n = sum(1 for w in words if norm(w.word))
    counts = {t: sum(e["type"] == t for e in events) for t in TYPES}
    total = sum(counts.values())
    pss = 100.0 * total / n if n else 0.0
    if n == 0:
        level = "no speech detected"
    elif pss < 3:
        level = "mostly fluent"
    elif pss < 8:
        level = "some disfluencies"
    else:
        level = "frequent disfluencies"
    wpm = 60.0 * n / seconds if seconds > 0 else 0.0
    return {"words": n, "events": total, "counts": counts, "percent_disfluent": pss, "level": level, "words_per_minute": wpm}


# ---------------------------------------------------------------- optional trained classifier (SEP-28k)
SEP_CLASSES = ("Prolongation", "Block", "SoundRep", "WordRep", "Interjection")


def mfcc_features(x: np.ndarray, sr: int = SR):
    """Mean and standard deviation of 20 MFCCs plus deltas and simple energy statistics (86 numbers)."""
    import librosa
    if len(x) < sr // 4:
        x = np.pad(x, (0, sr // 4 - len(x)))
    m = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=20)
    d = librosa.feature.delta(m)
    rms = librosa.feature.rms(y=x)[0]
    zcr = librosa.feature.zero_crossing_rate(x)[0]
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1), [rms.mean(), rms.std(), zcr.mean(), zcr.std(),
                                                                         (rms < 0.1 * rms.max()).mean() if rms.max() > 0 else 0, len(x) / sr]])


def load_classifier(path: str = MODEL_PATH):
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


def classify_windows(audio: np.ndarray, clf, window: float = 3.0, hop: float = 1.5, threshold: float = 0.5):
    """Trained-classifier events over sliding 3 s windows (the SEP-28k clip length)."""
    if clf is None or len(audio) == 0:
        return []
    n, h = int(window * SR), int(hop * SR)
    starts = list(range(0, max(1, len(audio) - n + 1), h)) or [0]
    X = np.stack([mfcc_features(audio[s:s + n]) for s in starts])
    model, classes = clf["model"], clf["classes"]
    raw = model.predict_proba(X)
    if isinstance(raw, list):          # one array per class (MultiOutputClassifier)
        P = np.column_stack([r[:, 1] if r.shape[1] > 1 else np.zeros(len(X)) for r in raw])
    else:
        P = raw
    out = []
    for s, p in zip(starts, P):
        for c, pc in zip(classes, p):
            if pc >= threshold:
                out.append(dict(type=c, start=s / SR, end=(s + n) / SR, prob=float(pc)))
    return out


def last_sentence(words, max_words=15):
    """The words of the last sentence (at most max_words): the context for next-word suggestions."""
    start = 0
    for i, w in enumerate(words[:-1]):
        if w.word.strip()[-1:] in ".?!":
            start = i + 1
    return words[start:][-max_words:]


def fluent_text(words):
    """The transcript without fillers and immediate repetitions: a fluent version of what was said."""
    out, prev = [], None
    for w in words:
        t = norm(w.word)
        if not t or t in FILLERS or w.word.strip().endswith("-"):
            continue
        if "-" in t:
            t = t.split("-")[-1]
        t = re.sub(r"(.)\1{2,}", r"\1", t)          # "ssssoup" -> "soup"
        if t == prev:
            continue
        out.append(t)
        prev = t
    s = " ".join(out)
    return s[:1].upper() + s[1:]
