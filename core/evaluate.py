"""Score detected disfluencies against hand labels (UCLASS-style label files).

Label file: tab-separated lines  <time in s> <TAB> <syllable text> <TAB> <types, comma-separated>
(lines starting with # are skipped). Types: interjection, word_repetition, sound_repetition, block,
prolongation. A Praat TextGrid of the syllables (.syll.grid) is optional: it gives each label an end time.

A label counts as found when a detected event overlaps it (with a tolerance, default 0.3 s); a detected
event counts as correct when it overlaps any label. One event can cover several labelled syllables
(for example "I'm in my - I'm in" covers four), so recall is counted per label and precision per event.
"""
import re

TYPE_MAP = {"interjection": "interjection", "word_repetition": "repetition", "sound_repetition": "repetition",
            "block": "block", "prolongation": "prolongation"}
LABEL_TYPES = ("interjection", "word_repetition", "sound_repetition", "block", "prolongation")


def load_labels(txt_path, grid_path=None, default_len=0.3):
    ends = {}
    if grid_path:
        text = open(grid_path, encoding="utf-8", errors="replace").read()
        pts = [(float(t), s) for t, s in re.findall(r'^\s*([\d.]+)\s+"(.*)"\s*$', text, re.M)]
        for (t, _), (t2, _) in zip(pts, pts[1:]):
            if t2 > t:
                ends[round(t, 3)] = t2
    labels = []
    for line in open(txt_path, encoding="utf-8", errors="replace"):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 3:
            continue
        t = float(parts[0])
        types = [x.strip() for x in parts[2].split(",") if x.strip()]
        labels.append(dict(start=t, end=ends.get(round(t, 3), t + default_len), text=parts[1], types=types))
    return labels


def _overlap(e, l, tol):
    return e["start"] - tol <= l["end"] and l["start"] <= e["end"] + tol


def score(events, labels, tol=0.3, until=None):
    """Returns a dict with overall and per-type recall, precision and the matches."""
    if until is not None:
        labels = [l for l in labels if l["start"] < until]
        events = [e for e in events if e["start"] < until]
    found = [any(_overlap(e, l, tol) for e in events) for l in labels]
    correct = [any(_overlap(e, l, tol) for l in labels) for e in events]
    same_type = [any(_overlap(e, l, tol) and e["type"] in {TYPE_MAP.get(t) for t in l["types"]} for e in events) for l in labels]
    per_type = {}
    for t in LABEL_TYPES:
        idx = [i for i, l in enumerate(labels) if t in l["types"]]
        per_type[t] = dict(total=len(idx), found=sum(found[i] for i in idx), found_same_type=sum(same_type[i] for i in idx))
    det_type = {}
    for t in ("repetition", "prolongation", "block", "interjection"):
        idx = [i for i, e in enumerate(events) if e["type"] == t]
        det_type[t] = dict(flagged=len(idx), correct=sum(correct[i] for i in idx))
    n_l, n_e = len(labels), len(events)
    return dict(labels=n_l, events=n_e, found=sum(found), correct=sum(correct), found_same_type=sum(same_type),
                recall=sum(found) / n_l if n_l else 0.0, precision=sum(correct) / n_e if n_e else 0.0,
                per_label_type=per_type, per_detected_type=det_type,
                missed=[l for l, f in zip(labels, found) if not f], false_alarms=[e for e, c in zip(events, correct) if not c])
