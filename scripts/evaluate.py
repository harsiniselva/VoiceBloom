"""Score VoiceBloom against hand-labelled stutters, for one or more speech models.

  python scripts/evaluate.py --audio M_0061_16y9m-1.wav --labels M_0061_16y9m-1.txt \
      --grid M_0061_16y9m-1.syll.grid --models tiny.en base.en small.en

Prints recall (share of labelled stutters VoiceBloom found) and precision (share of VoiceBloom's flags that
are labelled stutters), overall and by type, and writes the details to results/ (kept out of git).
Transcripts are cached in results/, so re-running with other settings does not transcribe again.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import audio as A  # noqa: E402
from core import detector  # noqa: E402
from core.evaluate import LABEL_TYPES, load_labels, score  # noqa: E402
from core.transcribe import Word, transcribe  # noqa: E402


def words_for(audio_path, x, model, out_dir):
    cache = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(audio_path))[0]}_{model}_words.json")
    if os.path.exists(cache):
        return [Word(**w) for w in json.load(open(cache))]
    print(f"  transcribing with {model} (CPU; a few minutes for long files)...", flush=True)
    _, words = transcribe(x, size=model)
    json.dump([w.__dict__ for w in words], open(cache, "w"), indent=0)
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--grid", default=None, help="optional .syll.grid TextGrid for label end times")
    ap.add_argument("--models", nargs="+", default=["base.en"])
    ap.add_argument("--tolerance", type=float, default=0.3, help="seconds of slack when matching")
    ap.add_argument("--block-gap", type=float, default=0.8)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x = A.load_audio(open(a.audio, "rb").read())
    labels = load_labels(a.labels, a.grid)
    print(f"{os.path.basename(a.audio)}: {A.duration(x):.1f} s, {len(labels)} labelled disfluencies\n")
    table = []
    for model in a.models:
        words = words_for(a.audio, x, model, a.out)
        events = detector.detect(words, x, a.block_gap)
        s = score(events, labels, a.tolerance)
        table.append((model, s))
        print(f"== {model}: recall {s['found']}/{s['labels']} = {s['recall']:.0%}   "
              f"precision {s['correct']}/{s['events']} = {s['precision']:.0%}   "
              f"(found with the right type: {s['found_same_type']}/{s['labels']})")
        for t in LABEL_TYPES:
            p = s["per_label_type"][t]
            if p["total"]:
                print(f"   labelled {t:17s} found {p['found']:3d}/{p['total']:<3d} (right type {p['found_same_type']})")
        for t, d in s["per_detected_type"].items():
            if d["flagged"]:
                print(f"   flagged  {t:17s} correct {d['correct']:3d}/{d['flagged']}")
        print()
        base = os.path.join(a.out, f"{os.path.splitext(os.path.basename(a.audio))[0]}_{model}")
        out = dict(model=model, tolerance=a.tolerance, detected=events, **s)
        json.dump(out, open(base + "_score.json", "w"), indent=1, default=float)
    print("model      recall  precision")
    for model, s in table:
        print(f"{model:10s} {s['recall']:6.0%}  {s['precision']:9.0%}")
    print(f"\ndetails in {a.out}")


if __name__ == "__main__":
    main()
