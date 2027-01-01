"""Train the optional disfluency classifier on SEP-28k (or any corpus in the same format).

SEP-28k (Lea et al., ICASSP 2021) has about 28,000 three-second clips from public podcasts, each labelled
by three annotators for Prolongation, Block, SoundRep, WordRep, Interjection and NoStutteredWords. Apple
publishes the labels and a script that downloads the podcast audio and cuts the clips:
https://github.com/apple/ml-stuttering-events-dataset (check its licence and terms before use).

Input
  --labels  SEP-28k_labels.csv (columns Show, EpId, ClipId, Prolongation, Block, SoundRep, WordRep,
            Interjection, NoStutteredWords, ...)
  --clips   folder with the clips, named <Show>_<EpId>_<ClipId>.wav (the layout the SEP-28k script writes)
A class counts as present when at least --min-votes of the 3 annotators marked it (default 2).

Model: MFCC statistics (core.detector.mfcc_features) and one random forest per class. Clips are split by
podcast show, so no show is in both training and test (clips of one speaker are not independent).
Writes models/stutter_clf.joblib and models/stutter_clf_report.json (per-class F1 on the held-out shows).

  python scripts/train_classifier.py --labels SEP-28k_labels.csv --clips clips/
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.audio import load_audio  # noqa: E402
from core.detector import MODEL_PATH, SEP_CLASSES, mfcc_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="use only this many clips (quick test)")
    ap.add_argument("--test-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.multioutput import MultiOutputClassifier
    import joblib
    df = pd.read_csv(a.labels)
    df.columns = [c.strip() for c in df.columns]
    df["path"] = [os.path.join(a.clips, f"{s}_{e}_{c}.wav") for s, e, c in zip(df.Show, df.EpId, df.ClipId)]
    df = df[df.path.map(os.path.exists)]
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=a.seed)
    if len(df) < 50:
        raise SystemExit(f"only {len(df)} clips found under {a.clips}; check the folder and file names")
    print(f"extracting features from {len(df)} clips...", flush=True)
    X = np.stack([mfcc_features(load_audio(open(p, "rb").read())) for p in df.path])
    Y = (df[list(SEP_CLASSES)].values >= a.min_votes).astype(int)
    shows = df.Show.unique()
    rng = np.random.default_rng(a.seed)
    test_shows = set(rng.choice(shows, max(1, int(round(a.test_share * len(shows)))), replace=False))
    te = df.Show.isin(test_shows).values
    model = MultiOutputClassifier(RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                         n_jobs=-1, random_state=a.seed))
    model.fit(X[~te], Y[~te])
    P = model.predict(X[te])
    report = {"clips_train": int((~te).sum()), "clips_test": int(te.sum()), "test_shows": sorted(map(str, test_shows)),
              "f1": {c: float(f1_score(Y[te][:, i], P[:, i], zero_division=0)) for i, c in enumerate(SEP_CLASSES)},
              "positive_rate_test": {c: float(Y[te][:, i].mean()) for i, c in enumerate(SEP_CLASSES)}}
    print(json.dumps(report, indent=1))
    model.fit(X, Y)                                  # final model on all clips
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "classes": list(SEP_CLASSES)}, MODEL_PATH)
    json.dump(report, open(MODEL_PATH.replace(".joblib", "_report.json"), "w"), indent=1)
    print("wrote", MODEL_PATH)


if __name__ == "__main__":
    main()
