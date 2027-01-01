"""Speech to text with word timestamps (faster-whisper, runs on CPU).

Whisper tends to "clean up" disfluent speech (dropping "um" and repeated words). A short initial prompt
written in disfluent style nudges it towards verbatim transcripts, which the detector needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VERBATIM_PROMPT = "Um, so, I- I- I was, uh, like, g-going to the, the store. Hmm."


@dataclass
class Word:
    word: str
    start: float
    end: float
    prob: float = 1.0


_model = None


def get_model(size: str = "base.en"):
    """Load once. Sizes: tiny.en (fastest), base.en (default), small.en (most accurate on CPU)."""
    global _model
    if _model is None or getattr(_model, "_size", None) != size:
        from faster_whisper import WhisperModel
        _model = WhisperModel(size, device="cpu", compute_type="int8")
        _model._size = size
    return _model


def transcribe(audio: np.ndarray, size: str = "base.en", verbatim: bool = True, model=None):
    """Returns (text, [Word]). `model` can be injected (tests)."""
    m = model or get_model(size)
    segments, _ = m.transcribe(audio, language="en", word_timestamps=True, vad_filter=False, beam_size=5,
                               initial_prompt=VERBATIM_PROMPT if verbatim else None, condition_on_previous_text=False)
    words, texts = [], []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in seg.words or []:
            words.append(Word(w.word.strip(), float(w.start), float(w.end), float(getattr(w, "probability", 1.0))))
    return " ".join(texts).strip(), words
