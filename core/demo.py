"""A built-in example for trying the Stutter Help page without a microphone (no speech model needed)."""
import numpy as np

from core.audio import SR
from core.transcribe import Word

SCRIPT = [("Um,", 0.00, 0.35), ("I", 0.55, 0.65), ("I", 0.80, 0.90), ("would", 1.05, 1.30), ("like", 1.35, 1.60),
          ("a", 1.65, 1.72), ("c-cup", 1.80, 2.20), ("of", 2.30, 2.40), ("ssssoup", 3.60, 4.90), ("and", 5.05, 5.25),
          ("some", 5.30, 5.55), ("bread", 5.60, 5.95), ("please.", 6.05, 6.50)]


def demo_clip():
    words = [Word(w, a, b) for w, a, b in SCRIPT]
    x = np.zeros(int(7.0 * SR), np.float32)
    rng = np.random.default_rng(0)
    x += rng.normal(0, 0.002, len(x)).astype(np.float32)          # room noise
    for w in words:
        a, b = int(w.start * SR), int(w.end * SR)
        t = np.arange(b - a) / SR
        env = np.sin(np.pi * np.linspace(0, 1, b - a)) ** 0.5
        x[a:b] += (0.25 * env * (np.sin(2 * np.pi * 140 * t) + 0.5 * np.sin(2 * np.pi * 280 * t))).astype(np.float32)
    return x, words
