"""Audio helpers: decode uploads/recordings, plots, playback-speed change."""
from __future__ import annotations

import io

import numpy as np
import soundfile as sf

SR = 16_000


def load_audio(data: bytes) -> np.ndarray:
    """Decode wav/flac/ogg (soundfile) or other formats (librosa/ffmpeg) to mono float32 at 16 kHz."""
    try:
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        import librosa
        x, sr = librosa.load(io.BytesIO(data), sr=None, mono=True)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return np.asarray(x, dtype=np.float32)


def to_wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), sr, format="WAV")
    return buf.getvalue()


def duration(x: np.ndarray, sr: int = SR) -> float:
    return len(x) / sr


def loudness(x: np.ndarray, sr: int = SR, frame: float = 0.05):
    """Times and RMS loudness (dB) per frame, for the visualiser and pause detection."""
    n = max(1, int(frame * sr))
    k = len(x) // n
    if k == 0:
        return np.array([0.0]), np.array([-80.0])
    fr = x[: k * n].reshape(k, n)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    return np.arange(k) * frame, 20 * np.log10(rms)


def change_speed(x: np.ndarray, rate: float) -> np.ndarray:
    """Playback speed without changing pitch (rate 0.5 = half speed)."""
    if abs(rate - 1.0) < 1e-3:
        return x
    import librosa
    return librosa.effects.time_stretch(x, rate=rate).astype(np.float32)


def waveform_figure(x: np.ndarray, sr: int = SR, events=None):
    """Waveform plus loudness, with detected disfluencies shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(x)) / sr
    fig, ax = plt.subplots(2, 1, figsize=(9, 3.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    step = max(1, len(x) // 20000)
    ax[0].plot(t[::step], x[::step], lw=0.6, color="#2f5d8a")
    ax[0].set_ylabel("waveform"); ax[0].set_yticks([])
    lt, ld = loudness(x, sr)
    ax[1].plot(lt, ld, color="#c4682d", lw=1)
    ax[1].set_ylabel("dB"); ax[1].set_xlabel("seconds")
    colors = {"repetition": "#e4572e", "prolongation": "#f3a712", "block": "#6c5b7b", "interjection": "#29a19c"}
    for e in events or []:
        for a in ax:
            a.axvspan(e["start"], max(e["end"], e["start"] + 0.08), color=colors.get(e["type"], "#999"), alpha=0.25)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
