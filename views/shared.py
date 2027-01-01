"""Model loading shared by the pages (loaded once per server, cached by Streamlit)."""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import detector, suggest, transcribe  # noqa: E402


@st.cache_resource(show_spinner="Loading the speech model (first time: downloads about 150 MB)...")
def whisper(size):
    return transcribe.get_model(size)


@st.cache_resource(show_spinner="Loading BERT (first time: downloads about 440 MB)...")
def bert():
    return suggest.get_pipe()


@st.cache_resource
def classifier():
    return detector.load_classifier()


def settings():
    with st.sidebar:
        st.header("Settings")
        size = st.selectbox("Speech model", ["tiny.en", "base.en", "small.en"], index=1,
                            help="tiny is fastest; small is most accurate. All run on a CPU.")
        verbatim = st.toggle("Verbatim mode", value=True,
                             help="Asks the speech model to keep 'um', repeated words and cut-off words, which the detector needs.")
        gap = st.slider("Pause counted as a block (seconds)", 0.5, 2.0, 0.8, 0.1)
    return size, verbatim, gap


def run_transcription(audio, size, verbatim):
    try:
        return transcribe.transcribe(audio, verbatim=verbatim, model=whisper(size))
    except Exception as e:  # model download or decoding problems
        st.error(f"Speech recognition failed: {e}. Check your internet connection for the first model download.")
        st.stop()
