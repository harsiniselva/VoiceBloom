"""Download the speech model and BERT once (about 0.6 GB), so the app starts quickly afterwards.

  python scripts/download_models.py            # base.en speech model
  python scripts/download_models.py small.en   # a larger, more accurate speech model
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import suggest, transcribe  # noqa: E402

size = sys.argv[1] if len(sys.argv) > 1 else "base.en"
print(f"downloading the faster-whisper model {size}...")
transcribe.get_model(size)
print(f"downloading {suggest.MODEL}...")
print(suggest.next_words("I would like a cup of", 3))
print("done: models are cached; run  streamlit run app.py")
