# VoiceBloom

VoiceBloom is a speech-fluency practice app built in Python with Streamlit. It transcribes your speech,
marks disfluencies such as repetitions, blocks and filler words, suggests the next word when you get stuck,
and guides paced reading practice. It runs on a normal laptop CPU, and audio never leaves your computer.

## Features

### Stutter Help
- Record in the browser or upload an audio file (wav, mp3, m4a, ogg, flac).
- Word-level transcription with faster-whisper, using a verbatim prompt so fillers, repeated words and
  cut-off words are kept where possible.
- Waveform and loudness plot with each detected disfluency shaded by type, and a colour-coded transcript.
- Rule-based disfluency detection on word timings and loudness:
  - interjections: um, uh, er
  - repetitions: words ("I I I"), phrases ("you could, you could"), restarts ("I'm in my - I'm in the")
    and sounds ("g-go", "b-b-ball")
  - prolongations: words held much longer than their length predicts, with sound throughout
  - blocks: silent pauses inside a phrase; pauses at commas and sentence ends must be longer, since
    shorter ones are normal breathing pauses. Pauses that contain sound but no transcribed words are
    marked for listening, as they are often stutters the transcript left out.
- Optional second detector: an MFCC classifier trained on SEP-28k (see below).
- Summary: word count, disfluencies, percentage of disfluent words, speaking rate.
- Next-word guidance with BERT (bert-base-uncased): single words and two-word phrases that continue the
  last sentence. Click a suggestion to add it, click it again to remove it.
- A built-in example for trying the page without a microphone.

### Therapy
- Paced reading: a highlight moves through the passage at a chosen speed (characters per minute), with a timer.
- Built-in passages, or paste your own text.
- Record your reading to see words read and skipped, accuracy, reading rate and disfluencies.
- Replay with a highlight that follows the words at the times you said them.
- Playback from 0.5x to 1.5x without changing pitch.

VoiceBloom is a practice tool. It is not a medical device and does not replace a clinical assessment by a
speech-language therapist.

## Results

The detector was evaluated on two recordings from UCLASS (University College London Archive of Stuttered
Speech), speakers M_0030 and M_0061, against 251 hand-labelled disfluencies, using `scripts/evaluate.py`
with a 0.3 s matching tolerance.

| Speech model | Precision | Recall |
|---|---|---|
| tiny.en  | 91% (30/33) | 27% (69/251) |
| base.en  | 94% (29/31) | 28% (70/251) |
| small.en | 95% (21/22) | 22% (54/251) |

Per recording:

| Speech model | M_0061 precision / recall | M_0030 precision / recall |
|---|---|---|
| tiny.en  | 79% / 24% | 100% / 29% |
| base.en  | 88% / 41% | 100% / 22% |
| small.en | 91% / 32% | 100% / 17% |

What the numbers show:
- Flags are almost always real disfluencies (88 to 100% precision).
- Most disfluencies are still missed. Speech recognisers write fluent text, so sound repetitions
  ("f-f-five") and blocks rarely reach the transcript: base.en found 8 of 26 sound repetitions and 4 of 15
  blocks on M_0061, against 16 of 25 word repetitions.
- base.en gives the best balance and is the default. small.en "cleans up" speech the most and misses more.
- Precision counts a flag as correct when it overlaps any labelled disfluency; recall is counted per
  labelled syllable, and one flag can cover several of them. Two speakers is a small sample.

The planned next step is to add an acoustic classifier for the sound-level disfluencies the transcript misses.

## Getting started

Python 3.10, 3.11 or 3.12 is recommended. No GPU is needed.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py  # optional: downloads the models now (about 0.6 GB, once)
streamlit run app.py
```

The app opens at http://localhost:8501. The browser asks for microphone access the first time you record.
Models are stored in the Hugging Face cache (on Windows, `%USERPROFILE%\.cache\huggingface\hub`); set
`HF_HOME` to keep them somewhere else.

The sidebar sets the speech model (tiny.en is fastest, small.en the most accurate transcript), verbatim
mode, and the minimum pause length for a block.

## Tests

```bash
pytest -q
```

The tests use small stand-ins for the speech model and BERT, so they run without downloading anything.

## Evaluating on labelled recordings

Put a recording and its label files in a `labels/` folder in the project (the folder is ignored by git):

```
labels/
    M_0061_16y9m-1.wav
    M_0061_16y9m-1.txt          one line per disfluent syllable: time, syllable, type(s)
    M_0061_16y9m-1.syll.grid    optional Praat TextGrid with syllable boundaries
```

Then run:

```bash
python scripts/evaluate.py --audio labels/M_0061_16y9m-1.wav --labels labels/M_0061_16y9m-1.txt --grid labels/M_0061_16y9m-1.syll.grid --models tiny.en base.en small.en
```

The script prints precision and recall for each model, overall and by disfluency type, and writes the
details and cached transcripts to `results/`. UCLASS audio and labels are not included in this repository;
they are available from the UCLASS website under its own terms.

## Training the optional classifier

1. Download the SEP-28k labels and clips with the scripts at
   https://github.com/apple/ml-stuttering-events-dataset (check the dataset's terms first).
2. Train:
   ```bash
   python scripts/train_classifier.py --labels SEP-28k_labels.csv --clips clips/
   ```
   This saves `models/stutter_clf.joblib` and an F1 report on podcast shows held out from training.
   The app uses the model from its next start. Add `--limit 2000` for a quick trial run.

## Project structure

```
app.py                  entry point and page navigation
views/                  Home, Stutter Help and Therapy pages, shared model loading
core/audio.py           audio loading, loudness, waveform plot, speed change
core/transcribe.py      faster-whisper transcription with word timestamps
core/detector.py        rule-based detector, summary, classifier features
core/suggest.py         BERT next-word and phrase suggestions
core/reading.py         paced-reading schedule, highlighting, reading alignment
core/evaluate.py        scoring against labelled disfluencies
core/demo.py            built-in example
scripts/                model download, classifier training, evaluation
data/passages/          reading passages (add your own .txt files)
tests/                  unit tests and page tests
```

## Tech stack

Python, Streamlit, faster-whisper (Whisper), Hugging Face Transformers (BERT), librosa, NumPy, pandas,
matplotlib, scikit-learn, pytest.

## Author

Harsini S - [GitHub](https://github.com/harsiniselva)

## License

MIT. Whisper models are MIT-licensed and bert-base-uncased is Apache 2.0.
