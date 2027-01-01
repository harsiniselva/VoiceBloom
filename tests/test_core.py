"""Logic tests that need no model downloads (models are replaced by small fakes)."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import audio as A  # noqa: E402
from core import detector, reading as R, suggest  # noqa: E402
from core.transcribe import Word, transcribe  # noqa: E402


def speech(words, seconds):
    x = np.zeros(int(seconds * A.SR), np.float32)
    for w in words:
        a, b = int(w.start * A.SR), int(w.end * A.SR)
        x[a:b] = 0.3 * np.sin(np.arange(b - a) * 0.2)
    return x


def test_detector_finds_each_type_and_not_false_alarms():
    ws = [Word("Um,", 0, .3), Word("I", .4, .5), Word("I", .6, .7), Word("want", 1.0, 1.2), Word("to", 1.25, 1.3),
          Word("g-go", 1.4, 1.6), Word("to", 3.0, 3.1), Word("the", 3.2, 3.3), Word("ssstore", 3.4, 4.8), Word("x-ray", 5, 5.3)]
    ev = detector.detect(ws, speech(ws, 6))
    types = [e["type"] for e in ev]
    assert types.count("interjection") == 1 and types.count("block") == 1 and types.count("prolongation") == 1
    assert types.count("repetition") == 2                      # "I I" and "g-go"; "x-ray" is not a stutter
    s = detector.summarize(ws, ev, 6)
    assert s["events"] == 5 and s["words"] == 10
    fluent = [Word(w, i * .4, i * .4 + .3) for i, w in enumerate("I want to go to the store".split())]
    assert detector.detect(fluent, speech(fluent, 3)) == []


def test_pause_with_sound_is_not_a_block():
    ws = [Word("hello", 0, .4), Word("there", 1.6, 2.0)]
    x = speech(ws, 2.2)
    x[int(.4 * A.SR):int(1.6 * A.SR)] = 0.3 * np.sin(np.arange(int(1.2 * A.SR)) * 0.2)   # sound during the gap
    assert not any(e["type"] == "block" for e in detector.detect(ws, x))


def test_fluent_text():
    ws = [Word(w, 0, 0) for w in ["Um,", "I", "I", "I-", "w-want", "to", "go."]]
    assert detector.fluent_text(ws) == "I want to go"


class FakePipe:
    class tokenizer:
        mask_token = "[MASK]"

    def __call__(self, text, top_k=5):
        return [{"token_str": t, "score": s} for t, s in [("##ing", .5), ("tea", .3), (".", .2), ("coffee", .1), ("water", .05)]][:top_k]


def test_suggestions_skip_subwords_and_punctuation():
    out = suggest.next_words("I would like a cup of", 3, FakePipe())
    assert [o["word"] for o in out] == ["tea", "coffee", "water"]
    assert suggest.combinations("I would like", 2, FakePipe())[0]["phrase"] == "tea tea"


def test_schedule_alignment_and_stats():
    pw = R.words_of("The cat sat on the mat today.")
    starts, total = R.schedule(pw, 600)
    assert starts[0] == 0 and total == pytest.approx(sum(len(w) + 1 for w in pw) * 0.1)
    spoken = [Word(w, i, i + .5) for i, w in enumerate(["the", "cat", "on", "the", "mat", "today"])]
    match, missed = R.align(pw, spoken)
    assert missed == {2} and len(match) == 6
    st = R.reading_stats(pw, match, missed, 6.0)
    assert st["words_skipped"] == 1 and st["words_per_minute"] == pytest.approx(60.0)
    assert "<mark" in R.render(pw, current=1)


def test_audio_roundtrip_speed_and_plot():
    x = (0.1 * np.sin(np.arange(A.SR) * 0.05)).astype(np.float32)
    y = A.load_audio(A.to_wav_bytes(x))
    assert len(y) == len(x) and np.allclose(x, y, atol=1e-3)
    assert abs(len(A.change_speed(x, 0.5)) - 2 * len(x)) < A.SR * 0.05
    assert A.waveform_figure(x, events=[{"type": "block", "start": .2, "end": .4}]) is not None


def test_transcribe_uses_word_timestamps():
    class Seg:
        text = " I I want"
        words = [type("W", (), dict(word=" I", start=0.0, end=.2, probability=.9))(),
                 type("W", (), dict(word=" I", start=.3, end=.5, probability=.9))(),
                 type("W", (), dict(word=" want", start=.6, end=.9, probability=.9))()]

    class FakeWhisper:
        def transcribe(self, audio, **kw):
            assert kw["word_timestamps"] and kw["initial_prompt"]
            return [Seg()], None
    text, words = transcribe(np.zeros(16000, np.float32), model=FakeWhisper())
    assert text == "I I want" and [w.word for w in words] == ["I", "I", "want"]


def test_classifier_windows():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.multioutput import MultiOutputClassifier
    rng = np.random.default_rng(0)
    clips = [rng.normal(0, s, 3 * A.SR).astype(np.float32) for s in [0.01, 0.3] * 10]
    X = np.stack([detector.mfcc_features(c) for c in clips])
    Y = np.array([[0, 0, 0, 0, i % 2] for i in range(20)])
    m = MultiOutputClassifier(RandomForestClassifier(n_estimators=10, random_state=0)).fit(X, Y)
    ev = detector.classify_windows(np.concatenate(clips[:4]), {"model": m, "classes": list(detector.SEP_CLASSES)})
    assert all(e["type"] == "Interjection" for e in ev) and len(ev) >= 1


def test_phrase_repetition_and_sentence_pauses():
    said = "you could, you could make a warship. There were many".split()
    times = [(0, .2), (.3, .5), (.6, .8), (.9, 1.1), (1.2, 1.4), (1.5, 1.6), (1.7, 2.2), (3.4, 3.6), (3.7, 3.9), (4.0, 4.3)]
    ws = [Word(w, a, b) for w, (a, b) in zip(said, times)]
    ev = detector.detect(ws, speech(ws, 4.5))
    assert [e["type"] for e in ev] == ["repetition"]          # 1.2 s pause after "warship." is a normal pause
    assert ev[0]["detail"] == "phrase of 2 words repeated"
    ws[7] = Word("There", 5.0, 5.2)                           # a 2.8 s pause after a sentence does count
    ws[8], ws[9] = Word("were", 5.3, 5.5), Word("many", 5.6, 5.9)
    assert "block" in [e["type"] for e in detector.detect(ws, speech(ws, 6))]


def test_long_word_timing_over_silence_is_not_a_prolongation():
    ws = [Word("of", 0, 1.2), Word("course", 1.3, 1.7)]
    x = speech([Word("of", 0, .2), ws[1]], 2)                  # sound only in the first 0.2 s of "of"
    assert not any(e["type"] == "prolongation" for e in detector.detect(ws, x))
    assert any(e["type"] == "prolongation" for e in detector.detect(ws, speech(ws, 2)))


def test_last_sentence_and_numbers():
    ws = [Word(w, 0, 0) for w in "It was long. There were 12 or 15 people".split()]
    assert detector.fluent_text(detector.last_sentence(ws)) == "There were 12 or 15 people"


def test_pause_with_some_sound_is_marked_for_listening():
    ws = [Word("the", 0, .3), Word("playwright", 2.3, 2.8)]
    x = speech(ws + [Word("", 1.0, 1.4)], 3)                  # 0.4 s of untranscribed sound inside a 2 s gap
    blocks = [e for e in detector.detect(ws, x) if e["type"] == "block"]
    assert len(blocks) == 1 and "possibly a stutter" in blocks[0]["detail"]


def _words(text):
    return [Word(t, i * 0.4, i * 0.4 + 0.3) for i, t in enumerate(text.split())]


def test_repetitions_across_dashes_fillers_and_restarts():
    # phrases taken from UCLASS transcripts produced by the app
    def reps(text):
        return [e["detail"] for e in detector.detect(_words(text)) if e["type"] == "repetition"]
    assert reps("which is - which is basically") == ["phrase of 2 words repeated"]
    assert reps("You could, um, you could make a warship.") == ["phrase of 2 words repeated"]
    assert reps("I'm in my - I'm in the sixth form") == ["restarted phrase"]
    assert reps("Oh yeah, yeah, I have to work") == []                    # normal speech
    assert reps("that's two parts as AS and A2") == []                    # "AS" the exam is not "as"


def test_evaluation_scoring(tmp_path):
    from core.evaluate import load_labels, score
    lab = tmp_path / "x.txt"
    lab.write_text("# timestamp\ttext\tdysfluency_types\n1.0\t\"(UM)\"\tinterjection\n"
                   "5.0\t\"+/wich\"\tword_repetition\n9.0\t\"FFFa\"\tsound_repetition\n")
    grid = tmp_path / "x.grid"
    grid.write_text('"ooTextFile"\n1.00000 "(UM)"\n1.30000 "x"\n5.00000 "+/wich"\n5.40000 "x"\n9.00000 "FFFa"\n9.50000 "x"\n')
    labels = load_labels(str(lab), str(grid))
    assert labels[1]["end"] == 5.4
    events = [dict(type="interjection", start=0.9, end=1.2), dict(type="repetition", start=4.8, end=5.9),
              dict(type="block", start=20, end=21)]
    s = score(events, labels)
    assert (s["found"], s["labels"], s["correct"], s["events"]) == (2, 3, 2, 3)
    assert s["per_label_type"]["sound_repetition"]["found"] == 0 and len(s["false_alarms"]) == 1
