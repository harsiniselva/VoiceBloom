import hashlib
import html

import pandas as pd
import streamlit as st

from views.shared import bert, classifier, run_transcription, settings
from core import audio as A
from core import detector, suggest

COLORS = {"repetition": "#fbd0c3", "prolongation": "#fde6b0", "block": "#ddd3e8", "interjection": "#c8ece9"}

st.title("Stutter Help")
st.caption("Record or upload a short clip (up to a minute works best). Your audio is processed on this computer.")
size, verbatim, gap = settings()

src = st.audio_input("Record yourself speaking")
up = st.file_uploader("...or upload an audio file", type=["wav", "mp3", "m4a", "ogg", "flac"])
data = src.getvalue() if src else (up.getvalue() if up else None)
if not data:
    st.caption("No microphone handy? See what the analysis looks like on a built-in example.")
    if st.button("Show the example"):
        st.session_state["sh_demo"] = True
    if not st.session_state.get("sh_demo"):
        st.stop()
    from core.demo import demo_clip
    x, words = demo_clip()
    key = "demo" + str(gap)
    if st.session_state.get("sh_key") != key:
        st.session_state.update(sh_key=key, sh_audio=x, sh_text=" ".join(w.word for w in words), sh_words=words,
                                sh_events=detector.detect(words, x, gap), sh_clf=[], sh_added=[])
    st.info("Example: a synthetic tone stands in for speech, with a hand-written transcript. Record yourself to analyse real speech.")
else:
    st.session_state["sh_demo"] = False
    key = hashlib.sha1(data).hexdigest() + size + str(verbatim) + str(gap)
if st.session_state.get("sh_key") != key:
    x = A.load_audio(data)
    if A.duration(x) < 0.5:
        st.warning("The recording is shorter than half a second. Record a sentence or two.")
        st.stop()
    with st.spinner("Transcribing and analysing..."):
        text, words = run_transcription(x, size, verbatim)
        events = detector.detect(words, x, gap)
        clf_events = detector.classify_windows(x, classifier())
    st.session_state.update(sh_key=key, sh_audio=x, sh_text=text, sh_words=words, sh_events=events,
                            sh_clf=clf_events, sh_added=[])
x, text, words, events = (st.session_state[k] for k in ("sh_audio", "sh_text", "sh_words", "sh_events"))
summary = detector.summarize(words, events, A.duration(x))

m = st.columns(4)
m[0].metric("Words", summary["words"])
m[1].metric("Disfluencies", summary["events"])
m[2].metric("Disfluent words", f"{summary['percent_disfluent']:.1f}%")
m[3].metric("Speaking rate", f"{summary['words_per_minute']:.0f} wpm")
st.markdown(f"Overall: **{summary['level']}**")

st.pyplot(A.waveform_figure(x, events=events), clear_figure=True)

st.markdown("#### Transcript")
marks, pauses = {}, {}
for e in events:
    if e["type"] == "block":       # a block is silence: show it as a chip before the next word
        nxt = next((i for i, w in enumerate(words) if w.start >= e["end"] - 1e-3), len(words))
        pauses[nxt] = e["end"] - e["start"]
        continue
    for i, w in enumerate(words):
        if w.start < e["end"] - 1e-3 and w.end > e["start"] + 1e-3:
            marks.setdefault(i, e["type"])
parts = []
for i, w in enumerate(words):
    if i in pauses:
        parts.append(f'<span style="background:{COLORS["block"]};border-radius:4px;padding:0 6px;font-size:.9rem">pause {pauses[i]:.1f} s</span>')
    t = html.escape(w.word)
    if i in marks:
        parts.append(f'<span style="background:{COLORS[marks[i]]};border-radius:4px;padding:0 3px" title="{marks[i]}">{t}</span>')
    else:
        parts.append(t)
st.markdown('<div style="font-size:1.25rem;line-height:2">' + (" ".join(parts) or "<i>No speech recognised.</i>") + "</div>",
            unsafe_allow_html=True)
st.markdown(" ".join(f'<span style="background:{c};padding:2px 8px;border-radius:4px;margin-right:6px">{t}</span>'
                     for t, c in COLORS.items()), unsafe_allow_html=True)

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("#### Detected patterns")
    if events:
        st.dataframe(pd.DataFrame([{"Type": e["type"], "Start (s)": round(e["start"], 2), "End (s)": round(e["end"], 2),
                                    "Text": e["text"], "Detail": e["detail"]} for e in events]), hide_index=True, width="stretch")
    else:
        st.success("No disfluencies detected.")
    clf_events = st.session_state.get("sh_clf") or []
    if clf_events:
        st.markdown("##### Trained classifier (SEP-28k)")
        st.dataframe(pd.DataFrame(clf_events), hide_index=True, width="stretch")
    elif classifier() is None:
        st.caption("Optional: train the SEP-28k classifier (scripts/train_classifier.py) to add a second, learned detector.")
with c2:
    st.markdown("#### By type")
    st.bar_chart(pd.Series(summary["counts"]), horizontal=True)

st.divider()
st.markdown("#### Next-word guidance")
st.caption("Suggestions continue the last sentence you said. Tap one to add it; tap it again to remove it. You can also edit the sentence.")
base = detector.fluent_text(detector.last_sentence(words)) or text
added = st.session_state.setdefault("sh_added", [])
sentence = st.text_input("Your sentence", value=" ".join([base] + added).strip())
try:
    pipe = bert()
    nxt = suggest.next_words(sentence, 5, pipe)
    combos = suggest.combinations(sentence, 3, pipe)
except Exception as e:
    st.error(f"Could not load BERT: {e}")
    st.stop()


def toggle(w):
    if added and added[-1] == w:
        added.pop()
    else:
        added.append(w)


cols = st.columns(max(1, len(nxt)))
for c, s in zip(cols, nxt):
    c.button(f"{s['word']}  ({s['score']:.0%})", key=f"w_{s['word']}", on_click=toggle, args=(s["word"],), width="stretch")
st.markdown("Word combinations")
cols = st.columns(max(1, len(combos)))
for c, s in zip(cols, combos):
    c.button(s["phrase"], key=f"p_{s['phrase']}", on_click=toggle, args=(s["phrase"],), width="stretch")
if added:
    st.button("Clear added words", on_click=added.clear)
