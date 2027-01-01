import glob
import hashlib
import os
import time

import streamlit as st

from views.shared import run_transcription, settings
from core import audio as A
from core import detector, reading as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
st.title("Therapy")
st.caption("Paced reading: read along with a moving highlight, then record your reading and review it.")
size, verbatim, gap = settings()

passages = {os.path.splitext(os.path.basename(p))[0].replace("_", " ").title(): open(p, encoding="utf-8").read().strip()
            for p in sorted(glob.glob(os.path.join(ROOT, "data", "passages", "*.txt")))}
choice = st.selectbox("Passage", list(passages) + ["Write my own"])
passage = st.text_area("Text", value=passages.get(choice, ""), height=120) if choice == "Write my own" else passages[choice]
pw = R.words_of(passage)
if not pw:
    st.info("Write or choose a passage to start.")
    st.stop()

st.markdown("#### 1. Paced reading")
cpm = st.slider("Highlight speed (characters per minute)", 300, 1200, 600, 50,
                help="About 750 characters per minute is a typical conversational pace; start slower.")
starts, total = R.schedule(pw, cpm)
st.caption(f"{len(pw)} words; about {total:.0f} seconds at this speed. Press any other control to stop.")
area, clock = st.empty(), st.empty()
area.markdown(R.render(pw), unsafe_allow_html=True)
if st.button("Start paced reading", type="primary"):
    t0 = time.time()
    i = 0
    while i < len(pw):
        el = time.time() - t0
        while i + 1 < len(pw) and starts[i + 1] <= el:
            i += 1
        area.markdown(R.render(pw, current=i, done=set(range(i))), unsafe_allow_html=True)
        clock.markdown(f"**{el:.1f} s** / {total:.0f} s")
        if el >= total:
            break
        time.sleep(0.05)
    area.markdown(R.render(pw, done=set(range(len(pw)))), unsafe_allow_html=True)
    clock.success(f"Finished in {time.time() - t0:.1f} s.")

st.markdown("#### 2. Record your reading")
rec = st.audio_input("Record yourself reading the passage")
if not rec:
    st.stop()
data = rec.getvalue()
x = A.load_audio(data)
secs = A.duration(x)
st.metric("Recording length", f"{int(secs // 60)}:{secs % 60:04.1f}")

key = hashlib.sha1(data).hexdigest() + passage + size
if st.session_state.get("th_key") != key:
    with st.spinner("Following your reading..."):
        text, words = run_transcription(x, size, verbatim)
    st.session_state.update(th_key=key, th_words=words)
words = st.session_state["th_words"]
match, missed = R.align(pw, words)
stats = R.reading_stats(pw, match, missed, secs)
events = detector.detect(words, x, gap)
summ = detector.summarize(words, events, secs)

m = st.columns(5)
m[0].metric("Words read", f"{stats['words_matched']} / {stats['passage_words']}")
m[1].metric("Skipped", stats["words_skipped"])
m[2].metric("Accuracy", f"{stats['accuracy']:.0%}")
m[3].metric("Reading rate", f"{stats['words_per_minute']:.0f} wpm")
m[4].metric("Disfluencies", summ["events"])
st.markdown(R.render(pw, done=set(match), missed=missed), unsafe_allow_html=True)
st.caption("Grey: read. Wavy underline: skipped.")

st.markdown("#### 3. Replay with speech-follow highlight")
rate = st.select_slider("Playback speed", options=[0.5, 0.75, 1.0, 1.25, 1.5], value=1.0)
st.audio(A.to_wav_bytes(A.change_speed(x, rate)), format="audio/wav")
st.caption("Press play on the audio, then start the highlight replay at the same moment.")
replay, rclock = st.empty(), st.empty()
if st.button("Start highlight replay"):
    order = sorted(match.items(), key=lambda kv: kv[1].start)
    t0 = time.time()
    for idx, w in order:
        target = w.start / rate
        while time.time() - t0 < target:
            time.sleep(0.02)
        replay.markdown(R.render(pw, current=idx, done={i for i, ww in match.items() if ww.start < w.start}, missed=missed),
                        unsafe_allow_html=True)
        rclock.markdown(f"**{time.time() - t0:.1f} s**")
    replay.markdown(R.render(pw, done=set(match), missed=missed), unsafe_allow_html=True)
