import streamlit as st

st.title("VoiceBloom")
st.subheader("See, measure and practise speech fluency")
st.write(
    "VoiceBloom listens to your speech, finds disfluencies (repetitions, prolongations, blocks and filler words), "
    "suggests next words when you get stuck, and guides paced reading practice."
)
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Stutter Help")
    st.write("Record yourself speaking. VoiceBloom transcribes it, marks each disfluency on the timeline and in the "
             "transcript, gives a fluency summary, and suggests next words and phrases with a BERT language model.")
    st.page_link("views/stutter_help.py", label="Open Stutter Help")
with c2:
    st.markdown("#### Therapy")
    st.write("Read a passage aloud while a highlight moves at the pace you choose. Record your reading to see which "
             "words you read or skipped, your reading rate, and a replay that follows your voice, at any playback speed.")
    st.page_link("views/therapy.py", label="Open Therapy")
st.info("VoiceBloom is a practice aid, not a medical device or a clinical assessment. Audio stays on your computer.")
