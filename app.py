"""VoiceBloom: speech-fluency practice. Run with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="VoiceBloom", page_icon=":speech_balloon:", layout="wide")

home = st.Page("views/home.py", title="Home", default=True)
help_ = st.Page("views/stutter_help.py", title="Stutter Help", url_path="stutter-help")
therapy = st.Page("views/therapy.py", title="Therapy", url_path="therapy")
st.navigation([home, help_, therapy]).run()
