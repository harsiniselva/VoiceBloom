"""The Streamlit pages start and render without audio (no model is loaded until audio is given)."""
import os
import sys

from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_home():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "VoiceBloom"
    # Branding regression: verify every named location on the home page.
    body = [element.value for element in at.markdown]
    assert any(text.startswith("VoiceBloom listens to your speech,") for text in body)
    assert any(text.startswith("Record yourself speaking. VoiceBloom transcribes it,") for text in body)
    assert any(element.value.startswith("VoiceBloom is a practice aid,") for element in at.info)


def test_stutter_help_waits_for_audio():
    at = AppTest.from_file(os.path.join(ROOT, "views", "stutter_help.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Stutter Help"


def test_therapy_passage_and_controls():
    at = AppTest.from_file(os.path.join(ROOT, "views", "therapy.py"), default_timeout=60).run()
    assert not at.exception
    assert at.selectbox[0].options[-1] == "Write my own"     # first selectbox: passage (sidebar ones come later)
    assert at.slider and any(b.label == "Start paced reading" for b in at.button)


def test_stutter_help_example_end_to_end(monkeypatch):
    """Runs the full page on the built-in example with a fake BERT: metrics, plot, table and suggestion buttons."""
    import views.shared as shared
    from tests.test_core import FakePipe
    monkeypatch.setattr(shared, "bert", lambda: FakePipe())
    at = AppTest.from_file(os.path.join(ROOT, "views", "stutter_help.py"), default_timeout=60).run()
    next(b for b in at.button if b.label == "Show the example").click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Disfluencies" in labels
    assert int(next(m for m in at.metric if m.label == "Disfluencies").value) >= 4
    tea = next(b for b in at.button if b.label.startswith("tea"))
    tea.click().run()
    assert at.text_input[0].value.endswith("tea")
    next(b for b in at.button if b.label.startswith("tea")).click().run()     # tap again removes it
    assert not at.text_input[0].value.endswith("tea")
