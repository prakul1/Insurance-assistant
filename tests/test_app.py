"""Drive the Streamlit page like a user, with the LLM and embeddings faked."""
import pathlib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import ingest
import llm
from test_assistant import FakeLLM, fake_embed

APP = str(pathlib.Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DB_DIR", str(tmp_path))  # empty DB: the app must ingest itself
    monkeypatch.setattr(llm, "embed", fake_embed)
    st.cache_resource.clear()  # forget the graph cached by an earlier test
    return AppTest.from_file(APP, default_timeout=30).run()


def ask(app, question):
    app.text_input[0].input(question)
    app.button[0].click().run()  # button[0] is the form's "Ask" button


def test_answer_is_shown_with_sources(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"]))
    ask(app, "How soon must an accident be reported?")
    assert app.success[0].value == "Report within 48 hours [motor_claims.md]."
    assert "motor_claims.md" in app.caption[-1].value


def test_weak_retrieval_shows_review_and_edit_is_used(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["no", "no"]))
    ask(app, "Travel insurance premium?")
    assert "retrieval still weak" in app.warning[0].value
    app.text_area[0].input("Travel insurance is not in these documents.")
    next(b for b in app.button if b.label == "Edit").click().run()
    assert app.success[0].value == "Travel insurance is not in these documents."


def test_reject_gives_idk(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"], support="no"))
    ask(app, "Deadline?")
    next(b for b in app.button if b.label == "Reject").click().run()
    assert app.success[0].value == "I don't know."


def test_question_limit(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"] * 6))
    for _ in range(6):
        ask(app, "Deadline?")
    assert "Demo limit reached" in app.error[0].value


def test_key_is_read_from_streamlit_secrets(app, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app.secrets["OPENAI_API_KEY"] = "sk-test-not-real"
    app.run()
    import os
    assert os.environ["OPENAI_API_KEY"] == "sk-test-not-real"
    monkeypatch.delenv("OPENAI_API_KEY")
