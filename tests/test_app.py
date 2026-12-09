"""Drive the Streamlit page like a user, with the LLM and embeddings faked."""
import os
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
    app.chat_input[0].set_value(question).run()


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()


def last_answer(app):
    return app.chat_message[-1].markdown[0].value


def all_text(app):
    return " ".join(m.value for m in app.markdown)


def test_answer_with_steps_and_sources(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"]))
    ask(app, "How soon must an accident be reported?")
    assert last_answer(app) == "Report within 48 hours [motor_claims.md]."
    assert "**check_support**: answer is backed" in all_text(app)  # step trace is kept
    assert app.session_state.visited == ["retrieve", "check_relevance", "generate", "check_support"]


def test_sample_button_asks_that_question(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"]))
    click(app, "How soon must a car accident be reported?")
    assert app.chat_message[0].markdown[0].value == "How soon must a car accident be reported?"
    assert not any(b.label.startswith("When are") for b in app.button)  # samples hidden after use


def test_weak_retrieval_pauses_and_edit_is_used(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["no", "no"]))
    ask(app, "Travel insurance premium?")
    assert "retrieval still weak" in app.warning[0].value
    assert app.chat_input[0].disabled  # no new question until the review is done
    app.text_area[0].input("Travel insurance is not in these documents.")
    click(app, "Edit")
    assert last_answer(app) == "Travel insurance is not in these documents."
    assert "rewrite_query" in app.session_state.visited
    assert app.session_state.visited[-1] == "human_review"


def test_reject_gives_idk(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"], support="no"))
    ask(app, "Deadline?")
    click(app, "Reject")
    assert last_answer(app) == "I don't know."


def test_question_limit(app, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"] * 6))
    for _ in range(6):
        ask(app, "Deadline?")
    assert "Demo limit reached" in app.error[0].value
    assert app.sidebar.metric[0].value == "0"


def test_sidebar_shows_the_three_documents(app):
    labels = [e.label for e in app.sidebar.expander]
    assert labels == ["claim_process.md", "health_policy.md", "motor_claims.md"]


def test_key_is_read_from_streamlit_secrets(app, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app.secrets["OPENAI_API_KEY"] = "sk-test-not-real"
    app.run()
    assert os.environ["OPENAI_API_KEY"] == "sk-test-not-real"
    monkeypatch.delenv("OPENAI_API_KEY")
