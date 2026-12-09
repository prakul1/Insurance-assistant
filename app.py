"""Streamlit web page for the assistant. Run locally with: streamlit run app.py"""
import os
import uuid

import streamlit as st
from langgraph.types import Command
from streamlit.errors import StreamlitSecretNotFoundError

import assistant
import ingest

MAX_QUESTIONS = 5  # per visitor session, to protect your OpenAI credit on a public link


def use_cloud_secret():
    """On Streamlit Cloud the key lives in the app's Secrets settings, not in .env."""
    try:
        os.environ.setdefault("OPENAI_API_KEY", st.secrets["OPENAI_API_KEY"])
    except (StreamlitSecretNotFoundError, KeyError):
        pass  # running locally: llm.py already loaded the key from .env


@st.cache_resource  # runs once per server process and is shared by all visitors
def load_graph():
    if ingest.get_collection().count() == 0:  # chroma_db is not in git, so build it on first start
        ingest.ingest()
    return assistant.build_graph()


st.title("Insurance Requirement Assistant")
st.caption("Answers only from three fictional documents. Not real insurance advice.")
use_cloud_secret()
graph = load_graph()
session = st.session_state  # survives Streamlit's re-run on every click, one per browser tab
session.setdefault("asked", 0)

with st.form("ask"):
    question = st.text_input("Your question", placeholder="How soon must a car accident be reported?")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    if session.asked >= MAX_QUESTIONS:
        st.error(f"Demo limit reached ({MAX_QUESTIONS} questions). Refresh later or run it locally.")
    else:
        session.asked += 1
        session.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        with st.spinner("Searching the documents..."):
            session.result = graph.invoke({"question": question.strip()}, session.config)


def edit_key():
    return "edit_" + session.config["configurable"]["thread_id"]  # a fresh text box per question


def resume(action):
    """Send the reviewer's decision back into the paused graph.
    Runs as a button callback, after Streamlit has saved the latest text box value."""
    decision = {"action": action, "text": session.get(edit_key(), "")}
    session.result = graph.invoke(Command(resume=decision), session.config)


result = session.get("result")
if result and "__interrupt__" in result:
    payload = result["__interrupt__"][0].value
    st.warning(f"Human review needed: {payload['reason']}")
    st.write(f"**Draft answer:** {payload['draft']}")
    st.write(f"**Sources:** {', '.join(payload['sources'])}")
    st.text_area("Edit the answer (used only if you click Edit)", value=payload["draft"], key=edit_key())
    for column, action in zip(st.columns(3), ["approve", "edit", "reject"]):
        column.button(action.title(), on_click=resume, args=(action,))
elif result:
    st.success(result["answer"])
    st.caption("Retrieved from: " + ", ".join(sorted({c["source"] for c in result["chunks"]})))
