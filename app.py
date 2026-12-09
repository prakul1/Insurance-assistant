"""Interactive Streamlit page for the assistant. Run locally with: streamlit run app.py"""
import os
import uuid

import streamlit as st
from langgraph.types import Command
from streamlit.errors import StreamlitSecretNotFoundError

import assistant
import ingest

MAX_QUESTIONS = 5  # per visitor session, to protect your OpenAI credit on a public link
SAMPLES = ["How soon must a car accident be reported?",
           "When are pre-existing diseases covered?",
           "What is the premium for travel insurance?"]  # not in the documents: shows human review
EDGES = [("retrieve", "check_relevance"), ("check_relevance", "generate"),
         ("check_relevance", "rewrite_query"), ("check_relevance", "human_review"),
         ("rewrite_query", "retrieve"), ("generate", "check_support"),
         ("check_support", "human_review")]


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


def describe(node, update):
    """One readable line per graph step, shown live while the graph runs."""
    if node == "retrieve":
        sources = ", ".join(sorted({c["source"] for c in update["chunks"]}))
        return f"🔎 **retrieve**: {len(update['chunks'])} chunks from {sources}"
    if node == "check_relevance":
        return f"{'✅' if update['relevant'] else '⚠️'} **check_relevance**: " + (
            "chunks are relevant" if update["relevant"] else "chunks look weak")
    if node == "rewrite_query":
        return f"✏️ **rewrite_query**: new search query \"{update['query']}\""
    if node == "generate":
        return "📝 **generate**: drafted an answer from the chunks"
    if node == "check_support":
        return f"{'✅' if update['supported'] else '⚠️'} **check_support**: " + (
            "answer is backed by the chunks" if update["supported"] else "answer not fully backed")
    return "🧑 **human_review**: reviewer's decision applied"


def flow_chart(visited):
    """Graphviz picture of the graph. Steps the last question went through are blue."""
    dot = ['digraph { node [shape=box style="rounded,filled" fontname=Helvetica]']
    for node in ["retrieve", "check_relevance", "rewrite_query", "generate", "check_support", "human_review"]:
        dot.append(f'{node} [fillcolor="{"#a5d8ff" if node in visited else "#f1f3f5"}"]')
    dot += [f"{a} -> {b}" for a, b in EDGES]
    return "\n".join(dot) + "\n}"


def run_graph(graph_input):
    """Stream the graph one step at a time, writing each step on the page as it happens."""
    steps = []
    with st.status("Running the graph...", expanded=True) as status:
        for update in graph.stream(graph_input, session.config, stream_mode="updates"):
            for node, data in update.items():
                if node != "__interrupt__":  # the pause itself is shown by show_review()
                    steps.append(describe(node, data))
                    session.visited.append(node)
                    status.write(steps[-1])
        status.update(label="Done", state="complete", expanded=False)
    return graph.get_state(session.config), steps  # the saved state tells us if it paused


def finish(snapshot, steps):
    if snapshot.interrupts:  # paused inside human_review: keep the payload for the buttons
        session.review = {"payload": snapshot.interrupts[0].value, "steps": steps}
    else:
        session.review = None
        session.messages.append({"role": "assistant", "content": snapshot.values["answer"],
                                 "steps": steps, "chunks": snapshot.values["chunks"]})


def show_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander("How I got this answer"):
                for step in msg["steps"]:
                    st.markdown(step)
                st.divider()
                for chunk in msg["chunks"]:
                    st.markdown(f"**[{chunk['source']}]** {chunk['text']}")


def show_review(review):
    payload, thread = review["payload"], session.config["configurable"]["thread_id"]
    with st.chat_message("assistant"):
        st.warning(f"Paused for human review: {payload['reason']}")
        st.markdown(f"**Draft:** {payload['draft']}  \n**Sources:** {', '.join(payload['sources'])}")
        st.text_area("Edit the answer (used only if you click Edit)", payload["draft"], key=f"draft_{thread}")
        for column, action in zip(st.columns(3), ["approve", "edit", "reject"]):
            if column.button(action.title(), key=f"{action}_{thread}"):
                decision = {"action": action, "text": session[f"draft_{thread}"]}
                snapshot, steps = run_graph(Command(resume=decision))  # resume the paused graph
                finish(snapshot, review["steps"] + steps)
                st.rerun()


st.set_page_config(page_title="Insurance Requirement Assistant", page_icon="🛡️")
use_cloud_secret()
graph = load_graph()
session = st.session_state  # survives Streamlit's re-run on every click, one per browser tab
for key, default in [("messages", []), ("review", None), ("visited", [])]:
    session.setdefault(key, default)
asked = sum(m["role"] == "user" for m in session.messages)

with st.sidebar:
    st.header("How it works")
    st.graphviz_chart(flow_chart(session.visited))
    st.caption("Blue = the path your last question took.")
    st.metric("Questions left", MAX_QUESTIONS - asked)
    st.subheader("Documents it knows")
    for path in sorted(ingest.DOCS_DIR.glob("*.md")):
        with st.expander(path.name):
            st.markdown(path.read_text())

st.title("🛡️ Insurance Requirement Assistant")
st.caption("Answers only from three fictional documents, with sources. Not real insurance advice.")
picked = None
if not session.messages and not session.review:
    st.markdown("**Try a question:**")
    for sample in SAMPLES:
        if st.button(sample):
            picked = sample

for msg in session.messages:
    show_message(msg)
if session.review:
    show_review(session.review)

question = st.chat_input("Ask about motor or health insurance rules", disabled=bool(session.review))
question = question or picked
if question and asked >= MAX_QUESTIONS:
    st.error(f"Demo limit reached ({MAX_QUESTIONS} questions). Refresh later or run it locally.")
elif question:
    session.messages.append({"role": "user", "content": question})
    show_message(session.messages[-1])
    session.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    session.visited = []
    with st.chat_message("assistant"):
        snapshot, steps = run_graph({"question": question})
    finish(snapshot, steps)
    st.rerun()  # redraw the whole page so the history, sidebar and buttons are up to date
