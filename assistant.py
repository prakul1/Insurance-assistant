"""LangGraph flow: retrieve -> check relevance -> (rewrite once) -> answer
-> check support -> (human review if weak or unsupported)."""
import logging
import sys
import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import ingest
import llm

TOP_K = 3
IDK = "I don't know."
log = logging.getLogger("assistant")


class State(TypedDict, total=False):
    question: str     # what the user asked
    query: str        # text we search with (may be rewritten)
    chunks: list      # [{"text": ..., "source": ...}]
    relevant: bool
    rewritten: bool
    answer: str
    supported: bool


def format_chunks(chunks):
    return "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)


def retrieve(state):
    query = state.get("query") or state["question"]
    result = ingest.get_collection().query(query_embeddings=llm.embed([query]), n_results=TOP_K)
    chunks = [{"text": text, "source": meta["source"]}
              for text, meta in zip(result["documents"][0], result["metadatas"][0])]
    log.info("retrieve: query=%r sources=%s", query, [c["source"] for c in chunks])
    return {"query": query, "chunks": chunks}


def check_relevance(state):
    prompt = (f"Question: {state['question']}\n\nChunks:\n{format_chunks(state['chunks'])}\n\n"
              "Do these chunks contain the information needed to answer the question? "
              "Reply only yes or no.")
    relevant = llm.ask_llm(prompt).lower().startswith("yes")
    log.info("check_relevance: relevant=%s", relevant)
    return {"relevant": relevant}


def rewrite_query(state):
    prompt = ("Rewrite this question as a short search query for insurance policy documents. "
              f"Reply with the query only.\nQuestion: {state['question']}")
    query = llm.ask_llm(prompt)
    log.info("rewrite_query: %r", query)
    return {"query": query, "rewritten": True}


def generate(state):
    prompt = ("Answer the question using ONLY the chunks below. After each fact, cite its "
              "source file in square brackets, e.g. [motor_claims.md]. If the chunks do not "
              f"contain the answer, reply exactly: {IDK}\n\n"
              f"Chunks:\n{format_chunks(state['chunks'])}\n\nQuestion: {state['question']}")
    answer = llm.ask_llm(prompt)
    log.info("generate: %r", answer)
    return {"answer": answer}


def check_support(state):
    if state["answer"] == IDK:  # a refusal makes no claims, so nothing to verify
        return {"supported": True}
    prompt = (f"Chunks:\n{format_chunks(state['chunks'])}\n\nAnswer: {state['answer']}\n\n"
              "Is every fact in the answer stated in the chunks? Reply only yes or no.")
    supported = llm.ask_llm(prompt).lower().startswith("yes")
    log.info("check_support: supported=%s", supported)
    return {"supported": supported}


def human_review(state):
    weak = not state["relevant"]
    draft = IDK if weak else state["answer"]
    # interrupt() pauses the graph and saves state in the checkpointer.
    # When resumed, this node runs again from the top and interrupt() returns the decision.
    decision = interrupt({
        "question": state["question"], "draft": draft,
        "reason": "retrieval still weak after rewrite" if weak else "answer not supported by chunks",
        "sources": sorted({c["source"] for c in state["chunks"]})})
    action = decision.get("action")
    answer = {"approve": draft, "edit": decision.get("text", "")}.get(action, IDK)
    log.info("human_review: action=%s", action)
    return {"answer": answer}


def after_relevance(state):
    if state["relevant"]:
        return "generate"
    return "human_review" if state.get("rewritten") else "rewrite_query"


def after_support(state):
    return END if state["supported"] else "human_review"


def build_graph():
    g = StateGraph(State)
    for node in (retrieve, check_relevance, rewrite_query, generate, check_support, human_review):
        g.add_node(node.__name__, node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "check_relevance")
    g.add_conditional_edges("check_relevance", after_relevance,
                            ["generate", "rewrite_query", "human_review"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "check_support")
    g.add_conditional_edges("check_support", after_support, [END, "human_review"])
    g.add_edge("human_review", END)
    return g.compile(checkpointer=InMemorySaver())  # interrupt() needs a checkpointer


def ask(graph, question, review_fn):
    """Run one question; if the graph pauses for review, call review_fn and resume."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"question": question}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=review_fn(payload)), config)
    return result


def cli_review(payload):
    print(f"\n--- HUMAN REVIEW ({payload['reason']}) ---")
    print(f"Question: {payload['question']}\nDraft: {payload['draft']}\nSources: {payload['sources']}")
    action = input("approve / edit / reject? ").strip().lower()
    text = input("Your answer: ") if action == "edit" else ""
    return {"action": action, "text": text}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    graph = build_graph()
    question = " ".join(sys.argv[1:]) or input("Question: ")
    final = ask(graph, question, cli_review)
    print(f"\nAnswer: {final['answer']}")
    print(f"Retrieved from: {sorted({c['source'] for c in final['chunks']})}")
