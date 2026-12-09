"""Tests run with no network and no API key: llm.embed and llm.ask_llm are faked."""
import hashlib

import pytest

import assistant
import ingest
import llm


def fake_embed(texts):
    """Deterministic bag-of-words vector: each word adds 1 to one of 64 slots."""
    vectors = []
    for text in texts:
        vec = [0.0] * 64
        for word in text.lower().split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        vectors.append(vec)
    return vectors


class FakeLLM:
    """Replies by matching a phrase in the prompt; records every prompt it saw."""
    def __init__(self, relevance, support="yes", answer="Report within 48 hours [motor_claims.md]."):
        self.relevance = list(relevance)  # one reply per relevance check
        self.support, self.answer, self.prompts = support, answer, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if "Do these chunks contain" in prompt:
            return self.relevance.pop(0)
        if "Is every fact" in prompt:
            return self.support
        if "Rewrite this question" in prompt:
            return "accident reporting deadline"
        return self.answer


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "DB_DIR", str(tmp_path))
    monkeypatch.setattr(llm, "embed", fake_embed)
    ingest.ingest()
    return assistant.build_graph()


def fail_review(payload):
    raise AssertionError("human review should not be needed")


def test_chunks_overlap_and_cover_all_words():
    words = [f"w{i}" for i in range(130)]
    chunks = ingest.chunk_text(" ".join(words), size=60, overlap=15)
    assert len(chunks) == 3
    assert chunks[0].split()[-15:] == chunks[1].split()[:15]  # shared overlap
    assert chunks[-1].split()[-1] == "w129"                    # nothing lost at the end


def test_ingest_stores_source_names(graph):
    sources = {m["source"] for m in ingest.get_collection().get()["metadatas"]}
    assert sources == {"motor_claims.md", "health_policy.md", "claim_process.md"}


def test_relevant_and_supported_answers_directly(graph, monkeypatch):
    fake = FakeLLM(relevance=["yes"])
    monkeypatch.setattr(llm, "ask_llm", fake)
    final = assistant.ask(graph, "How soon must an accident be reported?", fail_review)
    assert final["answer"] == "Report within 48 hours [motor_claims.md]."
    assert not any("Rewrite" in p for p in fake.prompts)


def test_weak_retrieval_rewrites_once_then_reject_gives_idk(graph, monkeypatch):
    fake = FakeLLM(relevance=["no", "no"])
    monkeypatch.setattr(llm, "ask_llm", fake)
    seen = []
    final = assistant.ask(graph, "Travel insurance premium?",
                          lambda p: seen.append(p) or {"action": "reject"})
    assert sum("Rewrite" in p for p in fake.prompts) == 1  # rewritten exactly once
    assert seen[0]["reason"] == "retrieval still weak after rewrite"
    assert final["answer"] == assistant.IDK


def test_rewrite_can_rescue_a_weak_query(graph, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["no", "yes"]))
    final = assistant.ask(graph, "crash deadline?", fail_review)
    assert final["query"] == "accident reporting deadline"
    assert "48 hours" in final["answer"]


def test_unsupported_answer_goes_to_human_who_edits(graph, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"], support="no"))
    final = assistant.ask(graph, "Deadline?", lambda p: {"action": "edit", "text": "48 hours."})
    assert final["answer"] == "48 hours."


def test_unsupported_answer_approved_keeps_draft(graph, monkeypatch):
    monkeypatch.setattr(llm, "ask_llm", FakeLLM(relevance=["yes"], support="no"))
    final = assistant.ask(graph, "Deadline?", lambda p: {"action": "approve"})
    assert final["answer"] == "Report within 48 hours [motor_claims.md]."


def test_idk_answer_skips_support_check(graph, monkeypatch):
    fake = FakeLLM(relevance=["yes"], answer=assistant.IDK)
    monkeypatch.setattr(llm, "ask_llm", fake)
    final = assistant.ask(graph, "Dental cover?", fail_review)
    assert final["answer"] == assistant.IDK
    assert not any("Is every fact" in p for p in fake.prompts)
