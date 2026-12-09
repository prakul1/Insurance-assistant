"""Run 10 fixed questions and report retrieval hits and correct refusals."""
import logging

import assistant
import ingest

# (question, file that holds the answer; None means the documents do not answer it)
QUESTIONS = [
    ("How soon must a car accident be reported?", "motor_claims.md"),
    ("What is the deductible for a two-wheeler?", "motor_claims.md"),
    ("Is damage while driving drunk covered?", "motor_claims.md"),
    ("When are pre-existing diseases covered?", "health_policy.md"),
    ("What is the room rent limit in the health plan?", "health_policy.md"),
    ("How many days after discharge can I file a reimbursement claim?", "health_policy.md"),
    ("How long do I have to appeal a rejected claim?", "claim_process.md"),
    ("What is the premium for travel insurance to Europe?", None),
    ("Does the health plan cover dental implants?", None),
    ("What is the phone number of the claims helpline?", None),
]


def auto_review(payload):
    """No human in an automatic run: accept the draft, and count that a review was needed."""
    auto_review.count += 1
    return {"action": "approve"}


def main():
    ingest.ingest()
    graph = assistant.build_graph()
    auto_review.count = 0
    hits = refusals = false_refusals = 0
    answerable = sum(1 for _, src in QUESTIONS if src)
    for question, expected in QUESTIONS:
        final = assistant.ask(graph, question, auto_review)
        sources = {c["source"] for c in final["chunks"]}
        refused = assistant.IDK.lower().rstrip(".") in final["answer"].lower()
        if expected:
            hits += expected in sources
            false_refusals += refused
            verdict = f"hit={expected in sources} refused={refused}"
        else:
            refusals += refused
            verdict = f"correct_refusal={refused}"
        print(f"{verdict:<28} | {question}\n{'':<28} | -> {final['answer']}")
    print(f"\nRetrieval hits:     {hits}/{answerable}")
    print(f"Correct refusals:   {refusals}/{len(QUESTIONS) - answerable}")
    print(f"Wrong refusals:     {false_refusals}/{answerable}")
    print(f"Needed human review: {auto_review.count}/{len(QUESTIONS)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # keep evaluation output readable
    main()
