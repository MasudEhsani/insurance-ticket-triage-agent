# ticket_agent/tools/topic.py
# Tool 2: which topic is the ticket about?
#
# Methods - the AGENT decides which one to use (see agent.py):
#   embedding_topic()  fast (~0.05 s): compare the ticket with a description
#                      of each topic using sentence embeddings (zero-shot)
#   llm_topic()        slow (~seconds): LLM with the prompt in prompts/topic_*.txt,
#                      optionally limited to the top two candidates of a fast method
#   (The trained topic classifier is an extra: extras/ml/topic_model.py.)
#
# Quick test (from the main project folder):
#   python -m ticket_agent.tools.topic

from functools import lru_cache
from typing import Optional

import numpy as np

import config
from config import TOPICS
from ticket_agent.embeddings import embed
from ticket_agent.llm import ask_llm_json

# ---------------------------------------------------------------------------
# Topic descriptions for the embedding method.
# The dataset is IT support, so each description also contains the IT
# situations we map to that insurance topic (documented assumption).
# ---------------------------------------------------------------------------
TOPIC_DESCRIPTIONS = {
    "Policy / Contract": (
        "request to change a contract, policy, plan, subscription or service: upgrade or "
        "downgrade, cancellation, renewal, adding users, changing coverage, account or company "
        "details, returns and exchanges"
    ),
    "Claims / Damage": (
        "reporting damage or loss that needs compensation: data breach, malware or virus "
        "infection, data loss, theft, accident, filing a claim, claim status"
    ),
    "Billing / Payment": (
        "invoice, bill, payment, charge, refund, charged twice, wrong amount, payment "
        "failed, direct debit, credit card, premium, subscription fee, billing error"
    ),
    "Technical / Online Access": (
        "technical problem with software, system, website, app or portal: login problem, "
        "password reset, account access, error message, crash, bug, slow performance, "
        "integration or configuration issue, network or connectivity problem, outage"
    ),
    "Product / Service Information": (
        "request for information about a product or service: how it works, features, "
        "documentation, guidance, best practices, integration options, compatibility, "
        "pricing and availability, nothing is broken"
    ),
    "Other": (
        "marketing, campaigns, partnership, job application, human resources, feedback or a "
        "request unrelated to products, contracts, payments, damage or technical problems"
    ),
}
assert list(TOPIC_DESCRIPTIONS) == TOPICS, "topics in config.py and topic.py must match"

_topic_vectors = None


def _topic_vecs() -> np.ndarray:
    """Embed the topic descriptions once."""
    global _topic_vectors
    if _topic_vectors is None:
        _topic_vectors = embed(list(TOPIC_DESCRIPTIONS.values()))
    return _topic_vectors


def _rank(scores: np.ndarray) -> dict:
    """Turn 5 similarity scores into best topic, runner-up and the gap."""
    order = np.argsort(scores)[::-1]                 # best first
    best, second = int(order[0]), int(order[1])
    return {
        "topic": TOPICS[best],
        "score": round(float(scores[best]), 3),
        "second_topic": TOPICS[second],
        "second_score": round(float(scores[second]), 3),
        "gap": round(float(scores[best] - scores[second]), 3),
        "scores": {t: round(float(s), 3) for t, s in zip(TOPICS, scores)},
    }


# ---------------------------------------------------------------------------
# Method A: embeddings (fast)
# ---------------------------------------------------------------------------
def embedding_topic(text: str) -> dict:
    """Best topic by cosine similarity, plus runner-up and gap (= how sure)."""
    vector = embed([text])[0]
    return _rank(_topic_vecs() @ vector)     # normalised vectors: dot product = cosine


def embedding_topics(texts: list[str]) -> list[dict]:
    """Same as embedding_topic, for many texts at once (faster; used for calibration)."""
    vectors = embed(texts, show_progress=len(texts) > 100)
    return [_rank(scores) for scores in vectors @ _topic_vecs().T]


# ---------------------------------------------------------------------------
# Method B: LLM (slow, understands context)
# ---------------------------------------------------------------------------
def validate_prompt(prompt: str) -> list[str]:
    """Problems that would break the tool. Empty list = usable.
    Used here AND by the prompt optimiser, so an invalid prompt never reaches the agent."""
    problems = []
    if len(prompt.strip()) < 50:
        problems.append("prompt is too short")
    if "json" not in prompt.lower():
        problems.append("does not ask for JSON output")
    if '"topic"' not in prompt:
        problems.append('does not name the "topic" JSON field')
    for topic in TOPICS:
        if topic not in prompt:
            problems.append(f"does not mention the topic {topic}")
    if len(prompt) > 6000:
        problems.append("prompt is too long (> 6000 characters)")
    return problems


@lru_cache(maxsize=None)
def load_prompt(variant: str = None) -> str:
    """The topic prompt: 'base' (core) or 'optimized' (extra), checked before use."""
    variant = variant or config.TOPIC_PROMPT
    path = config.TOPIC_PROMPT_FILES[variant]
    if not path.exists():
        hint = (" - run: python -m extras.prompt_optimization.optimize_topic_prompt"
                if variant == "optimized" else "")
        raise FileNotFoundError(f"Prompt file {path} not found{hint}")
    prompt = path.read_text(encoding="utf-8").strip()
    problems = validate_prompt(prompt)
    if problems:
        raise ValueError(f"Prompt {path} is not usable: {problems}")
    return prompt


def llm_topic(text: str, candidates: Optional[list[str]] = None,
              prompt: Optional[str] = None) -> dict:
    """Ask the LLM. With `candidates`, it must choose only between those.
    `prompt` overrides the configured prompt (used by the prompt optimiser).

    Returns {"ok": False, ...} if the LLM gives no valid topic,
    so the agent can fall back to the first guess.
    """
    message = f"Ticket:\n{text}"
    if candidates:
        message += f"\n\nChoose ONLY between these topics: {candidates}"

    result = ask_llm_json(prompt or load_prompt(), message, num_predict=120,
                          cache=config.LLM_CACHE)
    topic = result.get("topic")
    allowed = candidates or TOPICS
    if topic not in allowed:
        return {"ok": False, "topic": None, "confidence": 0.0,
                "reason": f"invalid LLM answer: {topic!r}"}

    try:
        confidence = min(1.0, max(0.0, float(result.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    return {"ok": True, "topic": topic, "confidence": round(confidence, 2),
            "reason": str(result.get("reason", ""))[:150]}


# ---------------------------------------------------------------------------
# Quick test:  python -m ticket_agent.tools.topic
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    examples = [
        "Subject: Payment taken twice\nMessage: My subscription was charged twice this month, please refund.",
        "Subject: Cannot log in\nMessage: The customer portal shows an error after the last update.",
        "Subject: Laptop damaged\nMessage: Our office laptop was dropped and the screen is broken. We need a repair.",
        "Subject: Upgrade plan\nMessage: We want to move to the premium plan and add 5 users.",
        "Subject: Internship\nMessage: Do you have open internships in your marketing team?",
    ]
    print("Embeddings only (no LLM):")
    for text in examples:
        r = embedding_topic(text)
        print(f"\n{text.splitlines()[0]}")
        print(f"  -> {r['topic']} ({r['score']})  2nd: {r['second_topic']} "
              f"({r['second_score']})  gap={r['gap']}")

    print("\n\nLLM on the first example:")
    print(llm_topic(examples[0]))
