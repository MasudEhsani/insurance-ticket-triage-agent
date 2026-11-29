# ticket_agent/tools/missing_info.py
# Tool 1: does the ticket contain enough information to act on?
#
# Two layers:
#   1) rule:  very short tickets (e.g. "Facing problems") -> incomplete, no LLM call
#   2) LLM:   judges whether the problem/request is clear enough to act on
#
# Quick test (from the main project folder):
#   python -m ticket_agent.tools.missing_info

from config import MIN_WORDS
from ticket_agent.llm import ask_llm_json

SYSTEM_PROMPT = """You are a support assistant at an insurance company.
Decide if a customer ticket contains ENOUGH information for the support team to start working on it.

A ticket is INCOMPLETE only if at least one of these is true:
- it is unclear what the problem or request is
- it is impossible to tell which product, service or system it is about, AND that matters for acting
- the text is cut off or too vague to act on (e.g. it is only wrriten as "Our system", "Need help" without specific product named)

A ticket is COMPLETE if a support agent could reasonably start working on it,
even if some details (like a policy or account number) are missing.
Do NOT mark a ticket incomplete only because it lacks an ID, a number or contact details.

Respond ONLY with JSON in exactly this format:
{"is_complete": true or false,
 "missing": ["short names of missing items, empty if complete"],
 "questions": ["up to 3 short questions to ask the customer, empty if complete"]}"""

DEFAULT_QUESTIONS = [
    "Could you describe your issue in more detail?",
    "Which policy, product or service is this about?",
]


def _to_bool(value, default=True) -> bool:
    """LLMs sometimes answer "false" (text) instead of false (boolean)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "no", "0")
    return default


def _to_str_list(value) -> list[str]:
    """Make sure we get a list of non-empty strings."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def check_missing_info(text: str) -> dict:
    # 1) Rule: too short to be useful -> skip the LLM call
    if len(text.split()) < MIN_WORDS:
        return {
            "is_complete": False,
            "missing": ["problem description"],
            "questions": DEFAULT_QUESTIONS,
            "source": "rule",
        }

    # 2) LLM check
    result = ask_llm_json(SYSTEM_PROMPT, f"Ticket:\n{text}")
    if not result:
        # LLM gave no usable answer -> don't block the ticket, route it normally
        return {"is_complete": True, "missing": [], "questions": [], "source": "llm_failed"}

    is_complete = _to_bool(result.get("is_complete"), default=True)
    missing = _to_str_list(result.get("missing"))
    questions = _to_str_list(result.get("questions"))[:3]

    if is_complete:                        # keep the output consistent
        missing, questions = [], []
    elif not questions:                    # incomplete but no questions -> use defaults
        questions = DEFAULT_QUESTIONS

    return {"is_complete": is_complete, "missing": missing,
            "questions": questions, "source": "llm"}


# ---------------------------------------------------------------------------
# Quick test:  python -m ticket_agent.tools.missing_info
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    examples = [
        # very short -> rule, no LLM call
        "Facing problems",
        # real truncated ticket from the dataset
        "Subject: Requesting Assistance\nMessage: Our system",
        # vague, but long enough for the LLM to judge
        "Subject: Problem\nMessage: Hello, something is not working since yesterday, please help us quickly.",
        # clear ticket -> should be complete
        "Subject: Payment taken twice\nMessage: My premium was debited twice from my bank "
        "account this month. Please refund the second payment.",
        # clear IT ticket without any ID -> should still be complete
        "Subject: Cannot log in\nMessage: Since this morning I cannot log in to the customer "
        "portal. The page shows 'invalid password' although I reset it twice.",
    ]
    for text in examples:
        r = check_missing_info(text)
        print("\n" + text.replace("\n", " | "))
        print(f"  -> complete={r['is_complete']}  source={r['source']}")
        if r["missing"]:
            print(f"     missing:   {r['missing']}")
        if r["questions"]:
            print(f"     questions: {r['questions']}")
