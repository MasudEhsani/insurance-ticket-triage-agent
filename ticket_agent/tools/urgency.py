# ticket_agent/tools/urgency.py
# Tool 3: how urgent is the ticket?  -> Low / Medium / High
#
#   1) the LLM rates urgency, using the prompt in prompts/urgency_base.txt
#   2) a keyword safety net may RAISE urgency, never lower it
#      (missing an urgent ticket costs more than over-prioritising one)
#
# No trained model and no optimised prompt here on purpose: the dataset's priority
# labels are noisy (analysis/label_quality.py), so learning or optimising towards
# them would teach the noise. The manual review rated this step 28/30 correct.
#
# Quick test (from the main project folder):   python -m ticket_agent.tools.urgency

import re
from functools import lru_cache

import config
from config import URGENCY_LEVELS
from ticket_agent.llm import ask_llm_json

# (label shown in the output, regex). \b = word boundary, so "down" does not match "download"
SIGNALS = [
    ("data loss", r"\bdata loss\b|\blost (all |our |the )?data\b"),
    ("outage", r"\boutages?\b"),
    ("critical", r"\bcritical\b"),
    ("urgent", r"\burgent(ly)?\b"),
    ("immediately", r"\bimmediate(ly)?\b|\basap\b"),
    ("emergency", r"\bemergency\b"),
    ("crash", r"\bcrash(es|ed|ing)?\b"),
    ("down", r"\b(is|are|went|goes|been) down\b"),
    ("stolen", r"\bstolen\b|\btheft\b"),
    ("legal", r"\blawyer\b|\blegal action\b|\blawsuit\b"),
]


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def validate_prompt(prompt: str) -> list[str]:
    """Problems that would break the tool. Empty list = prompt is usable."""
    problems = []
    if "json" not in prompt.lower():
        problems.append("does not ask for JSON output")
    if '"urgency"' not in prompt:
        problems.append('does not name the "urgency" JSON field')
    for level in URGENCY_LEVELS:
        if level not in prompt:
            problems.append(f"does not mention the level {level}")
    return problems


@lru_cache(maxsize=None)
def load_prompt() -> str:
    """Read the urgency prompt (once) and check it."""
    path = config.URGENCY_PROMPT_FILE
    prompt = path.read_text(encoding="utf-8").strip()
    problems = validate_prompt(prompt)
    if problems:
        raise ValueError(f"Prompt {path} is not usable: {problems}")
    return prompt


# ---------------------------------------------------------------------------
# LLM rating
# ---------------------------------------------------------------------------
def normalise(value):
    """Accept 'high', 'HIGH', ' High ' -> 'High'. Anything else -> None."""
    if isinstance(value, str):
        value = value.strip().capitalize()
        if value in URGENCY_LEVELS:
            return value
    return None


def llm_urgency(text: str) -> dict:
    """{"urgency": level or None, "reason"} - None if the LLM gave no valid answer."""
    result = ask_llm_json(load_prompt(), f"Ticket:\n{text}", num_predict=120,
                          cache=config.LLM_CACHE)
    return {"urgency": normalise(result.get("urgency")),
            "reason": str(result.get("reason", ""))[:150]}


# ---------------------------------------------------------------------------
# Keyword safety net
# ---------------------------------------------------------------------------
def find_signals(text: str) -> list[str]:
    """Names of all urgency keywords found in the text."""
    return [label for label, pattern in SIGNALS if re.search(pattern, text, re.IGNORECASE)]


def apply_safety_net(urgency: str, signals: list[str]):
    """Keywords may only RAISE urgency. Returns (new_urgency, raised: bool)."""
    if len(signals) >= 2 and urgency != "High":
        return "High", True
    if signals and urgency == "Low":
        return "Medium", True
    return urgency, False


# ---------------------------------------------------------------------------
# What the agent calls
# ---------------------------------------------------------------------------
def score_urgency(text: str, topic: str = None) -> dict:
    """Urgency for one ticket. `topic` is accepted for agent.py but not used."""
    signals = find_signals(text)
    raw = llm_urgency(text)

    if raw["urgency"] is None:
        # LLM gave no valid answer -> decide from keywords only, and say so
        urgency = "High" if len(signals) >= 2 else "Medium"
        return {"urgency": urgency, "raw_urgency": None, "signals": signals,
                "source": "rules(llm_failed)",
                "reason": f"LLM gave no valid answer; keywords: {signals or 'none'}"}

    urgency, raised, reason = raw["urgency"], False, raw["reason"]
    if config.URGENCY_SAFETY_NET:
        urgency, raised = apply_safety_net(urgency, signals)
        if raised:
            reason += f" | raised from {raw['urgency']} by keywords {signals}"

    return {"urgency": urgency, "raw_urgency": raw["urgency"], "signals": signals,
            "source": "llm+rules" if raised else "llm", "reason": reason}


# ---------------------------------------------------------------------------
# Quick test:  python -m ticket_agent.tools.urgency
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    examples = [
        "Subject: Critical outage\nMessage: Our whole team cannot work, the platform is down "
        "since this morning and we have data loss.",
        "Subject: Charged twice\nMessage: I was charged twice for my subscription, please refund.",
        "Subject: Pricing question\nMessage: Could you send me information about your premium plan?",
        "Subject: Download problem\nMessage: Where can I download the user manual?",  # 'down' must NOT match
    ]
    print(f"Safety net: {config.URGENCY_SAFETY_NET}")
    for text in examples:
        r = score_urgency(text)
        print(f"\n{text.splitlines()[0]}")
        print(f"  -> {r['urgency']}  (LLM said {r['raw_urgency']}, source={r['source']})")
        print(f"     signals: {r['signals']}")
        print(f"     reason:  {r['reason']}")
