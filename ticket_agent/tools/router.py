# ticket_agent/tools/router.py
# Tool 4: decide the next action from the outputs of tools 1-3.
#
# Hybrid router:
#   - RULES for all clear cases: routing is company policy, so it should be
#     transparent and the same every time
#   - LLM only where the rules have no good answer: topic "Other" with Medium
#     or High urgency. The LLM may only pick from the allowed action list;
#     an invalid answer falls back to escalation.
#
# Rules, checked from top to bottom (first match wins):
#
#   1. information missing                      -> Request more information
#   2. High urgency + unsure about the topic    -> Escalate to human supervisor
#   3. Claims / Damage                          -> Create or update a claim
#   4. Billing / Payment                        -> Forward to billing team
#   5. Technical / Online Access                -> Forward to technical support
#   6. Policy / Contract (a change request)     -> Forward to policy/contract team
#   7. Product / Service Information            -> Send FAQ / self-service link
#   8. Other, Low                               -> Send FAQ / self-service link
#      Other, Medium or High                    -> LLM chooses (fallback: escalate)
#
# Quick test (from the main project folder):
#   python -m ticket_agent.tools.router

from config import ACTIONS, CONFIDENCE_THRESHOLD
from ticket_agent.llm import ask_llm_json

SPECIALIST_TEAM = {
    "Claims / Damage": "claim",
    "Billing / Payment": "billing",
    "Technical / Online Access": "tech",
}

# Actions the LLM may choose from ("more_info" is excluded: tool 1 already
# decided the ticket is complete)
LLM_CHOICES = {k: v for k, v in ACTIONS.items() if k != "more_info"}

SYSTEM_PROMPT = f"""You route customer support tickets at an insurance company.
This ticket did not fit any standard topic. Choose the most suitable next action.

Allowed actions (use the key on the left):
{chr(10).join(f'- {k}: {v}' for k, v in LLM_CHOICES.items())}

Choose "escalate" if the ticket is a complaint, a legal or sensitive matter,
or if no other action clearly fits.

Respond ONLY with JSON:
{{"action": "<one key from the list>", "reason": "<max 15 words>"}}"""


def _llm_choose_action(text: str, urgency: str) -> dict:
    """Let the LLM pick an action. Returns None as action if the answer is invalid."""
    result = ask_llm_json(SYSTEM_PROMPT, f"Urgency: {urgency}\nTicket:\n{text}")
    answer = str(result.get("action", "")).strip()

    # accept the key ("billing") or the full text ("Forward to billing team")
    key = answer.lower() if answer.lower() in LLM_CHOICES else None
    if key is None:
        key = next((k for k, v in LLM_CHOICES.items() if v.lower() == answer.lower()), None)

    return {"key": key, "reason": str(result.get("reason", ""))[:150]}


def decide_action(topic: str, urgency: str, confidence: float, info: dict,
                  text: str = None) -> dict:
    """Return {"action": <text from config.ACTIONS>, "rule": <why>, "source": "rules"|"llm"|...}.

    `text` is only needed for the LLM fallback (rule 7). Without it, rule 7 escalates.
    """

    # 1) cannot act without enough information
    if not info["is_complete"]:
        return {"action": ACTIONS["more_info"], "rule": "1: missing information",
                "source": "rules"}

    # 2) urgent, but the agent is unsure what it is about -> a human decides
    if urgency == "High" and confidence < CONFIDENCE_THRESHOLD:
        return {"action": ACTIONS["escalate"],
                "rule": f"2: high urgency + low topic confidence ({confidence})",
                "source": "rules"}

    # 3-5) topics with a specialist team
    if topic in SPECIALIST_TEAM:
        key = SPECIALIST_TEAM[topic]
        return {"action": ACTIONS[key], "rule": f"3-5: {topic} -> {key}", "source": "rules"}

    # 6) a change to a contract, plan or service needs the contract team
    if topic == "Policy / Contract":
        return {"action": ACTIONS["contract"], "rule": "6: change request -> contract team",
                "source": "rules"}

    # 7) information requests are answered with standard material
    if topic == "Product / Service Information":
        return {"action": ACTIONS["faq"], "rule": "7: information request -> FAQ / self-service",
                "source": "rules"}

    # 8) Other
    if urgency == "Low":
        return {"action": ACTIONS["faq"], "rule": "8: other, low urgency", "source": "rules"}

    # 8b) Other + Medium/High: rules have no good answer -> ask the LLM
    if text:
        choice = _llm_choose_action(text, urgency)
        if choice["key"]:
            return {"action": ACTIONS[choice["key"]],
                    "rule": f"8: other, {urgency} urgency -> LLM chose '{choice['key']}': "
                            f"{choice['reason']}",
                    "source": "llm"}
        return {"action": ACTIONS["escalate"],
                "rule": f"8: other, {urgency} urgency -> LLM answer invalid, escalate",
                "source": "llm_failed"}

    return {"action": ACTIONS["escalate"], "rule": f"8: other, {urgency} urgency, no team",
            "source": "rules"}


# ---------------------------------------------------------------------------
# Quick test:  python -m ticket_agent.tools.router
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from config import TOPICS, URGENCY_LEVELS

    complete = {"is_complete": True}
    print("Rules table (no LLM):")
    print(f"{'topic':28} {'urgency':8} action")
    for topic in TOPICS:
        for urgency in URGENCY_LEVELS:
            r = decide_action(topic, urgency, confidence=0.9, info=complete)
            print(f"{topic:28} {urgency:8} {r['action']}")

    print("\nSpecial cases:")
    r = decide_action("Billing / Payment", "High", 0.3, complete)
    print(f"  High urgency, confidence 0.3 -> {r['action']}  [{r['rule']}]")
    r = decide_action("Billing / Payment", "Low", 0.9, {"is_complete": False})
    print(f"  information missing          -> {r['action']}  [{r['rule']}]")

    print("\nLLM fallback for 'Other' + Medium/High:")
    examples = [
        "Subject: Complaint\nMessage: This is the third time nobody answered me. I am very "
        "unhappy and will contact my lawyer.",
        "Subject: Partnership\nMessage: We are a marketing agency and would like to discuss a "
        "partnership with your company this month.",
    ]
    for text in examples:
        r = decide_action("Other", "Medium", 0.9, complete, text=text)
        print(f"\n  {text.splitlines()[0]}")
        print(f"  -> {r['action']}  (source={r['source']})")
        print(f"     {r['rule']}")
