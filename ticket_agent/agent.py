# ticket_agent/agent.py
# The agent (orchestrator): calls the tools in order and decides what to do
# next based on their results. It records every step in a "trace", so each
# decision can be explained afterwards.
#
#   1. missing info?  --too short-->  stop early, ask questions
#   2. topic: fast first guess (trained classifier, or embeddings)
#      --unsure-->  LLM decides between the two best candidates
#   3. urgency: LLM, keywords can only raise it
#   4. router: business rules on top of the model outputs; LLM only for
#      "Other" tickets with Medium/High urgency --> next action
#
# All four tools are active.

from dataclasses import asdict, dataclass, field

import config
from ticket_agent.data_clean_load import make_snippet
from ticket_agent.tools.missing_info import check_missing_info
from ticket_agent.tools.topic import embedding_topic, llm_topic
from ticket_agent.tools.urgency import score_urgency
from ticket_agent.tools.router import decide_action


_warned = False


def _classifier_ready() -> bool:
    """Is the trained topic classifier there? If not, say so once and use embeddings."""
    global _warned
    try:
        from extras.ml import topic_model
        if topic_model.is_available():
            return True
    except ImportError:
        pass
    if not _warned:
        print(f"Note: topic classifier {config.TOPIC_CLF_PATH.name} not found - using embeddings. "
              "Train it with: python -m extras.ml.train_models")
        _warned = True
    return False


@dataclass
class TriageResult:
    """One row of the output file."""
    ticket_id: int
    snippet: str
    topic: str
    urgency: str
    next_action: str
    needs_more_info: bool
    clarification_questions: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    topic_confidence: float = 0.0
    notes: str = ""
    trace: list = field(default_factory=list)

    def to_row(self) -> dict:
        """Flatten lists to text so the result fits in one CSV row."""
        row = asdict(self)
        row["clarification_questions"] = " | ".join(self.clarification_questions)
        row["missing"] = ", ".join(self.missing)
        row["trace"] = " -> ".join(self.trace)
        return row


class TriageAgent:
    def _decide_topic(self, text: str, trace: list) -> dict:
        """Agent decision: a fast first guess, and the LLM only when that guess is unsure.
        The fast guess is the trained classifier (TOPIC_MODE = "classifier", extra)
        or the embeddings (TOPIC_MODE = "embeddings", core)."""
        if config.TOPIC_MODE == "classifier" and _classifier_ready():
            from extras.ml import topic_model          # EXTRA, loaded only in this mode
            pred = topic_model.predict_topic(text)
            first, second, score = pred["topic"], pred["second_topic"], pred["probability"]
            method, sure = "classifier", score >= config.TOPIC_CLF_CONFIDENCE
            confidence = score
            why = f"classifier p={score} (2nd: {second})"
        else:
            emb = embedding_topic(text)
            first, second = emb["topic"], emb["second_topic"]
            method, sure = "embedding", emb["gap"] >= config.TOPIC_GAP_THRESHOLD
            confidence = round(min(1.0, 0.6 + 2 * emb["gap"]), 2)
            why = f"embedding match {emb['score']} (gap {emb['gap']} to {second})"

        if sure:                                        # no LLM call needed
            trace.append(f"topic({method})")
            return {"topic": first, "confidence": confidence, "reason": why}

        # unsure -> the LLM chooses between the two best candidates
        candidates = [first, second]
        llm = llm_topic(text, candidates=candidates)
        if llm["ok"]:
            trace.append(f"topic({method}->llm)")
            return {"topic": llm["topic"], "confidence": llm["confidence"],
                    "reason": f"LLM between {candidates}: {llm['reason']}"}

        # LLM failed -> keep the first guess, but mark it as unsure
        trace.append(f"topic({method}->llm_failed)")
        return {"topic": first, "confidence": 0.3, "reason": f"LLM failed; {why}"}

    def triage(self, ticket_id: int, text: str) -> TriageResult:
        trace = []

        # STEP 1 - is there enough information?  (ACTIVE)
        info = check_missing_info(text)
        trace.append(f"missing_info({info['source']})")

        if not info["is_complete"] and info["source"] == "rule":
            # too short to classify at all -> stop early, save LLM calls
            trace.append("early_exit")
            return TriageResult(
                ticket_id=ticket_id,
                snippet=make_snippet(text),
                topic="Other",
                urgency="Low",
                next_action=decide_action("Other", "Low", 0.0, info)["action"],
                needs_more_info=True,
                clarification_questions=info["questions"],
                missing=info["missing"],
                notes="Ticket too short to triage.",
                trace=trace,
            )

        # STEP 2 - topic: cheap method first, expensive one only if unsure  (ACTIVE)
        topic = self._decide_topic(text, trace)

        # STEP 3 - urgency  (ACTIVE)
        urgency = score_urgency(text, topic["topic"])
        trace.append(f"urgency({urgency['source']})")

        # STEP 4 - routing  (ACTIVE)
        route = decide_action(topic["topic"], urgency["urgency"], topic["confidence"],
                              info, text=text)
        trace.append(f"router({route['source']})")

        notes = (f"Topic: {topic['reason']} | Urgency: {urgency['reason']} "
                 f"| Rule: {route['rule']}")
        if info["missing"]:
            notes += f" | Missing: {', '.join(info['missing'])}"

        return TriageResult(
            ticket_id=ticket_id,
            snippet=make_snippet(text),
            topic=topic["topic"],
            urgency=urgency["urgency"],
            next_action=route["action"],
            needs_more_info=not info["is_complete"],
            clarification_questions=info["questions"],
            missing=info["missing"],
            topic_confidence=topic["confidence"],
            notes=notes,
            trace=trace,
        )
