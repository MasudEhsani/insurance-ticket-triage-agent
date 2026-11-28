# extras/prompt_optimization/optimize_topic_prompt.py   (EXTRA)
# Automatic prompt optimisation for the TOPIC step. The labels are the rule
# topics from the dataset's type + tags (analysis/topic_rule.py): consistent and
# learnable, unlike the priority labels - so optimising towards them makes sense.
#
#   1. Score the base prompt (prompts/topic_base.txt) on the DEV tickets.
#   2. Repeat: an OPTIMISER LLM gets the best prompt so far, its score, its
#      confusion matrix, some of its wrong answers and earlier attempts, and writes
#      an improved prompt. The new prompt is validated and scored on DEV.
#   3. The best DEV prompts (and the base prompt) are scored on VAL tickets the
#      optimiser has never seen. The best on VAL wins.
#   4. The winner is saved to prompts/topic_optimized.txt
#      (use it with TOPIC_PROMPT = "optimized" in config.py).
#
# TEST tickets are NOT used here - only compare_topic.py uses them, once.
#
# Run from the main project folder:
#   python -m extras.prompt_optimization.optimize_topic_prompt              # continues a run
#   python -m extras.prompt_optimization.optimize_topic_prompt --restart    # starts over
#   python -m extras.prompt_optimization.optimize_topic_prompt --iterations 2   # quick try

import argparse
import json
import random
import re
import time
from datetime import datetime

import config
from config import TOPICS
from extras.prompt_optimization.topic_experiment import confusion_text, metrics, run_prompt
from extras.splits import get_splits, tickets_for
from ticket_agent.llm import LLMError, ask_llm_json, check_ollama
from ticket_agent.tools.topic import load_prompt, validate_prompt

HISTORY_FILE = config.PROMPTS_DIR / "topic_optimization_history.json"
OUT_PROMPT = config.TOPIC_PROMPT_FILES["optimized"]
SCORE = "macro_f1"                   # what the optimisation maximises

OPTIMIZER_SYSTEM = f"""You are an expert prompt engineer. You improve the SYSTEM PROMPT that a
small language model uses to sort customer support tickets of an insurance company into
one of these topics: {TOPICS}.
The goal is that its answers match the reference topics as closely as possible.
You will see the current prompt, its scores, a confusion matrix and examples it got wrong.
Write a better prompt by sharpening the topic definitions, the interpretation rules and the
examples so that they describe how the reference topics are assigned. Respond ONLY with JSON."""

OPTIMIZER_TASK = """## Current best prompt (score {score:.3f} macro-F1, {accuracy:.0%} accuracy)
<prompt>
{prompt}
</prompt>

## Its answers vs. the reference topics on {n} DEV tickets (balanced: {per_level} per topic)
{confusion}
{invalid_note}
## Examples it got wrong
{examples}

## Earlier prompts and their scores (lowest first)
{history}

## Rules for the new prompt
- It is a system prompt; the user message will be "Ticket:" followed by the ticket text.
- It MUST list the allowed topics exactly as written: {topics}
- It MUST end by asking for JSON exactly like this:
  {{"topic": "<one allowed topic>", "confidence": <number 0.0-1.0>, "reason": "<max 15 words>"}}
- The user message may add "Choose ONLY between these topics: [...]" - the prompt must
  still work then.
- Describe GENERAL criteria. Do NOT copy sentences, names, products or companies from the
  example tickets - the prompt must work for tickets you have not seen.
- Keep it under 2500 characters.

Respond ONLY with JSON:
{{"analysis": "<what the current prompt gets wrong, max 60 words>",
 "prompt": "<the complete new system prompt>"}}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def copies_examples(prompt: str, texts, n: int = 8) -> bool:
    """True if the prompt contains any n-word sequence from a DEV ticket (memorising)."""
    words = re.findall(r"\w+", prompt.lower())
    prompt_grams = {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    for text in texts:
        w = re.findall(r"\w+", text.lower())
        if any(" ".join(w[i:i + n]) in prompt_grams for i in range(len(w) - n + 1)):
            return True
    return False


def pick_errors(scored, k: int, seed: int) -> list:
    """Up to k wrong answers, spread over the different kinds of mistakes."""
    wrong = scored[scored["pred"] != scored["label"]]
    rng = random.Random(seed)
    by_type = {}
    for _, row in wrong.iterrows():
        by_type.setdefault((row["label"], row["pred"]), []).append(row)
    for rows in by_type.values():
        rng.shuffle(rows)
    picked = []
    # round-robin over error types, most frequent type first
    queues = sorted(by_type.values(), key=len, reverse=True)
    while len(picked) < k and any(queues):
        for q in queues:
            if q and len(picked) < k:
                picked.append(q.pop())
    return picked


def format_examples(rows) -> str:
    out = []
    for i, r in enumerate(rows, 1):
        text = r["text"].replace("\n", " ")
        text = text[:400] + ("..." if len(text) > 400 else "")
        out.append(f"{i}. Label: {r['label']} | model said: {r['pred'] or 'invalid'} "
                   f"| model's reason: {r['reason'] or '-'}\n   Ticket: {text}")
    return "\n".join(out) or "(none)"


def format_history(candidates, exclude_id) -> str:
    rows = sorted((c for c in candidates if c["id"] != exclude_id and c["prompt"]),
                  key=lambda c: c["dev"][SCORE])[-3:]
    if not rows:
        return "(none yet)"
    return "\n\n".join(f"Score {c['dev'][SCORE]:.3f}:\n<prompt>\n{c['prompt']}\n</prompt>"
                       for c in rows)


def save(history):
    HISTORY_FILE.write_text(json.dumps(history, indent=2, ensure_ascii=False))


def score_on(prompt, df, desc):
    scored = run_prompt(prompt, df, desc)
    return metrics(scored["label"], scored["pred"]), scored


def show(name, m):
    print(f"  {name}: macro-F1 {m['macro_f1']:.3f} | accuracy {m['accuracy']:.0%} | "
          f"invalid {m['invalid']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    opt = config.PROMPT_OPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--restart", action="store_true", help="ignore an earlier run")
    ap.add_argument("--iterations", type=int, default=opt["iterations"])
    args = ap.parse_args()

    for model in {config.LLM_MODEL, config.OPTIMIZER_MODEL}:
        try:
            check_ollama(model)
        except LLMError as e:
            raise SystemExit(f"LLM not ready:\n{e}")
    print(f"Task model: {config.LLM_MODEL} | optimiser model: {config.OPTIMIZER_MODEL}")

    sets = get_splits()
    dev, val = tickets_for(sets["dev"]), tickets_for(sets["val"])
    print(f"DEV {len(dev)} | VAL {len(val)} tickets (TEST is not touched here)")

    base_prompt = load_prompt("base")
    settings = {"task_model": config.LLM_MODEL, "optimizer_model": config.OPTIMIZER_MODEL,
                "dev": sets["dev"], "val": sets["val"], "base_prompt": base_prompt,
                "score": SCORE, "examples_per_round": opt["examples_per_round"]}

    history = None
    if HISTORY_FILE.exists() and not args.restart:
        history = json.loads(HISTORY_FILE.read_text())
        if history.get("settings") != settings:
            print("Earlier run used other settings -> starting over")
            history = None
        else:
            print(f"Continuing earlier run ({len(history['candidates']) - 1} rounds done)")
    if history is None:
        history = {"settings": settings, "started": datetime.now().isoformat(timespec="seconds"),
                   "candidates": []}

    calls = len(dev) * (args.iterations + 1) + len(val) * (opt["top_k_validate"] + 1)
    print(f"Upper bound: ~{calls} task-LLM calls (cached answers are free), "
          f"{args.iterations} optimiser calls\n")

    cands = history["candidates"]
    if not cands:
        print("Round 0: base prompt")
        m, _ = score_on(base_prompt, dev, "DEV")
        show("base", m)
        cands.append({"id": 0, "source": "base", "prompt": base_prompt, "dev": m})
        save(history)

    # ---- optimisation rounds ------------------------------------------------
    dev_texts = dev["text"].tolist()
    while len(cands) <= args.iterations:
        rnd = len(cands)
        best = max(cands, key=lambda c: c["dev"][SCORE])
        print(f"\nRound {rnd}: improving prompt #{best['id']} "
              f"(DEV macro-F1 {best['dev'][SCORE]:.3f})")
        _, scored = score_on(best["prompt"], dev, "DEV (cached)")
        errors = pick_errors(scored, opt["examples_per_round"], seed=rnd)
        task = OPTIMIZER_TASK.format(
            score=best["dev"][SCORE], accuracy=best["dev"]["accuracy"], prompt=best["prompt"],
            n=len(dev), per_level=len(dev) // len(TOPICS), confusion=confusion_text(best["dev"]),
            topics=TOPICS,
            invalid_note=(f"Invalid answers: {best['dev']['invalid']}\n"
                          if best["dev"]["invalid"] else ""),
            examples=format_examples(errors), history=format_history(cands, best["id"]))

        candidate, problems, analysis = None, [], ""
        for attempt in range(3):
            start = time.time()
            try:
                answer = ask_llm_json(OPTIMIZER_SYSTEM, task, model=config.OPTIMIZER_MODEL,
                                      temperature=0.7, num_predict=1500)
            except LLMError as e:
                raise SystemExit(f"Optimiser LLM failed: {e}")
            new = str(answer.get("prompt", "")).strip()
            analysis = str(answer.get("analysis", ""))[:400]
            problems = validate_prompt(new)
            if copies_examples(new, dev_texts):
                problems.append("copies text from DEV tickets")
            if any(new == c["prompt"] for c in cands):
                problems.append("identical to an earlier prompt")
            print(f"  optimiser answer {attempt + 1} ({time.time() - start:.0f} s): "
                  f"{'OK' if not problems else problems}")
            if not problems:
                candidate = new
                break

        if candidate is None:
            # a rejected round still counts as a round, so the loop always ends
            cands.append({"id": rnd, "source": f"round {rnd} (rejected)", "prompt": "",
                          "rejected": problems, "analysis": analysis,
                          "dev": {SCORE: -1.0, "accuracy": 0.0}})
            save(history)
            print("  no valid prompt this round")
            continue

        print(f"  optimiser's analysis: {analysis}")
        m, _ = score_on(candidate, dev, "DEV")
        show(f"prompt #{rnd}", m)
        cands.append({"id": rnd, "source": f"round {rnd} (from #{best['id']})",
                      "prompt": candidate, "analysis": analysis, "dev": m})
        save(history)

    # ---- selection on VAL ----------------------------------------------------
    valid = [c for c in cands if c["prompt"]]
    finalists = sorted(valid, key=lambda c: c["dev"][SCORE], reverse=True)[:opt["top_k_validate"]]
    if not any(c["id"] == 0 for c in finalists):
        finalists.append(cands[0])                       # the base prompt always competes
    print(f"\nChecking {len(finalists)} prompts on VAL (never shown to the optimiser)")
    for c in finalists:
        c["val"], _ = score_on(c["prompt"], val, f"VAL #{c['id']}")
        show(f"prompt #{c['id']}", c["val"])
    save(history)

    winner = max(finalists, key=lambda c: (c["val"][SCORE], c["dev"][SCORE]))
    history["winner"] = winner["id"]
    history["finished"] = datetime.now().isoformat(timespec="seconds")
    save(history)

    OUT_PROMPT.write_text(winner["prompt"] + "\n", encoding="utf-8")
    base_val = cands[0]["val"][SCORE]
    print(f"\nWinner: prompt #{winner['id']} ({winner['source']}) - VAL macro-F1 "
          f"{winner['val'][SCORE]:.3f} vs. base {base_val:.3f}")
    if winner["id"] == 0:
        print("No optimised prompt beat the base prompt on VAL; the base prompt was saved "
              "as the optimised prompt. That is a valid result - report it.")
    print(f"Saved {OUT_PROMPT}\nHistory: {HISTORY_FILE}\nNext: python -m extras.prompt_optimization.compare_topic")


if __name__ == "__main__":
    main()
