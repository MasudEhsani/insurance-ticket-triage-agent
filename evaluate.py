# evaluate.py
# Evaluate the agent's output (outputs/triage_results.csv) - run AFTER main.py.
# It looks at three things:
#   1) agent behaviour: which paths/tools were used, how often it escalates, etc.
#   2) agreement with the dataset's own labels (IT labels, noisy!)
#   3) a manual review sample (30 tickets you check by hand)
#
# Run from the main project folder:
#   python evaluate.py                          # the newest run in outputs/
#   python evaluate.py --n 250 --mode embedding # outputs/test_250_embedding_triage_results.csv
# Writes (same prefix as the run, e.g. test_250_embedding_):
#   outputs/test_<n>_<mode>_evaluation_report.pdf    (charts + tables)
#   outputs/test_<n>_<mode>_evaluation_report.txt    (same numbers as text)
#   outputs/test_<n>_<mode>_manual_review_sample.csv (kept if you already filled it in)

import argparse
import re
from datetime import datetime

import pandas as pd

import config
from analysis.topic_rule import add_rule_topic
from report_pdf import build_pdf
from ticket_agent.data_clean_load import build_ticket_text

LEVELS = ["Low", "Medium", "High"]
LEVEL = {lvl: i for i, lvl in enumerate(LEVELS)}
REVIEW_COLS = ["missing_info_ok", "topic_ok", "urgency_ok", "action_ok"]
# accepted answers in the review sheet (only the first character counts, case ignored)
YES = {"y", "j", "1", "✓", "✔", "☑"}                    # y / yes / ja / 1 / check marks
NO = {"n", "0", "x", "✗", "✘", "☒"}                     # n / no / nein / 0 / crosses


def review_answer(value: str) -> str:
    """'y', 'n' or '' (not answered / not readable) for one review cell."""
    first = value.strip().lower()[:1]
    return "y" if first in YES else "n" if first in NO else ""
lines = []


def out(text=""):
    """Print and remember, so the same text goes into the .txt report."""
    print(text)
    lines.append(str(text))


def section(title):
    out("\n" + "=" * 70)
    out(title)
    out("=" * 70)


def step_source(trace: pd.Series, step: str) -> pd.Series:
    """'... -> urgency(llm+rules) -> ...'  ->  'llm+rules'"""
    return trace.str.extract(rf"{step}\(([^)]*)\)", expand=False).fillna("(skipped)")


def agreement_rows(df, pred_col, label_col, group_col) -> list:
    """[(decided_by, tickets, agreement)], overall first."""
    rows = [("ALL", len(df), (df[pred_col] == df[label_col]).mean())]
    for name, g in df.groupby(group_col):
        rows.append((str(name), len(g), (g[pred_col] == g[label_col]).mean()))
    return rows


def print_rows(rows):
    out(f"{'decided by':22} {'tickets':>8} {'agreement':>10}")
    for name, n, acc in rows:
        out(f"{name:22} {n:8d} {acc:10.0%}")


def pick_run(n=None, mode=None):
    """(tickets, topic method) of the run to evaluate: from --n/--mode, else the newest run."""
    pattern = re.compile("^" + re.escape(config.RUN_PREFIX)
                         .replace(r"\{n\}", r"(?P<n>\d+)").replace(r"\{mode\}", r"(?P<mode>[a-z]+)")
                         + r"triage_results\.csv$")
    runs = []
    for f in (config.OUTPUT_DIR.glob("*triage_results.csv") if config.OUTPUT_DIR.exists() else []):
        m = pattern.match(f.name)
        if m and (n is None or int(m["n"]) == n) and (mode is None or m["mode"] == mode):
            runs.append((f.stat().st_mtime, int(m["n"]), m["mode"]))
    if not runs:
        wanted = config.run_file("triage_results.csv", n or "<n>", mode).name
        raise SystemExit(f"No run found in outputs/ ({wanted}) - run main.py first")
    _, n, mode = max(runs)                               # newest matching run
    return n, mode


def load_results(n: int, mode: str) -> pd.DataFrame:
    res = pd.read_csv(config.run_file("triage_results.csv", n, mode))
    raw = pd.read_csv(config.DATA_PATH)
    rows = raw.loc[res["ticket_id"]].reset_index(drop=True)
    df = pd.concat([res.reset_index(drop=True), rows[["queue", "priority", "type"]]], axis=1)
    # older main.py versions did not save the full ticket text -> rebuild it from
    # the raw CSV (same cleaning as the agent used), so no rerun is needed
    if "full_text" not in df.columns:
        df["full_text"] = [build_ticket_text(s, b) for s, b in zip(rows["subject"], rows["body"])]
    return df


def separation(df: pd.DataFrame) -> dict:
    """Proof that the evaluated tickets were not used to train the topic classifier."""
    try:
        from extras.ml.topic_model import separation_check
        c = separation_check(df["ticket_id"])
    except Exception as e:                               # never let this stop the report
        c = {"available": False, "error": str(e)}
    if not c.get("available"):
        c["lines"] = ["No trained topic classifier found - nothing to check."
                      + (f" ({c['error']})" if c.get("error") else "")]
        return c
    c["lines"] = [
        f"{c['exact']} of {c['tickets']} evaluated tickets were used to train the classifier "
        f"({c['training_tickets']:,} training tickets).",
        f"{c['paraphrases']} of {c['tickets']} have a paraphrase in the training data "
        f"(TF-IDF cosine >= {c['threshold']}); similarity to the closest training ticket: "
        f"median {c['median_similarity']}, highest {c['max_similarity']}.",
        "Held-out ticket ids: models/topic_splits.json (eval_sample, test, dev, val); "
        "training ids: trained_ids in models/topic_clf.joblib.",
    ]
    if c["exact"] or c["paraphrases"]:
        c["lines"].append("WARNING: classifier results on these tickets are optimistic.")
    return c


def manual_review(df: pd.DataFrame, n: int, mode: str) -> dict:
    """Create the review sample, or read it if you already filled it in."""
    path = config.run_file("manual_review_sample.csv", n, mode)
    if path.exists():
        existing = pd.read_csv(path, dtype=str).fillna("")
        for col in REVIEW_COLS:                          # older sheets may lack a column
            if col not in existing.columns:
                existing[col] = ""
        answers = existing[REVIEW_COLS].apply(lambda c: c.map(review_answer))
        filled = (answers != "").any(axis=1)
        if filled.any():
            result = {"path": path, "status": "filled", "rows": int(filled.sum()), "scores": {}}
            for col in REVIEW_COLS:
                given = answers.loc[filled, col]
                given = given[given != ""]
                result["scores"][col] = (int((given == "y").sum()), int(len(given)))
            result["comments"] = [c for c in existing["comment"] if c.strip()][:8] \
                if "comment" in existing.columns else []
            return result

    sample = df.sample(n=min(30, len(df)), random_state=config.RANDOM_SEED)
    review = sample[["ticket_id", "full_text", "topic", "urgency", "next_action",
                     "needs_more_info", "notes", "trace"]].copy()
    for col in REVIEW_COLS + ["comment"]:
        review[col] = ""                                 # fill in by hand: y/n or ✓/✗
    review.to_csv(path, index=False)
    return {"path": path, "status": "new", "rows": len(review)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a run of main.py")
    parser.add_argument("--n", type=int, default=None,
                        help="number of tickets of the run (default: newest run)")
    parser.add_argument("--mode", choices=["embedding", "classifier"], default=None,
                        help="topic method of the run (default: newest run)")
    args = parser.parse_args()
    run_n, run_m = pick_run(args.n, args.mode)
    print(f"Evaluating {config.run_file('triage_results.csv', run_n, run_m).name}")
    df = load_results(run_n, run_m)
    errors = int(df["error"].notna().sum()) if "error" in df.columns else 0
    if errors:
        df = df[df["error"].isna()]

    r = {"meta": {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "tickets": len(df), "errors": errors,
        "llm_model": config.LLM_MODEL, "embed_model": config.EMBED_MODEL,
        "topic_gap_threshold": config.TOPIC_GAP_THRESHOLD,
        "dataset": config.DATA_PATH.name,
    }}

    section("0. Run overview")
    for k, v in r["meta"].items():
        out(f"{k:20} {v}")

    # -----------------------------------------------------------------------
    section("0b. Separation from classifier training")
    r["separation"] = separation(df)
    for line in r["separation"]["lines"]:
        out(line)

    # -----------------------------------------------------------------------
    section("1. Agent behaviour (which tools / paths were used)")
    df["topic_by"] = step_source(df["trace"], "topic")
    df["urgency_by"] = step_source(df["trace"], "urgency")
    df["router_by"] = step_source(df["trace"], "router")
    df["early_exit"] = df["trace"].str.contains("early_exit")
    llm_calls = df["trace"].str.count(r"\(llm") + df["trace"].str.count(r"->llm")

    b = r["behaviour"] = {
        "needs_info": df["needs_more_info"].mean(),
        "early_exit": df["early_exit"].mean(),
        "escalated": df["next_action"].str.contains("Escalate").mean(),
        "llm_calls": llm_calls.mean(),
        "topic_by": df["topic_by"].value_counts(),
        "urgency_by": df["urgency_by"].value_counts(),
        "router_by": df["router_by"].value_counts(),
        "topic": df["topic"].value_counts(),
        "urgency": df["urgency"].value_counts().reindex(LEVELS, fill_value=0),
        "action": df["next_action"].value_counts(),
    }
    out(f"Needs more information:  {b['needs_info']:.0%}")
    out(f"Early exits (too short): {b['early_exit']:.0%}")
    out(f"Escalated to supervisor: {b['escalated']:.0%}")
    out(f"LLM calls per ticket:    {b['llm_calls']:.1f}")
    for key, title in [("topic_by", "Topic decided by"), ("urgency_by", "Urgency decided by"),
                       ("router_by", "Next action decided by"), ("topic", "Topic"),
                       ("urgency", "Urgency"), ("action", "Next action")]:
        out(f"\n{title}:\n" + b[key].to_string())

    # -----------------------------------------------------------------------
    section("2a. Urgency vs. dataset priority (noisy IT labels, not ground truth)")
    u = df[~df["early_exit"]].copy()
    u["priority"] = u["priority"].str.capitalize()
    gap = u["urgency"].map(LEVEL) - u["priority"].map(LEVEL)
    common = u["priority"].value_counts()
    ur = r["urgency_eval"] = {
        "baseline_label": common.index[0],
        "baseline": common.iloc[0] / len(u),
        "rows": agreement_rows(u, "urgency", "priority", "urgency_by"),
        "within_one": (gap.abs() <= 1).mean(),
        "opposite": (gap.abs() == 2).mean(),
        "more_urgent": (gap > 0).mean(),
        "less_urgent": (gap < 0).mean(),
        "confusion": pd.crosstab(u["priority"], u["urgency"]).reindex(
            index=LEVELS, columns=LEVELS, fill_value=0),
    }
    out(f"Baseline (always '{ur['baseline_label']}'): {ur['baseline']:.0%}\n")
    print_rows(ur["rows"])
    out(f"\nWithin one level: {ur['within_one']:.0%}  |  opposite (Low<->High): {ur['opposite']:.0%}")
    out(f"Agent more urgent than label: {ur['more_urgent']:.0%}  |  less urgent: {ur['less_urgent']:.0%}")
    out("\nRows: dataset priority, columns: agent urgency")
    out(ur["confusion"].to_string())

    # -----------------------------------------------------------------------
    section("2b. Topic vs. rule topic from the dataset's type + tags (analysis/topic_rule.py)")
    t = add_rule_topic(df[~df["early_exit"]])
    common = t["rule_topic"].value_counts()
    tr = r["topic_eval"] = {
        "baseline_label": common.index[0],
        "baseline": common.iloc[0] / len(t),
        "rows": agreement_rows(t, "topic", "rule_topic", "topic_by"),
        "crosstab": pd.crosstab(t["rule_topic"], t["topic"]).reindex(
            index=config.TOPICS, columns=config.TOPICS, fill_value=0),
    }
    out(f"Baseline (always '{tr['baseline_label']}'): {tr['baseline']:.0%}\n")
    print_rows(tr["rows"])
    out("\nRows: rule topic, columns: agent topic")
    out(tr["crosstab"].to_string())

    # -----------------------------------------------------------------------
    section("3. Manual review")
    mr = r["manual"] = manual_review(df, run_n, run_m)
    if mr["status"] == "filled":
        out(f"Using your answers in {mr['path']} ({mr['rows']} tickets reviewed)")
        for col, (yes, n) in mr["scores"].items():
            out(f"  {col:15} {yes}/{n} correct" + (f"  ({yes / n:.0%})" if n else ""))
    else:
        out(f"Saved {mr['rows']} random tickets to {mr['path']}")
        out("Fill " + " / ".join(REVIEW_COLS) + f" with y/n (or ✓/✗), then run evaluate.py --n {run_n} --mode {run_m} again:")
        out("your answers will be kept and shown in the PDF report.")

    r["examples"] = df.sample(n=min(5, len(df)), random_state=7)[
        ["ticket_id", "full_text", "topic", "urgency", "next_action", "notes", "trace"]]

    # -----------------------------------------------------------------------
    txt_path = config.run_file("evaluation_report.txt", run_n, run_m)
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    pdf_path = build_pdf(r, config.run_file("evaluation_report.pdf", run_n, run_m))
    print(f"\nReports saved to:\n  {pdf_path}\n  {txt_path}")


if __name__ == "__main__":
    main()
