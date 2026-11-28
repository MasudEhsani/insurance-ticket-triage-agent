# extras/prompt_optimization/compare_topic.py   (EXTRA)
# Final comparison of the topic methods on the balanced TEST set
# (20 tickets per topic; reference = rule topic from type + tags):
#
#   embeddings      zero-shot similarity to topic descriptions (core, no training)
#   classifier      TF-IDF + logistic regression trained on the rule topics (extras/ml)
#   llm_base        LLM with prompts/topic_base.txt
#   llm_optimized   LLM with prompts/topic_optimized.txt (optimize_topic_prompt.py)
#
# TEST tickets and their paraphrase twins were never used to train the classifier
# and never shown to the prompt optimiser (extras/splits.py).
#
# Run from the main project folder:   python -m extras.prompt_optimization.compare_topic
# Writes: outputs/topic_comparison_report.pdf, outputs/topic_comparison.csv, .json

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer)
from scipy.stats import binomtest

import config
from config import TOPICS
from extras.prompt_optimization.topic_experiment import (metrics, run_classifier, run_embeddings,
                                                         run_prompt)
from extras.splits import get_splits, tickets_for
from report_pdf import (BLUE, BODY, GRID, H1, H2, NOTE, SMALL, TEXT, TEXT_2, TITLE, _save,
                        heatmap, img, kpi_row, safe, table)
from ticket_agent.llm import LLMError, check_ollama
from ticket_agent.tools.topic import load_prompt

ORANGE = "#f47230"
NAMES = {"embeddings": "Embeddings (zero-shot)", "classifier": "Classifier (rule topics)",
         "llm_base": "LLM, base prompt", "llm_optimized": "LLM, optimised prompt"}
HISTORY_FILE = config.PROMPTS_DIR / "topic_optimization_history.json"
SHORT = {"Policy / Contract": "Policy", "Claims / Damage": "Claims", "Billing / Payment": "Billing",
         "Technical / Online Access": "Tech", "Product / Service Information": "Info", "Other": "Other"}
OUT = config.OUTPUT_DIR
CODE = ParagraphStyle("code", fontName="Courier", fontSize=7.2, leading=8.8)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(labels, preds, n=2000, seed=0):
    """95% confidence interval of macro-F1 (resampling the tickets)."""
    rng = np.random.default_rng(seed)
    labels, preds = np.asarray(labels, dtype=object), np.asarray(preds, dtype=object)
    scores = [metrics(labels[i], preds[i])["macro_f1"]
              for i in (rng.integers(0, len(labels), len(labels)) for _ in range(n))]
    return round(float(np.percentile(scores, 2.5)), 3), round(float(np.percentile(scores, 97.5)), 3)


def mcnemar(labels, a, b) -> dict:
    """Paired test on the same tickets (exact binomial test on the disagreements)."""
    labels = np.asarray(labels, dtype=object)
    a_right, b_right = np.asarray(a, dtype=object) == labels, np.asarray(b, dtype=object) == labels
    only_a, only_b = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"only_a_right": only_a, "only_b_right": only_b, "p_value": round(float(p), 4)}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def method_chart(rows, folder):
    names = [NAMES[r["method"]] for r in rows]
    vals = [r["m"]["macro_f1"] for r in rows]
    lo = [r["m"]["macro_f1"] - r["m"]["ci"][0] for r in rows]
    hi = [r["m"]["ci"][1] - r["m"]["macro_f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(rows))
    ax.bar(x, vals, width=0.55, color=BLUE)
    ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT_2, capsize=4, linewidth=1)
    for xi, v in zip(x, vals):
        ax.text(xi, 0.03, f"{v:.2f}", ha="center", fontsize=8, color="white")
    ax.axhline(1 / len(TOPICS), color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.text(0, 1.04, f"whiskers: 95% confidence interval  |  dashed line: random guessing "
            f"({1 / len(TOPICS):.2f})",
            transform=ax.transAxes, color=TEXT_2, fontsize=7.5)
    ax.set_title(f"Macro-F1 on TEST ({rows[0]['m']['n']} tickets, balanced)", loc="left", fontsize=10,
                 color=TEXT, pad=20)
    return _save(fig, folder, "methods")


def history_chart(history, folder):
    cands = [c for c in history["candidates"] if c.get("prompt")]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot([c["id"] for c in cands], [c["dev"]["macro_f1"] for c in cands], color=BLUE,
            marker="o", markersize=5, linewidth=2, label="DEV (optimiser sees mistakes)")
    val = [c for c in cands if c.get("val")]
    ax.scatter([c["id"] for c in val], [c["val"]["macro_f1"] for c in val], color=ORANGE,
               s=55, zorder=3, label="VAL (never shown)")
    ax.set_xlabel("prompt # (0 = base prompt)")
    ax.set_ylabel("macro-F1")
    ax.set_xticks([c["id"] for c in cands])
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Prompt optimisation: score per round", loc="left", fontsize=10, color=TEXT, pad=8)
    return _save(fig, folder, "history")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    splits = get_splits()
    test = tickets_for(splits["test"])
    print(f"TEST: {len(test)} tickets {test['label'].value_counts().to_dict()}")

    methods, notes = ["embeddings"], []
    from extras.ml import topic_model
    if topic_model.is_available():
        if topic_model.training_overlap(splits["test"]):
            raise SystemExit("The topic classifier was trained on TEST tickets - "
                             "run: python -m extras.ml.train_models")
        methods.append("classifier")
    else:
        notes.append("Topic classifier not found (python -m extras.ml.train_models) - skipped.")
    try:
        check_ollama()
    except LLMError as e:
        raise SystemExit(f"LLM not ready:\n{e}")
    methods.append("llm_base")
    opt_file = config.TOPIC_PROMPT_FILES["optimized"]
    if not opt_file.exists():
        notes.append("No optimised prompt yet (optimize_topic_prompt.py) - skipped.")
    else:
        try:
            optimized = load_prompt("optimized")
        except ValueError as e:
            # e.g. a prompt optimised for an older topic list
            optimized = None
            msg = (f"Optimised prompt is outdated and was skipped ({e}). "
                   "Re-run: python -m extras.prompt_optimization.optimize_topic_prompt")
            print("Note: " + msg)
            notes.append(msg)
        if optimized is not None:
            methods.append("llm_optimized")
            if optimized == load_prompt("base"):
                notes.append("The optimised prompt equals the base prompt (no candidate beat it "
                             "on VAL), so both LLM rows are identical.")
    history = json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else None

    per_ticket = test[["ticket_id", "label"]].copy()
    rows = []
    for m in methods:
        print(f"\n{NAMES[m]} ...")
        if m == "embeddings":
            scored = run_embeddings(test)
        elif m == "classifier":
            scored = run_classifier(test)
        else:
            scored = run_prompt(load_prompt("base" if m == "llm_base" else "optimized"), test, "TEST")
        preds = scored["pred"].tolist()
        per_ticket[m] = [p or "invalid" for p in preds]
        r = {"method": m, "m": metrics(test["label"], preds)}
        r["m"]["ci"] = bootstrap_ci(test["label"], preds)
        rows.append(r)
        print(f"  macro-F1 {r['m']['macro_f1']:.3f} {r['m']['ci']} | accuracy {r['m']['accuracy']:.0%}")

    tests = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            t = mcnemar(per_ticket["label"], per_ticket[methods[i]], per_ticket[methods[j]])
            t.update({"a": methods[i], "b": methods[j]})
            tests.append(t)

    OUT.mkdir(exist_ok=True)
    per_ticket.insert(1, "text", test["text"])
    per_ticket.to_csv(OUT / "topic_comparison.csv", index=False)
    (OUT / "topic_comparison.json").write_text(json.dumps(
        {"test_tickets": len(test), "methods": rows, "paired_tests": tests, "notes": notes},
        indent=2))
    build_report(rows, tests, notes, per_ticket, history, splits)
    print(f"\nSaved {OUT / 'topic_comparison_report.pdf'} (+ .csv, .json)")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(rows, tests, notes, per_ticket, history, splits):
    tmp = Path(tempfile.mkdtemp(prefix="topic_cmp_"))
    story = []
    add = story.append
    best = max(rows, key=lambda r: r["m"]["macro_f1"])

    add(Paragraph("Topic: embeddings vs. classifier vs. LLM vs. optimised LLM", TITLE))
    add(Paragraph(safe(f"{len(per_ticket)} TEST tickets (balanced over {len(TOPICS)} topics)  |  task LLM "
                       f"{config.LLM_MODEL}  |  optimiser {config.OPTIMIZER_MODEL}"), SMALL))
    add(Spacer(1, 8))
    add(kpi_row([(f"{r['m']['macro_f1']:.2f}", NAMES[r["method"]]) for r in rows]))
    add(Spacer(1, 4))
    add(Paragraph(
        "<b>Reference topics</b> come from the relabeling rule (dataset type + tags, "
        "analysis/topic_rule.py), which agrees with the manual review on 25 of 30 tickets. "
        "TEST tickets and their paraphrase twins were never used to train the classifier or "
        "shown to the prompt optimiser.", NOTE))
    for n in notes:
        add(Paragraph("Note: " + safe(n), SMALL))

    add(Paragraph("1. Results", H1))
    add(img(method_chart(rows, tmp)))
    head = ["Method", "Macro-F1 (95% CI)", "Acc.", "Inv."] + [SHORT[t] for t in TOPICS]
    trows = [head]
    for r in rows:
        m = r["m"]
        trows.append([NAMES[r["method"]], f"{m['macro_f1']:.3f} ({m['ci'][0]:.2f}-{m['ci'][1]:.2f})",
                      f"{m['accuracy']:.0%}", str(m["invalid"])]
                     + [f"{m['per_topic_f1'][t]:.2f}" for t in TOPICS])
    add(table(trows, [3.5 * cm, 2.9 * cm, 1.2 * cm, 1.0 * cm] + [1.25 * cm] * len(TOPICS)))
    add(Paragraph("Last columns: F1 per topic.", SMALL))

    block = [Paragraph("2. Are the differences real?", H2)]
    trows = [["Comparison", "Only first right", "Only second right", "p-value", "Conclusion"]]
    for t in tests:
        trows.append([f"{NAMES[t['a']]} vs. {NAMES[t['b']]}", str(t["only_a_right"]),
                      str(t["only_b_right"]), f"{t['p_value']:.3f}",
                      "significant" if t["p_value"] < 0.05 else "could be chance"])
    block.append(table(trows, [6.4 * cm, 2.3 * cm, 2.5 * cm, 1.8 * cm, 3 * cm]))
    block.append(Paragraph("McNemar test on the same tickets; p &lt; 0.05 means the difference "
                           "is unlikely to be chance.", SMALL))
    add(KeepTogether(block))

    add(PageBreak())
    add(Paragraph("3. Where each method makes mistakes", H1))
    short = [SHORT[t] for t in TOPICS]
    for r in rows:
        cm_df = pd.DataFrame(r["m"]["confusion"], index=short, columns=short)
        add(KeepTogether([img(heatmap(cm_df, f"{NAMES[r['method']]}: reference (rows) vs. "
                                              f"answer (columns)", "answer", "reference", tmp,
                                      f"cm_{r['method']}", width=5.2), width_cm=11)]))

    if history:
        add(PageBreak())
        add(Paragraph("4. Prompt optimisation", H1))
        add(Paragraph(safe(f"DEV {len(splits['dev'])} tickets, VAL {len(splits['val'])} tickets, "
                           f"{len(history['candidates']) - 1} rounds, winner: prompt "
                           f"#{history.get('winner')}."), BODY))
        add(img(history_chart(history, tmp)))
        trows = [["#", "Origin", "DEV macro-F1", "VAL macro-F1", "Optimiser's analysis"]]
        for c in history["candidates"]:
            trows.append([str(c["id"]), c["source"],
                          f"{c['dev']['macro_f1']:.3f}" if c.get("prompt") else "rejected",
                          f"{c['val']['macro_f1']:.3f}" if c.get("val") else "-",
                          safe(c.get("analysis", "") if c.get("prompt")
                               else "rejected: " + ", ".join(c.get("rejected", [])), 180)])
        add(table(trows, [0.8 * cm, 3.4 * cm, 2.1 * cm, 2.1 * cm, 7.6 * cm]))

    add(PageBreak())
    add(Paragraph("5. The prompts", H1))
    for variant in ["base", "optimized"]:
        if config.TOPIC_PROMPT_FILES[variant].exists():
            add(Paragraph(f"{variant.capitalize()} prompt", H2))
            add(Preformatted(load_prompt(variant), CODE, maxLineLength=110))

    add(Paragraph("6. Conclusion", H1))
    sig = [t for t in tests if t["p_value"] < 0.05]
    add(Paragraph(safe(
        f"Best method: {NAMES[best['method']]} (macro-F1 {best['m']['macro_f1']:.3f}). "
        + ("Significant differences: " + "; ".join(
            f"{NAMES[t['a']]} vs. {NAMES[t['b']]} (p={t['p_value']:.3f})" for t in sig) + "."
           if sig else f"No difference is statistically significant on {len(per_ticket)} "
           "tickets.")), BODY))

    SimpleDocTemplate(str(OUT / "topic_comparison_report.pdf"), pagesize=A4,
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.8 * cm, title="Topic method comparison").build(story)


if __name__ == "__main__":
    main()
