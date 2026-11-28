# extras/ml/ml_analysis.py   (EXTRA: supervised learning report)
# Which dataset labels can be learned from the ticket text, how much
# near-duplicates inflate the scores, and how good the topic classifier is.
#
# Reads models/training_report.json (created by extras/ml/train_models.py) and writes
#   outputs/ml_analysis_report.pdf
#
# Run from the main project folder (after training):   python -m extras.ml.ml_analysis

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer

import config
from report_pdf import (BLUE, BODY, GRID, H1, H2, NOTE, SMALL, TEXT, TEXT_2, TITLE, _save,
                        heatmap, img, kpi_row, pct, safe, table)

ORANGE = "#f47230"            # second series colour
BASELINE_GREY = "#b4b4b4"     # reference bar, not a series
REPORT_JSON = config.PROJECT_ROOT / "models" / "training_report.json"
OUT_PDF = config.OUTPUT_DIR / "ml_analysis_report.pdf"


def score(res: dict) -> float:
    """Accuracy for single-label targets, micro-F1 for tags."""
    return res["accuracy"] if res.get("accuracy") is not None else res["micro_f1"]


def verdict(gain: float) -> str:
    if gain >= 0.15:
        return "learnable"
    if gain >= 0.05:
        return "weakly learnable"
    return "not learnable"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def grouped_bars(categories, series, title, subtitle, folder, name, ylabel="score"):
    """series: list of (label, values, colour). Vertical grouped bars with value labels."""
    x = np.arange(len(categories))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for k, (label, values, colour) in enumerate(series):
        pos = x - 0.4 + w / 2 + k * w
        ax.bar(pos, values, width=w * 0.9, color=colour, label=label)
        for p, v in zip(pos, values):
            ax.text(p, v + 0.015, f"{v:.0%}", ha="center", fontsize=7, color=TEXT_2)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8, ncol=len(series), loc="lower left",
              bbox_to_anchor=(0, 1.0))
    ax.text(0, 1.15, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=7.5)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=38)
    return _save(fig, folder, name)


def per_class_chart(f1: dict, title, folder, name):
    s = pd.Series(f1).sort_values()
    fig, ax = plt.subplots(figsize=(6.2, 0.3 * len(s) + 0.8))
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=7.5, color=TEXT_2)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
    return _save(fig, folder, name)


def confidence_chart(rows, overall, title, folder, name):
    rows = [r for r in rows if r["accuracy"] is not None]
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(t, [r["accuracy"] for r in rows], color=BLUE, linewidth=2, marker="o",
            markersize=5, label="accuracy on tickets above the threshold")
    ax.plot(t, [r["coverage"] for r in rows], color=ORANGE, linewidth=2, marker="o",
            markersize=5, label="share of tickets above the threshold")
    ax.axhline(overall, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(t[0], overall + 0.02, f"overall accuracy {overall:.0%}", fontsize=7.5, color=TEXT_2)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("minimum model probability")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
    return _save(fig, folder, name)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def main():
    if not REPORT_JSON.exists():
        raise SystemExit(f"{REPORT_JSON} not found - run: python -m extras.ml.train_models")
    rep = json.loads(REPORT_JSON.read_text())
    targets = rep["targets"]
    tmp = Path(tempfile.mkdtemp(prefix="ml_charts_"))
    story = []
    add = story.append

    rows = []
    for name, t in targets.items():
        r = t["results"]
        g_emb, g_tf = r["group/embeddings"], r["group/tfidf"]
        best = max(score(g_emb), score(g_tf))
        rows.append({
            "target": name, "classes": len(t["classes"]), "baseline": g_emb["baseline"],
            "emb_random": score(r["random/embeddings"]), "emb_group": score(g_emb),
            "tf_random": score(r["random/tfidf"]), "tf_group": score(g_tf),
            "gain": best - g_emb["baseline"],
            "used": "yes: topic step" if t["saved"] else "no (analysis only)",
        })
    for r in rows:
        r["verdict"] = verdict(r["gain"])
    topic_test = rep["topic_on_test"]

    # --- title -----------------------------------------------------------------
    add(Paragraph("Ticket Triage Agent: ML Analysis", TITLE))
    add(Paragraph(safe(f"What can be learned from the ticket text, and the topic classifier  |  "
                       f"{rep['dataset']}"), SMALL))
    add(Spacer(1, 8))
    add(kpi_row([
        (f"{rep['n_tickets']:,}", "training tickets (English)"),
        (pct(rep["share_with_twin"]), "of them have a paraphrase twin"),
        (pct(topic_test["accuracy"]), "topic classifier accuracy on TEST"),
        (f"{topic_test['macro_f1']:.2f}", "topic classifier macro-F1 on TEST"),
    ]))
    add(Spacer(1, 6))
    add(Paragraph(
        "<b>Result:</b> the dataset's <i>type</i> and <i>tags</i> are learnable, its "
        "<i>priority</i> and <i>queue</i> are not. A relabeling rule turns type + tags into the "
        "six insurance topics, and a classifier trained on these rule topics is the one model "
        "the agent uses.", BODY))

    # --- 1. method -------------------------------------------------------------
    add(Paragraph("1. Method", H1))
    add(table([
        ["Part", "Choice"],
        ["Labels", "The dataset's own columns: type, tags (top 20), priority, queue - plus the "
                   "rule topic derived from type + tags (analysis/topic_rule.py). No manual labelling."],
        ["Data", f"{rep['n_tickets']:,} English tickets. Excluded: the agent's evaluation sample "
                 f"({rep['excluded_eval_sample']}), the TEST/DEV/VAL sets of extras/splits.py and "
                 f"all their paraphrase twins."],
        ["Features", "A) sentence embeddings (384 numbers per ticket). "
                     "B) TF-IDF words and word pairs (fitted on the training part only)."],
        ["Model", "Logistic regression (class_weight=balanced); one model per tag for tags."],
        ["Splits", "Random 80/20, and a group split: paraphrase groups (TF-IDF similarity "
                   ">= 0.5) stay entirely on one side - the honest score for new tickets."],
        ["Baseline", "Always predict the most common class (tags: the most common tags)."],
    ], [3 * cm, 13 * cm]))

    # --- 2. learnability -------------------------------------------------------
    add(PageBreak())
    add(Paragraph("2. What can be learned?", H1))
    add(img(grouped_bars(
        [r["target"] for r in rows],
        [("baseline", [r["baseline"] for r in rows], BASELINE_GREY),
         ("embeddings", [r["emb_group"] for r in rows], BLUE),
         ("TF-IDF", [r["tf_group"] for r in rows], ORANGE)],
        "Score on new tickets (group split)",
        "accuracy; micro-F1 for tags; topic = rule topic from type + tags", tmp, "learn")))
    trows = [["Target", "Classes", "Baseline", "Embeddings", "TF-IDF", "Verdict", "Used"]]
    for r in rows:
        trows.append([r["target"], str(r["classes"]), pct(r["baseline"]), pct(r["emb_group"]),
                      pct(r["tf_group"]), r["verdict"], r["used"]])
    add(table(trows, [2 * cm, 1.6 * cm, 1.9 * cm, 2.2 * cm, 1.9 * cm, 3 * cm, 3.4 * cm]))
    add(Paragraph("Verdict: best score minus baseline >= 15 points = learnable, >= 5 = weakly "
                  "learnable, otherwise not learnable.", SMALL))

    # --- 3. near-duplicates ----------------------------------------------------
    add(PageBreak())
    add(Paragraph("3. The near-duplicate effect", H1))
    add(Paragraph(
        f"{pct(rep['share_with_twin'])} of the training tickets have a paraphrase in the dataset "
        "(often only a word or two different, with the same labels). A random split tests on "
        "paraphrases of training tickets and inflates the score; the group split does not.", BODY))
    add(img(grouped_bars(
        [r["target"] for r in rows],
        [("random split", [r["tf_random"] for r in rows], ORANGE),
         ("group split (new tickets)", [r["tf_group"] for r in rows], BLUE)],
        "TF-IDF: random split vs. group split",
        "the gap is the part of the score that came from memorising paraphrases", tmp, "dup_tf")))
    infl = max(rows, key=lambda r: r["tf_random"] - r["tf_group"])
    add(Paragraph(
        f"Largest inflation: <b>{infl['target']}</b>, {pct(infl['tf_random'])} on a random split "
        f"vs. {pct(infl['tf_group'])} on new tickets.", NOTE))

    # --- 4. the topic classifier -----------------------------------------------
    add(PageBreak())
    add(Paragraph("4. The topic classifier (used by the agent)", H1))
    via = rep["topic_via_type_tags"]
    add(Paragraph(
        "Two ways to get topics from the learnable labels were compared on new tickets (group "
        f"split, TF-IDF): <b>direct</b> - learn the rule topic from the text "
        f"({pct(rows[0]['tf_group'])} accuracy) - and <b>via type + tags</b> - predict both, then "
        f"apply the rule ({pct(via['accuracy'])}, macro-F1 {via['macro_f1']:.2f}). They are about "
        "equal, so the simpler direct model is used: TF-IDF + logistic regression, saved as "
        "models/topic_clf.joblib.", BODY))
    add(Paragraph(f"On the balanced TEST set (balanced, never seen in training): "
                  f"accuracy <b>{pct(topic_test['accuracy'])}</b>, macro-F1 "
                  f"<b>{topic_test['macro_f1']:.2f}</b>.", BODY))
    add(img(per_class_chart(topic_test["per_class_f1"], "F1 per topic on TEST", tmp, "f1_topic")))
    short = [t.split(" /")[0] for t in config.TOPICS]
    cm_df = pd.DataFrame(topic_test["confusion"], index=short, columns=short)
    add(img(heatmap(cm_df, "Rule topic (rows) vs. classifier (columns) on TEST", "classifier",
                    "rule topic", tmp, "cm_topic", width=5.2), width_cm=11))
    add(KeepTogether([
        img(confidence_chart(topic_test["confidence_table"], topic_test["accuracy"],
                             "Accuracy when the classifier is confident", tmp, "conf")),
        Paragraph("This curve sets TOPIC_CLF_CONFIDENCE in config.py: above it the agent trusts "
                  "the classifier, below it the LLM decides between the classifier's top two "
                  "topics.", SMALL)]))

    # --- 5. details for type and tags --------------------------------------------
    for name in ["type", "tags"]:
        t = targets[name]
        res = t["results"]["group/tfidf"]
        add(PageBreak())
        add(Paragraph(f"5. {name.capitalize()} - the learnable input of the rule", H1))
        dist = ", ".join(f"{k}: {v:,}" for k, v in list(t["distribution"].items())[:10])
        add(Paragraph(safe(f"Label distribution: {dist}"), SMALL))
        add(img(per_class_chart(res["per_class_f1"], f"F1 per class ({name}, TF-IDF, new tickets)",
                                tmp, f"f1_{name}")))

    # --- 6. conclusions --------------------------------------------------------
    add(PageBreak())
    add(Paragraph("6. Conclusions", H1))
    for r in rows:
        add(Paragraph(safe(f"{r['target']}: {r['verdict']} - {pct(r['baseline'])} baseline, "
                           f"{pct(max(r['emb_group'], r['tf_group']))} best on new tickets."), BODY))
    add(Spacer(1, 4))
    add(Paragraph(
        "Labels that describe what kind of ticket it is (type) and what it mentions (tags) are "
        "consistent and learnable; team decisions (priority, queue) are not. The useful model is "
        "therefore the topic classifier trained on the rule topics. No urgency or queue model is "
        "used.", BODY))

    OUT_PDF.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                            title="Ticket Triage Agent - ML Analysis")
    doc.build(story)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
