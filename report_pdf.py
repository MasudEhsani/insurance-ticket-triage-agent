# report_pdf.py
# Turns the numbers computed by evaluate.py into outputs/test_<n>_<mode>_evaluation_report.pdf
# (charts with matplotlib, layout with reportlab). Not meant to be run directly.

import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")                                   # no window, just files
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------
BLUE = "#257de0"          # the one series colour (single-series charts)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
ACCENT = colors.HexColor("#1F4E79")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False,
})

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, textColor=ACCENT,
                    spaceBefore=4, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, textColor=ACCENT,
                    spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("B", parent=ss["Normal"], fontSize=9.5, leading=13, spaceAfter=4)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.3, leading=11, textColor=colors.HexColor(TEXT_2))
CELL = ParagraphStyle("C", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
NOTE = ParagraphStyle("N", parent=BODY, backColor=colors.HexColor("#FFF8E1"),
                      borderColor=colors.HexColor("#F0C36D"), borderWidth=0.6,
                      borderPadding=5, leftIndent=5, rightIndent=5, spaceBefore=4, spaceAfter=8)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=20, textColor=ACCENT, spaceAfter=2)
KPI_NUM = ParagraphStyle("KN", parent=BODY, fontSize=18, leading=21, alignment=1, textColor=ACCENT)
KPI_LBL = ParagraphStyle("KL", parent=SMALL, alignment=1)


def safe(text, max_len=None) -> str:
    """Text that reportlab's built-in fonts can print (no black boxes, no broken markup)."""
    text = str(text)
    if max_len and len(text) > max_len:
        text = text[: max_len - 3] + "..."
    text = text.encode("cp1252", errors="replace").decode("cp1252")
    return escape(text)


def pct(x) -> str:
    return f"{x:.0%}"


# ---------------------------------------------------------------------------
# Charts (each saved as a PNG and placed in the PDF)
# ---------------------------------------------------------------------------
def _save(fig, folder: Path, name: str) -> Path:
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def bar_chart(counts, title, folder, name, total=None):
    """Horizontal bars, largest on top, value + share at the end of each bar."""
    counts = counts.sort_values()
    total = total or counts.sum()
    fig, ax = plt.subplots(figsize=(6.2, 0.36 * len(counts) + 0.7))
    ax.barh(counts.index, counts.values, color=BLUE, height=0.62)
    for y, v in enumerate(counts.values):
        ax.text(v + total * 0.01, y, f"{v}  ({v / total:.0%})", va="center",
                color=TEXT_2, fontsize=8)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return _save(fig, folder, name)


def agreement_chart(rows, baseline, baseline_label, title, folder, name):
    """Agreement per method as bars, with the baseline as a dashed reference line."""
    rows = list(reversed(rows))                          # ALL on top
    labels = [f"{n_}  (n={n})" for n_, n, _ in rows]
    values = [acc for _, _, acc in rows]
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 0.9))
    ax.barh(labels, values, color=BLUE, height=0.58)
    for y, v in enumerate(values):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", color=TEXT, fontsize=8.5)
    ax.axvline(baseline, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{title}\n", loc="left", fontsize=10, color=TEXT)
    ax.text(0, 1.02, f"dashed line = baseline (always '{baseline_label}'): {baseline:.0%}",
            transform=ax.transAxes, color=TEXT_2, fontsize=7.5)
    return _save(fig, folder, name)


def heatmap(table, title, xlabel, ylabel, folder, name, width=6.2):
    """Counts as a single-hue (blue) heatmap with the numbers written in the cells."""
    fig, ax = plt.subplots(figsize=(width, 0.38 * len(table) + 1.4))
    im = ax.imshow(table.values, cmap="Blues", aspect="auto")
    vmax = table.values.max() or 1
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > vmax * 0.55 else TEXT)
    ax.set_xticks(range(table.shape[1]))
    if table.shape[1] > 6:                               # many columns -> rotate labels
        ax.set_xticklabels(table.columns, fontsize=7, rotation=40, ha="right")
    else:
        ax.set_xticklabels([c.replace(" / ", "/\n") for c in table.columns], fontsize=7.5)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    return _save(fig, folder, name)


def img(path, width_cm=16):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    width = width_cm * cm
    return Image(str(path), width=width, height=width * h / w)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table(rows, widths, header=True):
    data = [[Paragraph(safe(c) if not str(c).startswith("<b>") else str(c), CELL) for c in r]
            for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9ced6")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")))
    t.setStyle(TableStyle(style))
    return t


def kpi_row(items):
    """A row of big numbers with labels underneath."""
    cells = [[Paragraph(v, KPI_NUM) for v, _ in items],
             [Paragraph(safe(lbl), KPI_LBL) for _, lbl in items]]
    t = Table(cells, colWidths=[16 * cm / len(items)] * len(items))
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#c9ced6")),
        ("LINEAFTER", (0, 0), (-2, -1), 0.5, colors.HexColor("#c9ced6")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F7FB")),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def build_pdf(r: dict, out_path: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="eval_charts_"))
    m, b, ur, tr, mr = r["meta"], r["behaviour"], r["urgency_eval"], r["topic_eval"], r["manual"]
    story = []
    add = story.append

    # --- title + key numbers ------------------------------------------------
    add(Paragraph("Ticket Triage Agent: Evaluation Report", TITLE))
    add(Paragraph(safe(f"{m['date']}  |  {m['tickets']} tickets  |  LLM {m['llm_model']}  |  "
                       f"embeddings {m['embed_model'].split('/')[-1]}  |  "
                       f"topic gap threshold {m['topic_gap_threshold']}"), SMALL))
    add(Spacer(1, 8))
    add(kpi_row([
        (str(m["tickets"]), "tickets triaged"),
        (pct(b["needs_info"]), "need more information"),
        (pct(b["escalated"]), "escalated to a supervisor"),
        (f"{b['llm_calls']:.1f}", "LLM calls per ticket"),
        (str(m["errors"]), "errors"),
    ]))
    add(Spacer(1, 6))
    add(Paragraph(
        "There are no insurance ground-truth labels. This report therefore checks the agent "
        "from three sides: <b>what it did</b> (which tools decided), <b>agreement with the "
        "dataset's own IT labels</b> (a rough reference, always compared with a baseline), "
        "and a <b>manual review</b> of 30 random tickets.", BODY))

    sep = r.get("separation", {})
    if sep.get("available"):
        ok = not (sep["exact"] or sep["paraphrases"])
        add(Paragraph((                                  # numbers only, so no escaping needed
            f"<b>Separation from classifier training:</b> {sep['exact']} of {sep['tickets']} tickets "
            f"were in the training data, and {sep['paraphrases']} have a paraphrase there "
            f"(cosine &gt;= {sep['threshold']}; closest training ticket: median "
            f"{sep['median_similarity']}, highest {sep['max_similarity']}). "
            + ("The topic results below are measured on unseen tickets."
               if ok else "<b>Warning:</b> topic results on these tickets are optimistic.")
            + " Ticket ids: models/topic_splits.json and trained_ids in models/topic_clf.joblib."),
            BODY))

    # --- 1. behaviour --------------------------------------------------------
    add(Paragraph("1. Agent behaviour", H1))
    add(Paragraph("Which method made each decision (taken from the trace column):", BODY))
    rows = [["Step", "Decided by", "Tickets", "Share"]]
    for step, key in [("Topic", "topic_by"), ("Urgency", "urgency_by"), ("Next action", "router_by")]:
        for i, (name, n) in enumerate(b[key].items()):
            rows.append([step if i == 0 else "", name, str(n), pct(n / m["tickets"])])
    add(table(rows, [3 * cm, 6 * cm, 2.5 * cm, 2.5 * cm]))
    add(Paragraph("<i>embedding</i> = decided by embeddings alone (no LLM call); "
                  "<i>embedding-&gt;llm</i> = embeddings unsure, LLM chose between the top 2; "
                  "<i>llm_failed</i> = invalid LLM answer, safe fallback used; "
                  "<i>+rules</i> = urgency raised by the keyword safety net.", SMALL))
    add(Paragraph("Results distribution", H2))
    add(img(bar_chart(b["topic"], "Topic", tmp, "topic")))
    add(img(bar_chart(b["urgency"], "Urgency", tmp, "urgency")))
    add(img(bar_chart(b["action"], "Next action", tmp, "action")))

    # --- 2a. urgency ---------------------------------------------------------
    add(PageBreak())
    add(Paragraph("2. Agreement with the dataset labels", H1))
    add(Paragraph(
        "The dataset's <i>priority</i> labels are noisy (analysis/label_quality.py), so "
        "agreement with them is a rough reference: compare it with the baseline, not with 100%. "
        "Topics are compared with the rule topic from the dataset's type + tags "
        "(analysis/topic_rule.py), a more reliable reference.", NOTE))
    add(Paragraph("2a. Urgency vs. dataset priority", H2))
    add(img(agreement_chart(ur["rows"], ur["baseline"], ur["baseline_label"],
                            "Agreement of urgency with dataset priority", tmp, "urg_agree")))
    add(table([["Within one level", "Opposite (Low vs. High)", "Agent MORE urgent", "Agent LESS urgent"],
               [pct(ur["within_one"]), pct(ur["opposite"]), pct(ur["more_urgent"]),
                pct(ur["less_urgent"])]], [4 * cm] * 4))
    add(Spacer(1, 4))
    add(img(heatmap(ur["confusion"], "Dataset priority (rows) vs. agent urgency (columns)",
                    "agent urgency", "dataset priority", tmp, "urg_cm", width=4.8), width_cm=11))
    if ur["less_urgent"] > ur["more_urgent"]:
        add(Paragraph(
            f"The agent rates tickets <b>less urgent</b> than the label more often "
            f"({pct(ur['less_urgent'])}) than more urgent ({pct(ur['more_urgent'])}). "
            "Missing urgent tickets is the riskier error, so this is worth a closer look "
            "(urgency prompt, keyword safety net).", BODY))

    # --- 2b. topic -----------------------------------------------------------
    add(PageBreak())
    add(Paragraph("2b. Topic vs. rule topic (dataset type + tags)", H2))
    add(Paragraph("Reference: the relabeling rule in analysis/topic_rule.py turns the dataset's "
                  "consistent labels (type and tags) into one of the six topics.", SMALL))
    add(img(agreement_chart(tr["rows"], tr["baseline"], tr["baseline_label"],
                            "Agreement of topic with the rule topic", tmp, "top_agree")))
    add(img(heatmap(tr["crosstab"], "Rule topic (rows) vs. agent topic (columns)",
                    "agent topic", "rule topic", tmp, "top_cm")))

    # --- 3. manual review ----------------------------------------------------
    add(PageBreak())
    add(Paragraph("3. Manual review", H1))
    if mr["status"] == "filled":
        add(Paragraph(f"{mr['rows']} randomly chosen tickets were checked by hand.", BODY))
        rows = [["Decision", "Correct", "Reviewed", "Accuracy"]]
        for col, (yes, n) in mr["scores"].items():
            rows.append([col.replace("_ok", ""), str(yes), str(n), pct(yes / n) if n else "-"])
        add(table(rows, [4 * cm, 3 * cm, 3 * cm, 3 * cm]))
        if mr.get("comments"):
            add(Paragraph("Reviewer comments:", H2))
            for c in mr["comments"]:
                add(Paragraph("- " + safe(c, 300), BODY))
    else:
        add(Paragraph(
            f"Not filled in yet. Open <b>{safe(mr['path'].name)}</b> in the outputs folder, "
            "read each ticket and enter <b>y</b> or <b>n</b> (or a check mark / cross) in "
            "missing_info_ok, topic_ok, urgency_ok and action_ok. Then run <b>python evaluate.py</b> again: your answers are kept and "
            "their accuracy appears here.", NOTE))

    # --- 4. examples ---------------------------------------------------------
    add(Paragraph("4. Example decisions", H1))
    for _, e in r["examples"].iterrows():
        block = [
            Paragraph(f"<b>Ticket {e['ticket_id']}</b>", BODY),
            Paragraph(safe(e["full_text"], 450), SMALL),
            table([["Topic", "Urgency", "Next action"],
                   [e["topic"], e["urgency"], e["next_action"]]],
                  [5 * cm, 3 * cm, 8 * cm]),
            Paragraph("<b>Notes:</b> " + safe(e["notes"], 400), SMALL),
            Paragraph("<b>Trace:</b> " + safe(e["trace"]), SMALL),
            Spacer(1, 8),
        ]
        add(KeepTogether(block))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.1 * cm, f"Ticket Triage Agent - evaluation of {m['dataset']}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                            title="Ticket Triage Agent - Evaluation Report")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out_path
