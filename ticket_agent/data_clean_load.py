# ticket_agent/data_clean_load.py
# Everything about getting tickets ready for the agent:
#   1) text cleaning   2) loading + filtering + sampling the CSV
#
# Cleaning steps are based on what explore.py found in the data:
#   - 740 English bodies contain a literal "\n" (backslash + n) as text
#   - <br> is the only HTML tag in the data
#   - placeholders like <tel_num>, <acc_num> are KEPT: the LLM understands them
#   - 16% of subjects are empty
import re

import pandas as pd

REQUIRED = {"subject", "body", "language"}
EVAL_COLUMNS = ["queue", "priority", "type"]   # labels: evaluation only, never input


# ---------------------------------------------------------------------------
# 1) Text cleaning
# ---------------------------------------------------------------------------
def clean_text(text) -> str:
    """Light cleaning. Returns '' for missing values (NaN subjects)."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\\n", " ")                       # literal "\n" text
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)   # <br>, <br/>, <br />
    text = re.sub(r"\s+", " ", text)                      # collapse whitespace
    return text.strip()


def build_ticket_text(subject, body) -> str:
    """Combine subject and body. If one is empty, use only the other."""
    subject, body = clean_text(subject), clean_text(body)
    if subject and body:
        return f"Subject: {subject}\nMessage: {body}"
    return body or subject


def make_snippet(text: str, max_len: int = 800) -> str:
    """Short one-line preview for the output file and console."""
    text = text.replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


# ---------------------------------------------------------------------------
# 2) Loading
# ---------------------------------------------------------------------------
def load_tickets(path, language="en", n=300, seed=42, stratify=True) -> pd.DataFrame:
    """Load one CSV and return a clean, reproducible sample of tickets."""
    df = pd.read_csv(path)

    # schema check: fail early with a clear message for unsupported files
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; "
                         "use aa_dataset-tickets-multi-lang-5-2-50-version.csv")

    df = df.reset_index().rename(columns={"index": "ticket_id"})  # row number = ID

    # language filter
    df = df[df["language"] == language]
    if df.empty:                                  # e.g. the German-only files
        raise ValueError(f"No '{language}' tickets in {path}")

    # the text the agent reads (subject + body, cleaned)
    df["text"] = [build_ticket_text(s, b) for s, b in zip(df["subject"], df["body"])]

    # drop empty + duplicate texts
    df = df[df["text"].str.len() > 0].drop_duplicates(subset="text")

    # reproducible subset; stratified by queue so every kind of ticket appears
    n = min(n, len(df))
    if stratify and "queue" in df.columns:
        picked = df.groupby("queue").sample(frac=n / len(df), random_state=seed)
        if len(picked) < n:                       # rounding per queue can give a few too few
            rest = df.drop(picked.index).sample(n - len(picked), random_state=seed)
            picked = pd.concat([picked, rest])
        df = picked.sample(n=n, random_state=seed)   # exactly n rows, shuffled
    else:
        df = df.sample(n=n, random_state=seed)

    keep = ["ticket_id", "text"] + [c for c in EVAL_COLUMNS if c in df.columns]
    return df[keep].reset_index(drop=True)
