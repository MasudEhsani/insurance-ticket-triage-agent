# extras/prompt_optimization/topic_experiment.py   (EXTRA)
# Shared by optimize_topic_prompt.py and compare_topic.py:
#   - running each topic method over a set of tickets
#   - the metrics
# The sets themselves (DEV / VAL / TEST, labelled by the relabeling rule) come
# from extras/splits.py, so the topic classifier and the optimiser use exactly
# the same TEST tickets and never see them or their paraphrases before.

import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from config import TOPICS
from ticket_agent.tools.topic import embedding_topics, llm_topic


def run_prompt(prompt: str, df: pd.DataFrame, desc: str = "") -> pd.DataFrame:
    """LLM with this prompt, choosing among all topics. Adds columns pred, reason."""
    preds, reasons = [], []
    start = time.time()
    for k, text in enumerate(df["text"], 1):
        r = llm_topic(text, prompt=prompt)
        preds.append(r["topic"])                       # None if the answer was invalid
        reasons.append(r["reason"])
        if k % 10 == 0 or k == len(df):
            print(f"    {desc} {k}/{len(df)} ({time.time() - start:.0f} s)", flush=True)
    return df.assign(pred=preds, reason=reasons)


def run_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    ranked = embedding_topics(df["text"].tolist())
    return df.assign(pred=[r["topic"] for r in ranked],
                     reason=[f"embedding {r['score']}" for r in ranked])


def run_classifier(df: pd.DataFrame) -> pd.DataFrame:
    from extras.ml import topic_model
    if not topic_model.is_available():
        raise FileNotFoundError("Topic classifier not found - run: python -m extras.ml.train_models")
    out = [topic_model.predict_topic(t) for t in df["text"]]
    return df.assign(pred=[o["topic"] for o in out],
                     reason=[f"classifier p={o['probability']}" for o in out])


def metrics(labels, preds) -> dict:
    """Invalid answers (None) count as wrong."""
    labels = np.asarray(labels, dtype=object)
    preds = np.asarray([p if p in TOPICS else "Invalid" for p in preds], dtype=object)
    return {
        "macro_f1": round(float(f1_score(labels, preds, labels=TOPICS, average="macro",
                                         zero_division=0)), 3),
        "accuracy": round(float((labels == preds).mean()), 3),
        "per_topic_f1": {t: round(float(f), 3) for t, f in zip(
            TOPICS, f1_score(labels, preds, labels=TOPICS, average=None, zero_division=0))},
        "invalid": int((preds == "Invalid").sum()),
        "n": int(len(labels)),
        "confusion": confusion_matrix(labels, preds, labels=TOPICS).tolist(),
    }


def confusion_text(m: dict) -> str:
    """Confusion matrix as text, for the optimiser and the console."""
    short = [t.split(" /")[0] for t in TOPICS]
    rows = ["label \\ answer      " + " ".join(f"{s:>10}" for s in short)]
    for name, row in zip(short, m["confusion"]):
        rows.append(f"{name:19} " + " ".join(f"{v:10d}" for v in row))
    return "\n".join(rows)
