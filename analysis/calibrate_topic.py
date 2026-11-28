# analysis/calibrate_topic.py
# Helps choose TOPIC_GAP_THRESHOLD in config.py, using embeddings only (no LLM, fast).
#
# Gap = best embedding score - second-best score. A large gap means the
# embeddings are sure. For each possible threshold this script shows:
#   - how many tickets the embeddings would handle alone (no LLM call)
#   - how often those embedding answers agree with the rule topic (type + tags)
#     (labels derived by the relabeling rule in analysis/topic_rule.py)
#
# Run from the main project folder:   python -m analysis.calibrate_topic
# Optional:                           python -m analysis.calibrate_topic --n 1000

import argparse

import numpy as np
import pandas as pd

import config
from analysis.topic_rule import add_rule_topic
from ticket_agent.data_clean_load import load_tickets
from ticket_agent.tools.topic import embedding_topics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config.SAMPLE_SIZE)
    args = parser.parse_args()

    tickets = load_tickets(config.DATA_PATH, config.LANGUAGE, args.n, config.RANDOM_SEED)
    print(f"Embedding {len(tickets)} tickets ...")
    ranked = embedding_topics(tickets["text"].tolist())

    df = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "queue": tickets["queue"],
        "rule_topic": add_rule_topic(tickets)["rule_topic"],
        "emb_topic": [r["topic"] for r in ranked],
        "emb_score": [r["score"] for r in ranked],
        "second_topic": [r["second_topic"] for r in ranked],
        "gap": [r["gap"] for r in ranked],
        "text": tickets["text"],
    })
    df["agrees"] = df["emb_topic"] == df["rule_topic"]

    print("\n=== Gap distribution ===")
    print(df["gap"].describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())

    print("\n=== Embedding topics ===")
    print(df["emb_topic"].value_counts().to_string())

    print("\n=== Embedding topic vs rule topic (rows: rule topic) ===")
    print(pd.crosstab(df["rule_topic"], df["emb_topic"]).to_string())

    print("\n=== Choosing the threshold ===")
    print("threshold | handled by embeddings | agreement there | agreement in rest (-> LLM)")
    for t in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]:
        sure = df["gap"] >= t
        agree_sure = df.loc[sure, "agrees"].mean() if sure.any() else np.nan
        agree_rest = df.loc[~sure, "agrees"].mean() if (~sure).any() else np.nan
        print(f"   {t:4.2f}   | {sure.mean():6.0%} ({sure.sum():4d})        "
              f"| {agree_sure:6.0%}          | {agree_rest:6.0%}")

    print("\nHow to read it: pick the threshold where 'agreement there' is clearly higher")
    print("than 'agreement in rest' while embeddings still handle a large share.")
    print("Set it as TOPIC_GAP_THRESHOLD in config.py.")

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    out = config.OUTPUT_DIR / "topic_calibration.csv"
    df.sort_values("gap").to_csv(out, index=False)
    print(f"\nSaved per-ticket details to {out} (smallest gap first - the unsure ones)")


if __name__ == "__main__":
    main()
