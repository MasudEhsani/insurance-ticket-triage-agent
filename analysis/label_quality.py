# analysis/label_quality.py
# How reliable are the dataset's priority (urgency) labels?
#
# Three checks. If the labels were random, then
#   1) paraphrase twins would often have different labels,
#   2) a classifier would do no better on the real labels than on shuffled ones,
#   3) emergency words would appear equally often in Low, Medium and High tickets.
# Plus: examples of clear contradictions.
#
# Result on this dataset: the labels are NOT random, but noisy - so they are used
# as a rough reference, not as a target to optimise the agent on.
#
# Run from the main project folder:   python -m analysis.label_quality

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

import config
from analysis.duplicates import near_duplicate_groups, tfidf_features
from ticket_agent.data_clean_load import load_tickets

LEVELS = config.URGENCY_LEVELS
WORDS = ["data loss", "outage", "critical", "urgent", "inquiry", "information about", "feedback"]


def share_by_level(labels: pd.Series) -> str:
    s = labels.value_counts(normalize=True).reindex(LEVELS).fillna(0)
    return "  ".join(f"{lvl} {v:4.0%}" for lvl, v in s.items())


def main():
    t = load_tickets(config.DATA_PATH, config.LANGUAGE, n=10**9, seed=config.RANDOM_SEED,
                     stratify=False).reset_index(drop=True)
    t["y"] = t["priority"].str.capitalize()
    print(f"{len(t):,} English tickets   labels: {share_by_level(t['y'])}")

    X = tfidf_features(t["text"])
    groups, stats = near_duplicate_groups(t["text"].tolist(), X)
    t["g"] = groups

    # 1) do paraphrase twins share their label? ----------------------------
    same = []
    for _, d in t[t.groupby("g")["g"].transform("size") > 1].groupby("g"):
        ys = d["y"].to_numpy()
        same += [ys[i] == ys[j] for i in range(len(ys)) for j in range(i + 1, len(ys))]
    chance = float((t["y"].value_counts(normalize=True) ** 2).sum())
    print(f"\n1) Twin pairs with the same priority: {np.mean(same):.0%} "
          f"(if labels were random: {chance:.0%})")

    # 2) real labels vs. shuffled labels (group split = new tickets) -------
    rng = np.random.default_rng(config.RANDOM_SEED)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_SEED)
                  .split(X, groups=groups))

    def accuracy(y):
        clf = LogisticRegression(max_iter=3000, C=4, class_weight="balanced").fit(X[tr], y[tr])
        return (clf.predict(X[te]) == y[te]).mean()

    real = t["y"].to_numpy()
    per_group = pd.Series(real).groupby(groups).first()          # one label per twin group
    shuffled = pd.Series(rng.permutation(per_group.to_numpy()), index=per_group.index)
    baseline = pd.Series(real[te]).value_counts(normalize=True).iloc[0]
    print(f"2) Accuracy on new tickets: real labels {accuracy(real):.1%} | "
          f"shuffled labels {accuracy(shuffled.loc[groups].to_numpy()):.1%} | "
          f"always the most common {baseline:.1%}")

    # 3) do words point to the right level? --------------------------------
    print(f"3) Label shares when a word appears (all tickets: {share_by_level(t['y'])})")
    for w in WORDS:
        m = t["text"].str.contains(w, case=False, regex=False)
        print(f"   {w!r:22} {share_by_level(t.loc[m, 'y'])}   (n={int(m.sum())})")

    # 4) contradictions ----------------------------------------------------
    emergency = (t["text"].str.contains(r"\b(?:critical|urgent)\b", case=False, regex=True)
                 & t["text"].str.contains(r"\b(?:outage|down|data loss|breach)\b", case=False,
                                          regex=True))
    print(f"4) Tickets saying critical/urgent AND outage/down/data loss/breach: "
          f"{int(emergency.sum())} -> {share_by_level(t.loc[emergency, 'y'])}")
    for text in t.loc[emergency & (t["y"] == "Low"), "text"].head(2):
        print("   labelled Low:", text.replace("\n", " ")[:200], "...")

    print("\nConclusion: not random (twins agree, emergency words skew to High, the model "
          "beats shuffled labels) but noisy (weak gain over the baseline, clear contradictions).")


if __name__ == "__main__":
    main()
