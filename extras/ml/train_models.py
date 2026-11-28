# extras/ml/train_models.py   (EXTRA: supervised learning)
#
# 1. Learnability check - which dataset labels can be learned from the text?
#      type, tags, priority, queue       (evaluated only, no model is saved)
# 2. The useful model - a TOPIC classifier:
#      label = rule topic from type + tags (analysis/topic_rule.py)
#      model = TF-IDF + logistic regression   ->  models/topic_clf.joblib
#    The agent uses it in the topic step (TOPIC_MODE = "classifier").
#    For comparison: predicting type + tags first and then applying the rule.
#
# Honest evaluation:
#   - training uses only extras/splits.py's training_pool: the agent's evaluation
#     sample, the TEST/DEV/VAL sets and ALL their paraphrase twins are excluded
#   - learnability is measured with a GROUP split (paraphrase groups never cross
#     train/test); a random split is run too, to show how much paraphrases inflate
#   - the saved topic classifier is finally scored on the balanced TEST set
#
# Run from the main project folder:   python -m extras.ml.train_models
# Then:                               python -m extras.ml.ml_analysis   (PDF report)

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

import config
from analysis.topic_rule import topic_from_type_and_tags
from extras.splits import all_tickets, get_splits, tickets_for
from ticket_agent.embeddings import embed

MODELS_DIR = config.PROJECT_ROOT / "models"
CACHE = MODELS_DIR / "embeddings_cache.npz"
REPORT = MODELS_DIR / "training_report.json"
SEED = config.RANDOM_SEED
TOP_TAGS = 20

#            label column    kind      saved?
TARGETS = {
    "topic": ("rule_topic", "single", True),     # the useful one
    "type": ("type", "single", False),
    "tags": ("tags", "multi", False),
    "priority": ("priority", "single", False),
    "queue": ("queue", "single", False),
}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def tfidf():
    return TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True)


def classifier(kind, c):
    base = LogisticRegression(max_iter=3000, C=c, class_weight="balanced")
    return OneVsRestClassifier(base) if kind == "multi" else base


def embeddings_with_cache(data: pd.DataFrame) -> np.ndarray:
    ids = data["ticket_id"].to_numpy()
    if CACHE.exists():
        cache = np.load(CACHE, allow_pickle=True)
        if str(cache["model"]) == config.EMBED_MODEL and np.array_equal(cache["ids"], ids):
            print("Embeddings: loaded from cache")
            return cache["vectors"]
    print(f"Embeddings: computing for {len(data):,} tickets (cached afterwards) ...")
    start = time.time()
    vectors = embed(data["text"].tolist(), show_progress=True)
    np.savez_compressed(CACHE, ids=ids, vectors=vectors, model=config.EMBED_MODEL)
    print(f"  done in {time.time() - start:.0f} s")
    return vectors


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def single_metrics(y_train, y_test, pred, classes) -> dict:
    majority = pd.Series(y_train).value_counts().index[0]
    return {
        "baseline_label": str(majority),
        "baseline": round(float((y_test == majority).mean()), 3),
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "macro_f1": round(float(f1_score(y_test, pred, labels=classes, average="macro",
                                         zero_division=0)), 3),
        "per_class_f1": {str(c): round(float(f), 3) for c, f in zip(
            classes, f1_score(y_test, pred, labels=classes, average=None, zero_division=0))},
        "confusion": confusion_matrix(y_test, pred, labels=classes).tolist(),
    }


def multi_metrics(Y_train, Y_test, P, classes) -> dict:
    k = max(1, int(round(Y_train.sum(axis=1).mean())))          # baseline: k most common tags
    B = np.zeros_like(Y_test)
    B[:, np.argsort(Y_train.sum(axis=0))[::-1][:k]] = 1
    return {
        "baseline_label": f"always the {k} most common tags",
        "baseline": round(float(f1_score(Y_test, B, average="micro", zero_division=0)), 3),
        "accuracy": None,
        "micro_f1": round(float(f1_score(Y_test, P, average="micro", zero_division=0)), 3),
        "macro_f1": round(float(f1_score(Y_test, P, average="macro", zero_division=0)), 3),
        "per_class_f1": {t: round(float(f), 3) for t, f in zip(
            classes, f1_score(Y_test, P, average=None, zero_division=0))},
    }


def labels_for(name, data):
    column, kind, _ = TARGETS[name]
    if kind == "single":
        y = data[column].astype(str).to_numpy()
        order = config.TOPICS if name == "topic" else sorted(pd.unique(y))
        classes = [c for c in order if c in set(y)]
        return y, classes, pd.Series(y).value_counts().to_dict()
    counts = pd.Series([t for ts in data["tags"] for t in ts]).value_counts()
    classes = counts.index[:TOP_TAGS].tolist()
    y = MultiLabelBinarizer(classes=classes).fit_transform(
        data["tags"].apply(lambda ts: [t for t in ts if t in classes]))
    return y, classes, counts.iloc[:TOP_TAGS].to_dict()


def learnability(name, data, emb, splits) -> dict:
    """Score one target with both splits and both feature types."""
    _, kind, _ = TARGETS[name]
    y, classes, dist = labels_for(name, data)
    texts = data["text"].to_numpy()
    results = {}
    for split_name, (tr, te) in splits.items():
        for feat in ["embeddings", "tfidf"]:
            if feat == "embeddings":
                model = classifier(kind, 1.0).fit(emb[tr], y[tr])
                pred = model.predict(emb[te])
            else:                                   # TF-IDF fitted on the train part only
                model = make_pipeline(tfidf(), classifier(kind, 4.0)).fit(texts[tr], y[tr])
                pred = model.predict(texts[te])
            res = (single_metrics(y[tr], y[te], pred, classes) if kind == "single"
                   else multi_metrics(y[tr], y[te], pred, classes))
            res.update({"n_train": int(len(tr)), "n_test": int(len(te))})
            results[f"{split_name}/{feat}"] = res
            score = res["accuracy"] if kind == "single" else res["micro_f1"]
            print(f"  {split_name:6} split, {feat:10}: {score:.1%} (baseline {res['baseline']:.1%})")
    return {"kind": kind, "column": TARGETS[name][0], "classes": classes,
            "distribution": {str(k): int(v) for k, v in dist.items()},
            "saved": TARGETS[name][2], "results": results}


def via_type_and_tags(data, splits) -> dict:
    """Alternative topic route: predict type and tags from text, then apply the rule."""
    tr, te = splits["group"]
    texts = data["text"].to_numpy()
    type_model = make_pipeline(tfidf(), classifier("single", 4.0)).fit(
        texts[tr], data["type"].to_numpy()[tr])
    tag_classes = sorted({t for ts in data["tags"] for t in ts})
    mlb = MultiLabelBinarizer(classes=tag_classes)
    Y = mlb.fit_transform(data["tags"])
    keep = Y[tr].sum(axis=0) >= 20                       # tags with enough examples
    tag_model = make_pipeline(tfidf(), classifier("multi", 4.0)).fit(texts[tr], Y[tr][:, keep])
    kept = np.array(tag_classes)[keep]
    tags_pred = [set(kept[row.astype(bool)]) for row in tag_model.predict(texts[te])]
    pred = np.array([topic_from_type_and_tags(t, g)
                     for t, g in zip(type_model.predict(texts[te]), tags_pred)])
    y = data["rule_topic"].to_numpy()
    return single_metrics(y[tr], y[te], pred, config.TOPICS)


def confidence_table(proba, pred, y) -> list:
    top = proba.max(axis=1)
    rows = []
    for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = top >= t
        rows.append({"threshold": t, "coverage": round(float(m.mean()), 3),
                     "accuracy": round(float((pred[m] == y[m]).mean()), 3) if m.any() else None})
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    MODELS_DIR.mkdir(exist_ok=True)
    splits_info = get_splits()
    everything = all_tickets()
    data = everything[everything["ticket_id"].isin(set(splits_info["training_pool"]))].reset_index(drop=True)
    data["priority"] = data["priority"].str.capitalize()
    print(f"Training pool: {len(data):,} tickets (evaluation sample, TEST/DEV/VAL and all "
          f"their paraphrase twins excluded)")

    idx = np.arange(len(data))
    splits = {"random": train_test_split(idx, test_size=0.2, random_state=SEED),
              "group": next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                            .split(idx, groups=data["group"]))}
    emb = embeddings_with_cache(data)

    report = {"dataset": config.DATA_PATH.name, "embed_model": config.EMBED_MODEL,
              "n_tickets": int(len(data)), "excluded_eval_sample": len(splits_info["eval_sample"]),
              "share_with_twin": round(float((data.groupby("group")["group"].transform("size") > 1)
                                             .mean()), 3),
              "targets": {}}
    for name in TARGETS:
        print(f"\n=== {name} ===")
        report["targets"][name] = learnability(name, data, emb, splits)

    print("\n=== topic via predicted type + tags + rule (comparison) ===")
    report["topic_via_type_tags"] = via_type_and_tags(data, splits)
    print(f"  group split: {report['topic_via_type_tags']['accuracy']:.1%}")

    # ---- the saved model: topic classifier on ALL of the training pool ----------
    print("\n=== final topic classifier ===")
    final = make_pipeline(tfidf(), classifier("single", 4.0)).fit(
        data["text"].to_numpy(), data["rule_topic"].to_numpy())
    test = tickets_for(splits_info["test"])
    proba = final.predict_proba(test["text"])
    pred = final.classes_[proba.argmax(axis=1)]
    test_res = single_metrics(data["rule_topic"].to_numpy(), test["label"].to_numpy(), pred,
                              config.TOPICS)
    test_res["confidence_table"] = confidence_table(proba, pred, test["label"].to_numpy())
    report["topic_on_test"] = test_res
    print(f"  balanced TEST ({len(test)} tickets): accuracy {test_res['accuracy']:.1%}, "
          f"macro-F1 {test_res['macro_f1']:.2f}")

    joblib.dump({"model": final, "classes": list(final.classes_),
                 "trained_ids": sorted(int(i) for i in data["ticket_id"]),
                 "test_metrics": test_res}, config.TOPIC_CLF_PATH)
    print(f"  saved {config.TOPIC_CLF_PATH.relative_to(config.PROJECT_ROOT)}")

    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nTraining report: {REPORT}\nNext: python -m extras.ml.ml_analysis")


if __name__ == "__main__":
    main()
