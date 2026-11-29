# extras/ml/topic_model.py   (EXTRA: topic classifier for TOPIC_MODE = "classifier")
# TF-IDF + logistic regression trained on the rule topics (analysis/topic_rule.py).
# Created by:  python -m extras.ml.train_models

import joblib

from config import TOPIC_CLF_PATH, TOPICS

_bundle = None
_checked = False


def _load():
    global _bundle, _checked
    if not _checked:
        _checked = True
        if TOPIC_CLF_PATH.exists():
            bundle = joblib.load(TOPIC_CLF_PATH)
            if set(bundle.get("classes", [])) != set(TOPICS):
                print(f"Note: {TOPIC_CLF_PATH.name} was trained for other topics than config.TOPICS "
                      "- ignoring it. Retrain: python -m extras.ml.train_models")
            else:
                _bundle = bundle
    return _bundle


def is_available() -> bool:
    return _load() is not None


def predict_topic(text: str) -> dict:
    """{"topic", "probability", "second_topic", "probabilities"} for one ticket."""
    model = _load()["model"]
    probs = model.predict_proba([text])[0]
    order = probs.argsort()[::-1]
    classes = model.classes_
    return {
        "topic": str(classes[order[0]]),
        "probability": round(float(probs[order[0]]), 3),
        "second_topic": str(classes[order[1]]),
        "probabilities": {str(c): round(float(p), 3) for c, p in zip(classes, probs)},
    }


def training_overlap(ticket_ids) -> int:
    """How many of these tickets were used to train the classifier? (should be 0)"""
    bundle = _load()
    if bundle is None:
        return 0
    trained = set(bundle.get("trained_ids", []))
    return sum(1 for i in ticket_ids if int(i) in trained)


def separation_check(ticket_ids) -> dict:
    """Were these tickets, or paraphrases of them, used to train the classifier?

    exact       : tickets that are themselves in the training data (should be 0)
    paraphrases : tickets with a training ticket of TF-IDF cosine >= DUPLICATE_SIMILARITY,
                  the same threshold that groups paraphrases for the splits (should be 0)
    max_similarity : similarity to the closest training ticket, highest over all tickets
    """
    bundle = _load()
    if bundle is None:
        return {"available": False}
    import numpy as np
    import config
    from analysis.duplicates import DUPLICATE_SIMILARITY, tfidf_features
    from ticket_agent.data_clean_load import load_tickets

    ids = [int(i) for i in ticket_ids]
    trained = set(int(i) for i in bundle.get("trained_ids", []))
    everything = load_tickets(config.DATA_PATH, config.LANGUAGE, n=10**9,
                              seed=config.RANDOM_SEED, stratify=False).reset_index(drop=True)
    row = {int(t): i for i, t in enumerate(everything["ticket_id"])}
    X = tfidf_features(everything["text"].tolist())
    checked = [i for i in ids if i in row]
    train_rows = [row[i] for i in trained if i in row]
    sims = np.asarray((X[[row[i] for i in checked]] @ X[train_rows].T).max(axis=1).todense()).ravel()
    return {
        "available": True,
        "tickets": len(checked),
        "training_tickets": len(train_rows),
        "exact": sum(1 for i in checked if i in trained),
        "paraphrases": int((sims >= DUPLICATE_SIMILARITY).sum()),
        "threshold": DUPLICATE_SIMILARITY,
        "median_similarity": round(float(np.median(sims)), 2) if len(sims) else None,
        # rounded DOWN, so 0.4996 shows as 0.499 and not as a misleading 0.5
        "max_similarity": float(np.floor(sims.max() * 1000) / 1000) if len(sims) else None,
    }
