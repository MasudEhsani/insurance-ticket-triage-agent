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
