# extras/splits.py
# The ticket sets shared by both extras, built once and saved:
#
#   TEST  120 tickets (20 per topic) - final comparison of all topic methods
#   DEV    60 tickets (10 per topic) - the prompt optimiser sees its mistakes here
#   VAL    60 tickets (10 per topic) - picks the best prompt, never shown to it
#
# Labels are the rule topics (analysis/topic_rule.py). Rules:
#   - no set contains a ticket from the agent's evaluation sample (main.py)
#   - sets share no near-duplicate group with each other or with the evaluation sample
#   - one ticket per group inside a set; very short tickets are left out
#   - the topic classifier is trained only on tickets OUTSIDE all these groups
#     (training_pool), so no method has seen TEST or a paraphrase of it

import json

import pandas as pd

import config
from analysis.duplicates import near_duplicate_groups
from analysis.topic_rule import add_rule_topic
from ticket_agent.data_clean_load import load_tickets

SPLITS_FILE = config.PROJECT_ROOT / "models" / "topic_splits.json"
_cache = {}


def all_tickets() -> pd.DataFrame:
    """All English tickets with rule topic and near-duplicate group (computed once)."""
    if "all" not in _cache:
        t = load_tickets(config.DATA_PATH, config.LANGUAGE, n=10**9,
                         seed=config.RANDOM_SEED, stratify=False).reset_index(drop=True)
        t = add_rule_topic(t)
        print("Grouping near-duplicate tickets ...")
        t["group"], _ = near_duplicate_groups(t["text"].tolist())
        _cache["all"] = t
    return _cache["all"]


def _balanced(pool: pd.DataFrame, per_topic: int, seed: int) -> pd.DataFrame:
    parts = []
    for topic in config.TOPICS:
        cands = (pool[pool["rule_topic"] == topic].sample(frac=1, random_state=seed)
                 .drop_duplicates(subset="group"))
        if len(cands) < per_topic:
            raise ValueError(f"Only {len(cands)} usable '{topic}' tickets, need {per_topic}")
        parts.append(cands.head(per_topic))
    return pd.concat(parts).sample(frac=1, random_state=seed)


def build_splits(per_topic: dict, seed: int) -> dict:
    t = all_tickets()
    eval_ids = set(load_tickets(config.DATA_PATH, config.LANGUAGE, config.SAMPLE_SIZE,
                                seed)["ticket_id"])
    used_groups = set(t.loc[t["ticket_id"].isin(eval_ids), "group"])
    pool = t[~t["group"].isin(used_groups)
             & (t["text"].str.split().str.len() >= config.MIN_WORDS)]

    sets = {}
    for name, offset in [("test", 0), ("dev", 1), ("val", 2)]:
        chosen = _balanced(pool[~pool["group"].isin(used_groups)], per_topic[name], seed + offset)
        sets[name] = [int(i) for i in chosen["ticket_id"]]
        used_groups |= set(chosen["group"])

    training_pool = t[~t["group"].isin(used_groups)]
    return {
        "settings": {"per_topic": per_topic, "seed": seed, "sample_size": config.SAMPLE_SIZE,
                     "dataset": config.DATA_PATH.name, "topics": list(config.TOPICS)},
        **sets,
        "eval_sample": sorted(int(i) for i in eval_ids),
        "training_pool": [int(i) for i in training_pool["ticket_id"]],
    }


def get_splits() -> dict:
    """Load the saved splits, or build them (same settings -> same sets)."""
    o = config.PROMPT_OPT
    per_topic = {"test": o["test_per_topic"], "dev": o["dev_per_topic"], "val": o["val_per_topic"]}
    wanted = {"per_topic": per_topic, "seed": config.RANDOM_SEED,
              "sample_size": config.SAMPLE_SIZE, "dataset": config.DATA_PATH.name,
              "topics": list(config.TOPICS)}
    if SPLITS_FILE.exists():
        splits = json.loads(SPLITS_FILE.read_text())
        if splits["settings"] == wanted:
            return splits
        print("Saved splits were built with other settings -> rebuilding")
    splits = build_splits(per_topic, config.RANDOM_SEED)
    _check(splits)
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_FILE.write_text(json.dumps(splits))
    print(f"Saved splits to {SPLITS_FILE}")
    return splits


def _check(splits: dict):
    """These must never fail: no shared paraphrase groups between any two parts."""
    g = dict(zip(all_tickets()["ticket_id"], all_tickets()["group"]))
    parts = ["test", "dev", "val", "eval_sample", "training_pool"]
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            shared = {g[x] for x in splits[a]} & {g[x] for x in splits[b]}
            assert not shared, f"{a} and {b} share near-duplicate groups"


def tickets_for(ids: list) -> pd.DataFrame:
    """ticket_id, text, label (= rule topic) for the given ids, in that order."""
    t = all_tickets().set_index("ticket_id")
    return t.loc[ids, ["text", "rule_topic"]].rename(columns={"rule_topic": "label"}).reset_index()
