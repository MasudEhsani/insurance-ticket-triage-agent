# analysis/duplicates.py
# Near-duplicate groups: the dataset contains many paraphrases of the same ticket
# (often only a word or two different, with the same labels). Tickets with
# TF-IDF cosine similarity >= DUPLICATE_SIMILARITY end up in the same group.
#
# Used by analysis/label_quality.py and the extras (training, prompt optimisation)
# so that a ticket and its
# paraphrases are never split between training/optimisation and testing.

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

DUPLICATE_SIMILARITY = 0.5
NEIGHBOURS = 15


def tfidf_features(texts):
    return TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)


def near_duplicate_groups(texts, tfidf=None) -> tuple[np.ndarray, dict]:
    """Group id for every text, plus summary statistics."""
    X = tfidf if tfidf is not None else tfidf_features(texts)
    k = min(NEIGHBOURS, X.shape[0])
    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1)
    dist, idx = nn.fit(X).kneighbors(X)
    close = (1 - dist) >= DUPLICATE_SIMILARITY
    rows = np.repeat(np.arange(X.shape[0]), k)[close.ravel()]
    cols = idx.ravel()[close.ravel()]
    graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(X.shape[0],) * 2)
    n_groups, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    stats = {"similarity_threshold": DUPLICATE_SIMILARITY, "groups": int(n_groups),
             "largest_group": int(sizes.max()),
             "share_with_twin": round(float((sizes[labels] > 1).mean()), 3)}
    return labels, stats


def split_off_eval_groups(tickets: pd.DataFrame, eval_ids: set) -> tuple[pd.DataFrame, dict]:
    """Remove the evaluation tickets AND all their paraphrase twins.

    Returns the remaining tickets (with a 'group' column) and statistics.
    """
    groups, stats = near_duplicate_groups(tickets["text"].tolist())
    tickets = tickets.assign(group=groups)
    is_eval = tickets["ticket_id"].isin(eval_ids)
    eval_groups = set(tickets.loc[is_eval, "group"])
    twin = ~is_eval & tickets["group"].isin(eval_groups)
    stats.update({"eval_tickets": int(is_eval.sum()),
                  "eval_twins_removed": int(twin.sum())})
    return tickets[~is_eval & ~twin].reset_index(drop=True), stats
