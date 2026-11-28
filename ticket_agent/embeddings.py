# ticket_agent/embeddings.py
# One shared embedding model for the whole project (topic tool + urgency model).
# Loaded once, the first time it is needed.

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)   # first run downloads ~90 MB
    return _model


def embed(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Texts -> normalised vectors (one row per text, 384 numbers each)."""
    return get_model().encode(texts, normalize_embeddings=True, batch_size=32,
                              show_progress_bar=show_progress)
