"""Dimensionality reduction (PCA).

Reduction lives *inside* the model pipeline, after scaling, so it is fitted on
training folds only.  Keeping it in its own module means the later lectures
(LDA, feature selection) plug in as one more option in the same place.
"""
from __future__ import annotations

from sklearn.decomposition import PCA

from .config import RANDOM_STATE


def make_reducer(kind: str, n_components):
    """Return a reducer step, or None when no reduction is wanted."""
    kind = (kind or "none").lower()
    if kind == "none" or n_components in (None, 0):
        return None
    if kind == "pca":
        return PCA(n_components=n_components, random_state=RANDOM_STATE)
    raise ValueError(f"unknown reduction kind {kind!r}")
