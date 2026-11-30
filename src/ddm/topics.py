"""Newsgroup texts for the topic-modelling notebook: word counts, embeddings, UMAP coordinates.

The file ``data/topics/newsgroups6.npz`` was computed once by the instructor, so the notebook needs no
language model, no GPU and no internet. The texts themselves are not stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

TOPICS_FILE = Path(__file__).resolve().parents[2] / "data" / "topics" / "newsgroups6.npz"


@dataclass(frozen=True)
class Newsgroups:
    """3,159 newsgroup texts of six groups, already turned into numbers."""

    counts: csr_matrix  # (texts, words): how often each word occurs in each text
    words: np.ndarray  # (words,): the vocabulary
    embeddings: np.ndarray  # (texts, 384): sentence embeddings (all-MiniLM-L6-v2, length 1)
    umap5: np.ndarray  # (texts, 5): UMAP of the embeddings, used for clustering
    umap2: np.ndarray  # (texts, 2): UMAP of the embeddings, only for plots
    target: np.ndarray  # (texts,): true newsgroup, 0 .. 5 (only for comparison)
    groups: np.ndarray  # (6,): names of the newsgroups


def load_newsgroups() -> Newsgroups:
    """Load the prepared newsgroup data."""
    with np.load(TOPICS_FILE) as f:
        counts = csr_matrix(
            (f["counts_data"].astype(float), f["counts_indices"].astype(np.int32), f["counts_indptr"]),
            shape=tuple(f["counts_shape"]),
        )
        return Newsgroups(counts, f["words"], f["embeddings"].astype(np.float32), f["umap5"], f["umap2"],
                          f["target"].astype(int), f["groups"])
