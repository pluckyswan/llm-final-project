"""Artist embeddings learned from who listens to what, with no outside data and no language model.

The idea is item2vec: artists that the same listeners play sit close together in a vector space.
We count how many listeners played two artists, turn the counts into positive pointwise mutual
information (PPMI), and factorize that matrix with a truncated SVD. Levy and Goldberg (2014) showed
that skip-gram with negative sampling implicitly factorizes a shifted PMI matrix, so this is the
deterministic counterpart of word2vec trained on artist "sentences".

Pure numpy, so the tests need neither MLX nor scipy. Artist names must already be normalized
(`artist_scoring.normalize_artist`). Used by scripts/embedding_baseline.py; see
docs/embedding-experiment.md.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

# Context-distribution smoothing exponent. Levy et al. (2015) took 0.75 from word2vec's negative
# sampling. It is not tuned here, and other studies found different best values.
SMOOTHING = 0.75


def build_vocab(
    baskets: Sequence[Sequence[str]], min_listeners: int = 2, max_vocab: int = 40_000
) -> list[str]:
    """Artists played by at least min_listeners listeners, most-listened first (ties by name)."""
    listeners: Counter[str] = Counter()
    for basket in baskets:
        listeners.update(set(basket))
    kept = [(name, n) for name, n in listeners.items() if n >= min_listeners]
    kept.sort(key=lambda item: (-item[1], item[0]))
    return [name for name, _ in kept[:max_vocab]]


def _no_keys() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


def basket_keys(ids: np.ndarray, size: int) -> np.ndarray:
    """One key (low_id * size + high_id) per pair of distinct artists in one listener's basket."""
    ids = np.unique(ids)
    if len(ids) < 2:
        return _no_keys()
    first, second = np.triu_indices(len(ids), k=1)
    return ids[first].astype(np.int64) * size + ids[second]


def window_keys(sequence: np.ndarray, size: int, window: int) -> np.ndarray:
    """Keys for pairs of different artists played within `window` listens of each other.

    Each pair is counted once per listener. Negative ids mean "not in the vocabulary" and are
    skipped, but they still take up a position, so adjacency is not distorted.
    """
    parts = []
    for gap in range(1, window + 1):
        if len(sequence) <= gap:
            break
        a, b = sequence[:-gap], sequence[gap:]
        usable = (a != b) & (a >= 0) & (b >= 0)
        parts.append(np.minimum(a, b)[usable].astype(np.int64) * size + np.maximum(a, b)[usable])
    return np.unique(np.concatenate(parts)) if parts else _no_keys()


def pair_counts(
    listener_keys: Iterable[np.ndarray], size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric counts as (row ids, column ids, number of listeners who played both)."""
    chunks = [keys for keys in listener_keys if len(keys)]
    if not chunks:
        return _no_keys(), _no_keys(), np.empty(0)
    keys = np.concatenate(chunks)
    low, high = keys // size, keys % size
    both_ways = np.concatenate([low * size + high, high * size + low])
    unique, counts = np.unique(both_ways, return_counts=True)
    return unique // size, unique % size, counts.astype(np.float64)


def ppmi_values(
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    size: int,
    smoothing: float = SMOOTHING,
) -> np.ndarray:
    """PPMI for each (row, col) count: max(0, log(P(a, b) / (P(a) * P_smoothed(b))))."""
    row_total = np.bincount(rows, weights=counts, minlength=size)
    context = row_total**smoothing
    pmi = np.log(counts * context.sum() / (row_total[rows] * context[cols]))
    return np.maximum(pmi, 0.0)


def truncated_svd(
    matrix, dim: int, n_iter: int = 4, oversample: int = 20, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Randomized SVD (Halko et al.): left singular vectors and values of the top `dim` directions.

    `matrix` only needs `@` and `.T`, so a dense numpy array works.
    """
    rng = np.random.default_rng(seed)
    width = min(dim + oversample, min(matrix.shape))
    basis = matrix @ rng.standard_normal((matrix.shape[1], width)).astype(matrix.dtype)
    for _ in range(n_iter):
        basis, _ = np.linalg.qr(basis)
        basis, _ = np.linalg.qr(matrix.T @ basis)
        basis = matrix @ basis
    basis, _ = np.linalg.qr(basis)
    small = (matrix.T @ basis).T  # width x columns
    u_small, singular, _ = np.linalg.svd(small, full_matrices=False)
    dim = min(dim, len(singular))
    return basis @ u_small[:, :dim], singular[:dim]


def factorize(
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    size: int,
    dim: int,
    smoothing: float = SMOOTHING,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Factorize the PPMI matrix. Returns (left singular vectors, singular values)."""
    matrix = np.zeros((size, size), dtype=np.float32)
    matrix[rows, cols] = ppmi_values(rows, cols, counts, size, smoothing)
    return truncated_svd(matrix, dim, seed=seed)


def to_vectors(u: np.ndarray, singular: np.ndarray, dim: int, power: float = 0.5) -> np.ndarray:
    """Unit-length artist vectors from the first `dim` directions: U * S**power, row-normalized.

    Artists with no positive PPMI entry get a zero vector and are never recommended.
    """
    vectors = u[:, :dim] * singular[:dim] ** power
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def recommend(
    vectors: np.ndarray, index: dict[str, int], names: list[str], history: Iterable[str], k: int = 5
) -> list[str]:
    """Top-k artists closest to the centroid of the history's artists, excluding those artists.

    History artists outside the vocabulary are ignored; with none left there is no answer.
    """
    seen = sorted({index[artist] for artist in history if artist in index})
    if not seen:
        return []
    centroid = vectors[seen].mean(axis=0)
    if not centroid.any():
        return []
    scores = vectors @ centroid
    scores[seen] = -np.inf
    k = min(k, len(scores) - len(seen))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return [names[i] for i in top if np.isfinite(scores[i])]
