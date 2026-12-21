"""Do artist embeddings, learned only from who listens to what, find new artists better than counts?

Compares three ways to name a NEW artist (one not in the prompt), on the same listeners and the
same new-artist test examples as scripts/cooccurrence_baseline.py:

  - the most popular artists,
  - cosine-normalized co-occurrence counts (that baseline, re-run here so the comparison is paired),
  - item2vec-style embeddings (PPMI plus randomized SVD, src/artist_embeddings.py).

Embedding settings (pair builder, dimension, eigenvalue power) are chosen on listeners from the
VALIDATION split, whose listens are left out of the statistics while tuning. The chosen setting is
then fitted once on everyone except the test listeners and scored once on the test examples.

Usage (streams the dump; run from the project root, needs data/test*.jsonl from prep_data.py):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens \
        | uv run python scripts/embedding_baseline.py

For two days of data, send both dumps' listens through the same stream. No usernames are printed
or saved.

Options: --dims 32 64 128 256 512 sets the dimensions tried (default 32 64 128 256, the original
grid). --tune-only stops after the validation table and never scores the test set.
--fixed-setting window 0.5 256 skips tuning and uses that setting (used for the staleness test,
where the statistics come from an earlier day than the test examples).
"""

import argparse
import collections
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cooccurrence_baseline as co  # noqa: E402
from analyze_predictions import wilson  # noqa: E402

import artist_embeddings as emb  # noqa: E402
import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402
from prep_data import pick_positions, split_for  # noqa: E402
from prompt import HISTORY  # noqa: E402

MAX_VOCAB = 40_000  # the dense PPMI matrix is MAX_VOCAB squared floats (6.4 GB at 40,000)
MIN_LISTENERS = 2  # an artist needs two listeners, or it has no co-listening to learn from
KINDS = ("basket", "window")  # same-listener presence vs. played within WINDOW listens
WINDOW = 10
DIMS = (32, 64, 128, 256)
POWERS = (0.0, 0.5)  # singular-value weighting: vectors are U * S**power
VALID_PER_USER = 10
VALID_CAP = 3000  # new-artist validation examples used for tuning
K = 5
SHOWCASE = ["radiohead", "nirvana", "taylor swift", "kendrick lamar", "daft punk", "metallica"]


def log(message: str) -> None:
    print(message, flush=True)


def listener_keys(kind: str, sequences: list[list[str]], index: dict[str, int]):
    """Per-listener pair keys, in the layout artist_embeddings expects."""
    size = len(index)
    for sequence in sequences:
        if kind == "basket":
            plays = collections.Counter(sequence)
            top = [artist for artist, _ in plays.most_common(co.MAX_ARTISTS_PER_USER)]
            ids = np.array([index[a] for a in top if a in index], dtype=np.int64)
            yield emb.basket_keys(ids, size)
        else:
            ids = np.array([index.get(a, -1) for a in sequence], dtype=np.int64)
            yield emb.window_keys(ids, size, WINDOW)


def fit(kind: str, sequences: list[list[str]], max_dim: int):
    """Vocabulary, index and the factorization (u, singular values) for one pair builder."""
    start = time.time()
    vocab = emb.build_vocab(sequences, MIN_LISTENERS, MAX_VOCAB)
    index = {artist: i for i, artist in enumerate(vocab)}
    rows, cols, counts = emb.pair_counts(listener_keys(kind, sequences, index), len(vocab))
    u, singular = emb.factorize(rows, cols, counts, len(vocab), max_dim)
    log(
        f"  fitted '{kind}': {len(vocab):,} artists, {len(rows):,} nonzero pairs, "
        f"{time.time() - start:.0f} s"
    )
    return vocab, index, u, singular


def recommender(vectors, index, vocab):
    return lambda history: emb.recommend(vectors, index, vocab, history, K)


def score(recommend, examples: list[tuple[list[str], str]]) -> tuple[int, int]:
    hit1 = hit5 = 0
    for history, target in examples:
        top = recommend(history)
        hit1 += bool(top) and top[0] == target
        hit5 += target in top
    return hit1, hit5


def validation_examples(sequences_by_user) -> list[tuple[list[str], str]]:
    """New-artist examples built from validation-split listeners, the way prep_data builds them."""
    examples = []
    for user, sequence in sequences_by_user.items():
        if split_for(user) != "valid":
            continue
        for position in pick_positions(len(sequence), VALID_PER_USER):
            history = sequence[position - HISTORY : position]
            if sequence[position] not in set(history):
                examples.append((history, sequence[position]))
    if len(examples) > VALID_CAP:
        examples = random.Random(0).sample(examples, VALID_CAP)
    return examples


def tune(sequences_by_user, dims: tuple[int, ...]) -> dict:
    """Pick the embedding setting with the best validation hit@5, tuning on held-back listeners."""
    examples = validation_examples(sequences_by_user)
    train = [seq for user, seq in sequences_by_user.items() if split_for(user) != "valid"]
    log(f"\nTUNING on {len(examples):,} new-artist examples from validation-split listeners")
    log(f"  statistics from {len(train):,} listeners (validation listeners left out)")
    log(f"  dimensions tried: {', '.join(map(str, dims))}")
    results = []
    for kind in KINDS:
        vocab, index, u, singular = fit(kind, train, max(dims))
        for power in POWERS:
            for dim in dims:
                vectors = emb.to_vectors(u, singular, dim, power)
                hit1, hit5 = score(recommender(vectors, index, vocab), examples)
                results.append(
                    {"kind": kind, "power": power, "dim": dim, "hit1": hit1, "hit5": hit5}
                )
        del u
    n = len(examples)
    log("\n  setting                         hit@1    hit@5   (validation)")
    for r in sorted(results, key=lambda r: (-r["hit5"], -r["hit1"], r["dim"])):
        log(
            f"  {r['kind']:7} power={r['power']:<3} dim={r['dim']:<4}"
            f"       {r['hit1'] / n:6.2%}  {r['hit5'] / n:6.2%}"
        )
    best = max(results, key=lambda r: (r["hit5"], r["hit1"], -r["dim"]))
    log(f"\n  chosen: {best['kind']}, power {best['power']}, dim {best['dim']}")
    return best


def sign_test_p(only_a: int, only_b: int) -> float:
    """Exact two-sided sign test on the examples where exactly one method was right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def fmt(hits: int, n: int) -> str:
    low, high = wilson(hits, n)
    return f"{hits / n:6.2%}  ({low:.2%} to {high:.2%})"


def final_comparison(listeners, sequences_by_user, best: dict, max_dim: int) -> None:
    examples = evaluate.load_examples(0, split="test")
    new = [
        e
        for e in examples
        if sc.normalize_artist(e["target"]) not in {sc.normalize_artist(a) for a in e["history"]}
    ]
    n = len(new)
    log(
        f"\nFINAL: statistics from {len(listeners):,} other listeners; "
        f"scored once on the {n:,} new-artist test examples"
    )
    train = list(sequences_by_user.values())
    vocab, index, u, singular = fit(best["kind"], train, max_dim)
    vectors = emb.to_vectors(u, singular, best["dim"], best["power"])
    popularity, neighbours = co.build_cooccurrence(listeners)
    popular = [artist for artist, _ in popularity.most_common(50)]

    hits = {name: {1: [], 5: []} for name in ("popular", "cooccurrence", "embedding")}
    in_vocab = answered = 0
    for e in new:
        target = sc.normalize_artist(e["target"])
        history = [sc.normalize_artist(a) for a in e["history"]]
        seen = set(history)
        tops = {
            "popular": [p for p in popular if p not in seen][:K],
            "cooccurrence": co.candidates(e["history"], popularity, neighbours, K),
            "embedding": emb.recommend(vectors, index, vocab, history, K),
        }
        for name, top in tops.items():
            hits[name][1].append(bool(top) and top[0] == target)
            hits[name][5].append(target in top)
        in_vocab += target in index
        answered += bool(tops["embedding"])

    log(f"\n  {'method':14} {'hit@1':28} hit@5")
    labels = {"popular": "most popular", "cooccurrence": "co-occurrence", "embedding": "embedding"}
    for name, label in labels.items():
        log(f"  {label:14} {fmt(sum(hits[name][1]), n):28} {fmt(sum(hits[name][5]), n)}")

    emb5, co5 = hits["embedding"][5], hits["cooccurrence"][5]
    both = sum(a and b for a, b in zip(emb5, co5, strict=True))
    only_emb = sum(a and not b for a, b in zip(emb5, co5, strict=True))
    only_co = sum(b and not a for a, b in zip(emb5, co5, strict=True))
    log("\n  paired hit@5, embedding vs co-occurrence:")
    log(f"    both right {both}   only embedding {only_emb}   only co-occurrence {only_co}")
    log(f"    either right {both + only_emb + only_co} ({(both + only_emb + only_co) / n:.2%})")
    log(f"    sign test p = {sign_test_p(only_emb, only_co):.3f} (small = a real difference)")
    log("\n  coverage:")
    log(f"    target artist is in the embedding vocabulary: {in_vocab / n:.1%}")
    log(f"    prompt has at least one artist in the vocabulary: {answered / n:.1%}")
    log(f"    embedding vocabulary: {len(vocab):,} artists, {best['dim']} dimensions")

    log("\n  nearest artists (embedding sanity check):")
    for artist in SHOWCASE:
        if artist in index:
            log(f"    {artist}: {', '.join(emb.recommend(vectors, index, vocab, [artist], 5))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Artist embeddings vs. co-occurrence counts.")
    parser.add_argument("--dims", type=int, nargs="+", default=list(DIMS), help="dimensions to try")
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="stop after the validation table; the test set is never scored",
    )
    parser.add_argument(
        "--fixed-setting",
        nargs=3,
        metavar=("KIND", "POWER", "DIM"),
        help="skip tuning and use this setting, for example: window 0.5 256",
    )
    args = parser.parse_args()
    dims = tuple(sorted(set(args.dims)))
    listeners, held_out, heavy = co.read_listeners()
    log(
        f"{len(listeners):,} ordinary listeners kept; {heavy:,} heavy accounts skipped; "
        f"{held_out:,} listens from held-out test listeners excluded"
    )
    sequences_by_user = {
        user: [sc.normalize_artist(artist) for _, artist in sorted(rows)]
        for user, rows in listeners.items()
    }
    if args.fixed_setting:
        kind, power, dim = args.fixed_setting
        best = {"kind": kind, "power": float(power), "dim": int(dim)}
        dims = (best["dim"],) if best["dim"] > max(dims) else dims
        log(f"\nFixed setting, no tuning: {kind}, power {power}, dim {dim}")
    else:
        best = tune(sequences_by_user, dims)
    if args.tune_only:
        log("\nTune-only run: the test set was not scored.")
        return
    final_comparison(listeners, sequences_by_user, best, max(dims))


if __name__ == "__main__":
    main()
