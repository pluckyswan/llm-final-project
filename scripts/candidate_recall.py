"""How often is the next NEW artist inside a candidate list of size K? (the retrieval ceiling)

If a language model were asked to choose the next artist from a shortlist, it could never be right
when the target is missing from the shortlist. This script measures how often the target is inside
the top K candidates from several sources, for K from 5 to 100:

  - the artist embedding (src/artist_embeddings.py),
  - other listeners' co-occurrence counts,
  - the listener's own earlier listens (before the 20-listen window),
  - the most popular artists,
  - a merge of the embedding and the listener's own history (alternating, no duplicates).

Everything is scored on VALIDATION-split listeners only, with their listens left out of the
statistics. The test set is never read. The embedding uses the setting the main run chose
(window, weighting 0.5, 256 dimensions), with no tuning.

Usage (streams the dump(s); run from the project root):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens \
        | uv run python scripts/candidate_recall.py

No usernames are printed or saved.
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cooccurrence_baseline as co  # noqa: E402
import earlier_listens_check as earlier  # noqa: E402
import embedding_baseline as eb  # noqa: E402

import artist_embeddings as emb  # noqa: E402
import artist_scoring as sc  # noqa: E402
from prep_data import pick_positions, split_for  # noqa: E402
from prompt import HISTORY  # noqa: E402

KS = (5, 10, 20, 30, 50, 100)
SETTING = {"kind": "window", "power": 0.5, "dim": 256}


def validation_examples(sequences_by_user) -> list[tuple[list[str], str, list[str]]]:
    """(window, target, earlier listens) for new-artist examples from validation listeners."""
    examples = []
    for user, sequence in sequences_by_user.items():
        if split_for(user) != "valid":
            continue
        for position in pick_positions(len(sequence), eb.VALID_PER_USER):
            window = sequence[position - HISTORY : position]
            if sequence[position] not in set(window):
                examples.append((window, sequence[position], sequence[: position - HISTORY]))
    if len(examples) > eb.VALID_CAP:
        examples = random.Random(0).sample(examples, eb.VALID_CAP)
    return examples


def merge(first: list[str], second: list[str], size: int) -> list[str]:
    """Alternate between two ranked lists, skipping duplicates, until `size` candidates."""
    merged: list[str] = []
    seen: set[str] = set()
    for pair in zip(first + [None] * size, second + [None] * size, strict=False):
        for artist in pair:
            if artist is not None and artist not in seen:
                seen.add(artist)
                merged.append(artist)
        if len(merged) >= size:
            break
    return merged[:size]


def main() -> None:
    listeners, held_out, heavy = co.read_listeners()
    print(
        f"{len(listeners):,} ordinary listeners kept; {heavy:,} heavy accounts skipped; "
        f"{held_out:,} listens from held-out test listeners excluded",
        flush=True,
    )
    sequences_by_user = {
        user: [sc.normalize_artist(artist) for _, artist in sorted(rows)]
        for user, rows in listeners.items()
    }
    examples = validation_examples(sequences_by_user)
    train_users = [user for user in listeners if split_for(user) != "valid"]
    train_sequences = [sequences_by_user[user] for user in train_users]
    print(
        f"\n{len(examples):,} new-artist validation examples; statistics from {len(train_users):,} "
        "listeners (validation listeners left out)",
        flush=True,
    )

    vocab, index, u, singular = eb.fit(SETTING["kind"], train_sequences, SETTING["dim"])
    vectors = emb.to_vectors(u, singular, SETTING["dim"], SETTING["power"])
    popularity, neighbours = co.build_cooccurrence({user: listeners[user] for user in train_users})
    popular = [artist for artist, _ in popularity.most_common(400)]
    top = max(KS)

    sources = [
        "embedding",
        "co-occurrence",
        "own earlier listens",
        "most popular",
        "embedding + own",
    ]
    hits = {name: dict.fromkeys(KS, 0) for name in sources}
    own_sizes = []
    for window, target, before in examples:
        seen = set(window)
        own = earlier.rank_frequent(before, seen)
        own_sizes.append(len(own))
        lists = {
            "embedding": emb.recommend(vectors, index, vocab, window, top),
            "co-occurrence": co.candidates(window, popularity, neighbours, top),
            "own earlier listens": own[:top],
            "most popular": [p for p in popular if p not in seen][:top],
        }
        lists["embedding + own"] = merge(lists["embedding"], own, top)
        for name, ranked in lists.items():
            for k in KS:
                hits[name][k] += target in ranked[:k]

    n = len(examples)
    print("\nShare of new targets that are inside the top K candidates (validation listeners)")
    print(f"  {'source':22}" + "".join(f"{'K=' + str(k):>8}" for k in KS))
    for name in sources:
        print(f"  {name:22}" + "".join(f"{hits[name][k] / n:8.1%}" for k in KS))
    with_own = sum(size > 0 for size in own_sizes)
    print(
        f"\n  examples with any earlier listens: {with_own / n:.1%}; "
        f"median earlier artists outside the window: {sorted(own_sizes)[n // 2]}"
    )
    print(
        f"  standard error at 5%: about {(0.05 * 0.95 / n) ** 0.5:.1%}; "
        f"at 15%: about {(0.15 * 0.85 / n) ** 0.5:.1%}"
    )


if __name__ == "__main__":
    main()
