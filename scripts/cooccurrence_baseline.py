"""Two feasibility checks on one ListenBrainz dump, both without a language model.

1. Collaborative candidates: "listeners who played X also played Y". Can co-occurrence counts,
   built from listeners who are NOT in our test set, name the next artist when it is new to the
   prompt?
2. Session gaps: does the pause since the previous listen predict whether the listener switches
   artist?

Usage (streams the dump; run from the project root, needs data/test*.jsonl from prep_data.py):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens \
        | uv run python scripts/cooccurrence_baseline.py

No usernames are printed or saved.
"""

import collections
import json
import math
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402
from prep_data import MAX_LISTENS, MIN_LISTENS, SAMPLE_MOD, split_for  # noqa: E402

user_re = re.compile(rb'"user_name":"((?:[^"\\]|\\.)*)"')
MAX_ARTISTS_PER_USER = 40  # keeps pair counting fast: at most 780 pairs per listener
GAP_BUCKETS = [
    ("under 6 min", 360),
    ("6 to 30 min", 1800),
    ("30 min to 2 h", 7200),
    ("over 2 h", None),
]


def read_listeners() -> tuple[dict[bytes, list[tuple[int, str]]], int, int]:
    """Stream the dump; keep (timestamp, artist) per ordinary listener, minus test-set listeners."""
    listens: dict[bytes, list[tuple[int, str]]] = {}
    counts: collections.Counter = collections.Counter()
    heavy: set[bytes] = set()
    held_out = 0
    for line in sys.stdin.buffer:
        match = user_re.search(line)
        if not match:
            continue
        user = match.group(1)
        if user in heavy:
            continue
        counts[user] += 1
        if counts[user] > MAX_LISTENS:
            heavy.add(user)
            listens.pop(user, None)
            continue
        if zlib.crc32(user) % SAMPLE_MOD == 0 and split_for(user) == "test":
            held_out += 1  # test listeners never contribute statistics
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        artist = ((record.get("track_metadata") or {}).get("artist_name") or "").strip()
        if artist:
            listens.setdefault(user, []).append((record.get("timestamp", 0), artist))
    ordinary = {u: rows for u, rows in listens.items() if len(rows) >= MIN_LISTENS}
    return ordinary, held_out, len(heavy)


def gap_report(listeners: dict[bytes, list[tuple[int, str]]]) -> None:
    """P(next artist == previous artist) by pause length since the previous listen."""
    totals = collections.Counter()
    same = collections.Counter()
    for rows in listeners.values():
        rows = sorted(rows)
        for (t0, a0), (t1, a1) in zip(rows, rows[1:], strict=False):
            gap = t1 - t0
            for label, limit in GAP_BUCKETS:
                if limit is None or gap < limit:
                    totals[label] += 1
                    same[label] += sc.normalize_artist(a0) == sc.normalize_artist(a1)
                    break
    n = sum(totals.values())
    print("\nSESSION GAPS: how often the next listen is the same artist, by pause before it")
    for label, _ in GAP_BUCKETS:
        share = totals[label] / n
        print(
            f"  {label:14} {share:6.1%} of listens   same artist {same[label] / totals[label]:6.1%}"
        )


def build_cooccurrence(listeners):
    popularity: collections.Counter = collections.Counter()
    neighbours: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for rows in listeners.values():
        plays = collections.Counter(sc.normalize_artist(a) for _, a in rows)
        top = [artist for artist, _ in plays.most_common(MAX_ARTISTS_PER_USER)]
        popularity.update(top)
        for i, a in enumerate(top):
            for b in top[i + 1 :]:
                neighbours[a][b] += 1
                neighbours[b][a] += 1
    return popularity, neighbours


def candidates(history, popularity, neighbours, k=5):
    """Top-k artists NOT in the prompt, by cosine-normalized co-occurrence with its artists."""
    seen = {sc.normalize_artist(a) for a in history}
    scores: collections.Counter = collections.Counter()
    for a in seen:
        for b, together in neighbours.get(a, {}).items():
            if b not in seen:
                scores[b] += together / math.sqrt(popularity[a] * popularity[b])
    return [artist for artist, _ in scores.most_common(k)]


def collaborative_report(listeners) -> None:
    popularity, neighbours = build_cooccurrence(listeners)
    examples = evaluate.load_examples(0, split="test")
    popular = [artist for artist, _ in popularity.most_common(50)]
    new = [
        e
        for e in examples
        if sc.normalize_artist(e["target"]) not in {sc.normalize_artist(a) for a in e["history"]}
    ]
    hit1 = hit5 = pop5 = reachable = known = 0
    for e in new:
        target = sc.normalize_artist(e["target"])
        seen = {sc.normalize_artist(a) for a in e["history"]}
        top = candidates(e["history"], popularity, neighbours)
        hit1 += bool(top) and top[0] == target
        hit5 += target in top
        pop5 += target in [p for p in popular if p not in seen][:5]
        known += popularity[target] > 0
        everything = set()
        for a in seen:
            everything.update(neighbours.get(a, {}))
        reachable += target in everything
    n = len(new)
    print(
        f"\nCOLLABORATIVE CANDIDATES on the {n} new-artist test examples "
        f"(statistics from {len(listeners):,} other listeners, {len(popularity):,} artists)"
    )
    print(f"  target artist appears anywhere in the other listeners' data: {known / n:6.1%}")
    print(f"  target co-occurs with at least one prompt artist (reachable):  {reachable / n:6.1%}")
    print(f"  co-occurrence hit@1: {hit1 / n:6.2%}   hit@5: {hit5 / n:6.2%}")
    print(f"  most-popular-artists baseline hit@5:                          {pop5 / n:6.2%}")


def main() -> None:
    listeners, held_out, heavy = read_listeners()
    print(
        f"{len(listeners):,} ordinary listeners kept; {heavy:,} heavy accounts skipped; "
        f"{held_out:,} listens from held-out test listeners excluded"
    )
    gap_report(listeners)
    collaborative_report(listeners)


if __name__ == "__main__":
    main()
