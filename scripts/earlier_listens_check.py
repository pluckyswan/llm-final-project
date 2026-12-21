"""How many "new" test targets did the listener already play earlier in the same day?

An example is "new" when its target is not among the 20 listens in the prompt. That is not the same
as new to the listener: the artist may have been played 30 listens ago. This script rebuilds the
test examples exactly as src/prep_data.py did, but keeps every listen before the 20-listen window,
and measures:

  1. how many new targets the listener had already played before the window, and how long ago,
  2. how often two rules that use only the listener's own earlier listens name the target.

The 24-hour dump limits what "earlier" can see, so the share found is a lower bound on how many
targets the listener already knew.

Usage (streams the dump that src/prep_data.py used; run from the project root):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens \
        | uv run python scripts/earlier_listens_check.py

No usernames are printed or saved.
"""

import collections
import json
import statistics
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analyze_predictions import wilson  # noqa: E402

import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402
from prep_data import (  # noqa: E402
    MAX_LISTENS,
    MIN_LISTENS,
    PER_USER,
    SAMPLE_MOD,
    pick_positions,
    split_for,
    user_re,
)
from prompt import HISTORY, clean  # noqa: E402


def read_test_listeners() -> dict[bytes, list[tuple]]:
    """(timestamp, artist, track) rows for the sampled test listeners, as prep_data builds them."""
    counts: collections.Counter = collections.Counter()
    rows: dict[bytes, list[tuple]] = collections.defaultdict(list)
    wanted: dict[bytes, bool] = {}
    for line in sys.stdin.buffer:
        match = user_re.search(line)
        if not match:
            continue
        user = match.group(1)
        if user not in wanted:
            wanted[user] = zlib.crc32(user) % SAMPLE_MOD == 0 and split_for(user) == "test"
        if not wanted[user]:
            continue
        counts[user] += 1  # prep_data counts every listen before it parses the line
        try:
            record = json.loads(line)
        except ValueError:
            continue
        meta = record.get("track_metadata") or {}
        artist, track = clean(meta.get("artist_name")), clean(meta.get("track_name"))
        if artist and track:
            rows[user].append((record.get("timestamp", 0), artist, track))
    return {u: r for u, r in rows.items() if MIN_LISTENS <= counts[u] <= MAX_LISTENS}


def rebuild_examples(listeners) -> list[dict]:
    """Each test example with its window, its target, and the listens before the window."""
    examples = []
    for rows in listeners.values():
        rows = sorted(rows)
        artists = [artist for _, artist, _ in rows]
        for i in pick_positions(len(rows), PER_USER["test"]):
            examples.append(
                {
                    "window": artists[i - HISTORY : i],
                    "target": artists[i],
                    "earlier": artists[: i - HISTORY],
                }
            )
    return examples


def rank_frequent(earlier: list[str], window: set[str]) -> list[str]:
    counts = collections.Counter(a for a in earlier if a not in window)
    last = {a: i for i, a in enumerate(earlier)}
    return sorted(counts, key=lambda a: (-counts[a], -last[a]))


def rank_recent(earlier: list[str], window: set[str]) -> list[str]:
    seen, ranked = set(), []
    for a in reversed(earlier):
        if a not in window and a not in seen:
            seen.add(a)
            ranked.append(a)
    return ranked


def pct(hits: int, n: int) -> str:
    low, high = wilson(hits, n)
    return f"{hits / n:6.2%} ({low:.2%} to {high:.2%})"


def main() -> None:
    listeners = read_test_listeners()
    examples = rebuild_examples(listeners)
    saved = collections.Counter(
        (tuple(e["history"]), e["target"]) for e in evaluate.load_examples(0, split="test")
    )
    rebuilt = collections.Counter((tuple(e["window"]), e["target"]) for e in examples)
    matched, total = sum((saved & rebuilt).values()), sum(saved.values())
    print(
        f"{len(listeners)} test listeners; rebuilt {len(examples):,} examples; "
        f"{matched:,} of {total:,} saved test examples matched"
    )

    new = []
    for e in examples:
        window = {sc.normalize_artist(a) for a in e["window"]}
        target = sc.normalize_artist(e["target"])
        if target not in window:
            earlier = [sc.normalize_artist(a) for a in e["earlier"]]
            new.append((window, target, earlier))
    n = len(new)
    print(f"\n{n:,} new-artist examples ({n / len(examples):.1%} of {len(examples):,})")

    with_earlier = [x for x in new if x[2]]
    seen_before = [x for x in new if x[1] in set(x[2])]
    found, with_any = len(seen_before), len(with_earlier)
    print(f"  have any listens before the 20-listen window: {with_any:,} ({with_any / n:.1%})")
    print(f"  target was played before the window:          {found:,} ({pct(found, n)})")
    print(f"  ...among examples that have earlier listens:  {pct(found, with_any)}")

    if seen_before:
        plays = [x[2].count(x[1]) for x in seen_before]
        ago = [
            len(x[2]) - max(i for i, a in enumerate(x[2]) if a == x[1]) + HISTORY
            for x in seen_before
        ]
        print("\n  for the targets played before the window:")
        print(
            f"    times played before the window: median {statistics.median(plays)}, "
            f"1 time {sum(p == 1 for p in plays) / len(plays):.0%}, "
            f"2 to 4 times {sum(2 <= p <= 4 for p in plays) / len(plays):.0%}, "
            f"5 or more {sum(p >= 5 for p in plays) / len(plays):.0%}"
        )
        quartiles = statistics.quantiles(ago, n=4)
        print(
            f"    listens since the last play: median {statistics.median(ago):.0f}, "
            f"quartiles {quartiles[0]:.0f} and {quartiles[2]:.0f}"
        )

    print("\n  rules that use only the listener's own earlier listens (new-artist examples):")
    print(f"    {'rule':44} {'hit@1':26} hit@5")
    for label, rank in (
        ("most-played earlier artist not in the window", rank_frequent),
        ("most recent earlier artist not in the window", rank_recent),
    ):
        h1 = h5 = 0
        for window, target, earlier in new:
            top = rank(earlier, window)[:5]
            h1 += bool(top) and top[0] == target
            h5 += target in top
        print(f"    {label:44} {pct(h1, n):26} {pct(h5, n)}")
    print("\n  for comparison, same new-artist examples (technique fit, embedding experiment):")
    print("    other listeners' co-occurrence counts, hit@5: 2.07% (one day); embedding: 3.13%")


if __name__ == "__main__":
    main()
