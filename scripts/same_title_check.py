"""How often does one track title belong to different artists? (supports ADR 0001)

A title alone does not identify a track when several artists use it ("Intro", covers, standards).
This script reads listens from stdin and reports how many distinct titles are used by two or more
different primary artists, and what share of listens those titles cover.

"Primary artist" is the credit up to the first "feat", "with", "x", "&", "and", comma, semicolon or
slash, so "A feat. B" and "A" count as one artist. The grouping is crude and approximate.

Usage (a slice, because the full dump is large; run from the project root):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens \
        | head -2000000 | uv run python scripts/same_title_check.py

A slice is not a random sample, and the more listens you read, the more titles repeat across
artists. No usernames are read, printed or saved.
"""

import collections
import json
import re
import sys

SEPARATORS = re.compile(r"\s+(?:feat\.?|ft\.?|featuring|with|x|&|and)\s+|,|;|\s+/\s+", re.I)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def primary_artist(credit: str) -> str:
    return normalize(SEPARATORS.split(credit, maxsplit=1)[0])


def main() -> None:
    artists_by_title: dict[str, set[str]] = collections.defaultdict(set)
    plays_by_title: collections.Counter = collections.Counter()
    total = 0
    for line in sys.stdin:
        try:
            meta = json.loads(line).get("track_metadata") or {}
        except ValueError:
            continue
        title = normalize(meta.get("track_name") or "")
        artist = primary_artist(meta.get("artist_name") or "")
        if len(title) < 2 or not artist:
            continue
        total += 1
        artists_by_title[title].add(artist)
        plays_by_title[title] += 1

    shared = {title for title, artists in artists_by_title.items() if len(artists) >= 2}
    shared_listens = sum(plays_by_title[title] for title in shared)
    print(f"listens read: {total:,}; distinct track titles: {len(artists_by_title):,}")
    print(
        f"titles used by 2+ different primary artists: {len(shared):,} "
        f"({len(shared) / len(artists_by_title):.1%} of titles)"
    )
    print(
        f"listens whose title is shared by 2+ artists: {shared_listens:,} "
        f"({shared_listens / total:.1%} of listens)"
    )
    print("titles with the most different artists (title: artists):")
    for title in sorted(shared, key=lambda t: -len(artists_by_title[t]))[:8]:
        print(f"  {title!r}: {len(artists_by_title[title])}")


if __name__ == "__main__":
    main()
