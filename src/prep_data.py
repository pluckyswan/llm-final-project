"""Build next-artist training data from a ListenBrainz listens dump.

Usage (streams the 24h dump without unpacking it to disk):

    zstd -dc DUMP.tar.zst | tar -xOf - DUMP_DIR/listens/0.listens | uv run python src/prep_data.py

Each ListenBrainz line is one listen (JSON). We:
  1. sample about 1 in SAMPLE_MOD users (deterministic hash),
  2. keep only plausible human listeners (MIN_LISTENS..MAX_LISTENS listens in the 24h window),
  3. assign each user to train/valid/test by a hash, so no user appears in two splits,
  4. turn each position with at least HISTORY earlier listens into one example:
     "last HISTORY listens" -> "next artist".

No usernames are written to disk.
"""

import collections
import hashlib
import json
import random
import re
import sys
import zlib
from pathlib import Path

SAMPLE_MOD = 5
MIN_LISTENS = 30
MAX_LISTENS = 500
HISTORY = 20
PER_USER = {"train": 3, "valid": 1, "test": 10}
MAX_FIELD_CHARS = 60
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

SYSTEM_PROMPT = (
    "You are a music recommender. Given a listener's recent listens (oldest first), "
    "reply with only the name of the artist they are most likely to play next."
)

user_re = re.compile(rb'"user_name":"((?:[^"\\]|\\.)*)"')


def clean(text):
    """Single-line, trimmed text so one listen always fits on one prompt line."""
    return re.sub(r"\s+", " ", text or "").strip()[:MAX_FIELD_CHARS]


def split_for(user_key: bytes) -> str:
    """Stable train/valid/test assignment that is independent of the sampling hash."""
    bucket = int.from_bytes(hashlib.sha256(user_key).digest()[:4], "big") % 10
    return "train" if bucket < 8 else "valid" if bucket == 8 else "test"


def build_prompt(history):
    lines = [f"{i}. {artist} - {track}" for i, (artist, track) in enumerate(history, 1)]
    return "Recent listens:\n" + "\n".join(lines) + "\n\nNext artist?"


def pick_positions(n_listens, how_many):
    """Evenly spaced target positions so one user does not contribute near-duplicate windows."""
    candidates = list(range(HISTORY, n_listens))
    if len(candidates) <= how_many:
        return candidates
    step = len(candidates) / how_many
    return [candidates[int(k * step)] for k in range(how_many)]


def main():
    total = 0
    counts = collections.Counter()
    sampled = collections.defaultdict(list)
    for line in sys.stdin.buffer:
        total += 1
        match = user_re.search(line)
        if not match:
            continue
        user = match.group(1)
        counts[user] += 1
        if zlib.crc32(user) % SAMPLE_MOD != 0:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        meta = record.get("track_metadata") or {}
        artist, track = clean(meta.get("artist_name")), clean(meta.get("track_name"))
        if artist and track:
            sampled[user].append((record.get("timestamp", 0), artist, track))

    OUT_DIR.mkdir(exist_ok=True)
    rng = random.Random(0)
    examples = {"train": [], "valid": [], "test": []}
    users_per_split = collections.Counter()
    for user, rows in sampled.items():
        if not (MIN_LISTENS <= counts[user] <= MAX_LISTENS):
            continue
        split = split_for(user)
        rows.sort()
        users_per_split[split] += 1
        for i in pick_positions(len(rows), PER_USER[split]):
            history = [(a, t) for _, a, t in rows[i - HISTORY : i]]
            target = rows[i][1]
            examples[split].append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_prompt(history)},
                        {"role": "assistant", "content": target},
                    ],
                    "history_artists": [a for a, _ in history],
                    "target": target,
                }
            )

    for split, rows in examples.items():
        rng.shuffle(rows)
        # mlx_lm.lora reads only "messages"; extra fields go in a sibling file for evaluation.
        with open(OUT_DIR / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps({"messages": row["messages"]}) + "\n")
        with open(OUT_DIR / f"{split}_meta.jsonl", "w") as f:
            for row in rows:
                f.write(
                    json.dumps({"history_artists": row["history_artists"], "target": row["target"]})
                    + "\n"
                )

    stats = {
        "total_listens_in_dump": total,
        "users_in_dump": len(counts),
        "sample_rule": f"1 in {SAMPLE_MOD} users",
        "human_rule": f"{MIN_LISTENS}-{MAX_LISTENS} listens in 24h",
        "users_per_split": dict(users_per_split),
        "examples_per_split": {k: len(v) for k, v in examples.items()},
        "history_length": HISTORY,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
