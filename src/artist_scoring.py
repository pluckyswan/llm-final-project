"""Pure scoring logic for next-artist prediction. No model or MLX imports, so it is easy to test.

Used by both the evaluation script and the API (ranking sampled answers by frequency).
"""

import re
import unicodedata
from collections import Counter


def normalize_artist(name: str) -> str:
    """Lowercase, fold accents/width, turn punctuation into spaces, collapse whitespace.

    Names made only of symbols (for example "!!!") would normalize to nothing, so they
    fall back to the lowercased original.
    """
    text = unicodedata.normalize("NFKC", name).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split()) or name.casefold().strip()


def rank_by_frequency(answers: list[str]) -> list[tuple[str, int]]:
    """Group answers that normalize to the same artist and rank groups by how often they appear.

    Ties keep the order in which the groups first appeared. The displayed spelling is the most
    common one inside the group (ties: first seen). Returns (display name, count) pairs.
    """
    groups: dict[str, list[str]] = {}
    for answer in answers:
        answer = answer.strip()
        if answer:
            groups.setdefault(normalize_artist(answer), []).append(answer)
    ranked_keys = sorted(groups, key=lambda key: -len(groups[key]))  # sorted() is stable
    return [(Counter(groups[key]).most_common(1)[0][0], len(groups[key])) for key in ranked_keys]


def rank_recent(history: list[str]) -> list[str]:
    """Rule baseline: distinct artists from the history, most recently played first."""
    seen: set[str] = set()
    ranked = []
    for artist in reversed(history):
        key = normalize_artist(artist)
        if key not in seen:
            seen.add(key)
            ranked.append(artist)
    return ranked


def rank_frequent(history: list[str]) -> list[str]:
    """Rule baseline: distinct artists by play count in the history, ties broken by recency."""
    counts: Counter[str] = Counter()
    last_index: dict[str, int] = {}
    spelling: dict[str, str] = {}
    for index, artist in enumerate(history):
        key = normalize_artist(artist)
        counts[key] += 1
        last_index[key] = index
        spelling[key] = artist
    keys = sorted(counts, key=lambda key: (-counts[key], -last_index[key]))
    return [spelling[key] for key in keys]


def hit_at_k(ranked: list[str], target: str, k: int) -> bool:
    """True when the target artist is among the first k ranked answers (normalized match)."""
    wanted = normalize_artist(target)
    return any(normalize_artist(name) == wanted for name in ranked[:k])


def slice_flags(history: list[str], target: str) -> dict[str, bool]:
    """Which evaluation slices an example belongs to, judged against the prompt's history."""
    keys = {normalize_artist(artist) for artist in history}
    in_history = normalize_artist(target) in keys
    return {"repeat": in_history, "new": not in_history, "low_variety": len(keys) == 1}


def score_example(ranked: list[str], history: list[str], target: str) -> dict:
    """One example's hit@1, hit@5 and slice flags."""
    return {
        "hit@1": hit_at_k(ranked, target, 1),
        "hit@5": hit_at_k(ranked, target, 5),
        **slice_flags(history, target),
    }


def aggregate(records: list[dict]) -> dict[str, dict]:
    """Hit rates overall and per slice. Empty slices are reported with n=0 and no rates."""
    slices = {
        "all": lambda r: True,
        "repeat": lambda r: r["repeat"],
        "new": lambda r: r["new"],
        "low_variety": lambda r: r["low_variety"],
    }
    summary = {}
    for name, belongs in slices.items():
        rows = [r for r in records if belongs(r)]
        summary[name] = {"n": len(rows)}
        if rows:
            summary[name]["hit@1"] = sum(r["hit@1"] for r in rows) / len(rows)
            summary[name]["hit@5"] = sum(r["hit@5"] for r in rows) / len(rows)
    return summary


def calibration_table(
    shares: list[float], hits: list[bool], edges: tuple[float, ...] = (0.5, 0.75, 1.0)
) -> list[dict]:
    """Hit rate grouped by the top answer's vote share (how many sampled answers agreed).

    Buckets are [0, e1), [e1, e2), ... and finally "e_last or more".
    """
    lows = [0.0, *edges]
    rows = []
    for i, low in enumerate(lows):
        high = lows[i + 1] if i + 1 < len(lows) else None
        picked = [
            hit
            for share, hit in zip(shares, hits, strict=True)
            if share >= low and (high is None or share < high)
        ]
        label = f"{low:.2f} to <{high:.2f}" if high is not None else f"{low:.2f} or more"
        rows.append(
            {
                "bucket": label,
                "n": len(picked),
                "hit@1": sum(picked) / len(picked) if picked else None,
            }
        )
    return rows


def selective_accuracy(
    shares: list[float], hits: list[bool], thresholds: tuple[float, ...]
) -> list[dict]:
    """Accuracy and coverage when answering only if the top answer's share meets a threshold."""
    rows = []
    for threshold in thresholds:
        kept = [hit for share, hit in zip(shares, hits, strict=True) if share >= threshold]
        rows.append(
            {
                "min_share": threshold,
                "coverage": len(kept) / len(shares) if shares else 0.0,
                "accuracy": sum(kept) / len(kept) if kept else None,
            }
        )
    return rows


def auc(scores: list[float], labels: list[bool]) -> float | None:
    """Chance a random correct example outscores a random incorrect one (ties count half)."""
    positives = [s for s, label in zip(scores, labels, strict=True) if label]
    negatives = [s for s, label in zip(scores, labels, strict=True) if not label]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))
