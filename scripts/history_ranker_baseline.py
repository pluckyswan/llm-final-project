"""Can a tiny statistical ranker choose among the prompt's artists as well as the language model?

For examples where the next artist is one of the 20 in the prompt, train a logistic regression
on the training users to score each candidate artist from simple history features (recency, play
counts, current run length, how varied the prompt is), then rank the candidates on the held-out
test users.

Run from the project root after src/prep_data.py:

    uv run python scripts/history_ranker_baseline.py

numpy is used directly; it is installed as a dependency of mlx-lm.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import artist_scoring as sc  # noqa: E402


def load(split: str) -> list[tuple[list[str], str]]:
    with open(ROOT / "data" / f"{split}_meta.jsonl") as f:
        return [(r["history_artists"], r["target"]) for r in map(json.loads, f)]


def candidate_features(history: list[str]) -> tuple[np.ndarray, list[str]]:
    """One feature row per distinct artist in the prompt, most recent first."""
    keys = [sc.normalize_artist(a) for a in history]
    n = len(keys)
    distinct = len(set(keys))
    previous = keys[-1]
    run = 1
    while run < n and keys[-1 - run] == previous:
        run += 1
    rows, names = [], []
    for key in dict.fromkeys(reversed(keys)):
        positions = [i for i, k in enumerate(keys) if k == key]
        is_previous = float(key == previous)
        count_20 = len(positions) / n
        count_10 = sum(i >= n - 10 for i in positions) / 10
        count_5 = sum(i >= n - 5 for i in positions) / 5
        steps_back = (n - 1 - positions[-1]) / n
        rows.append(
            [
                1.0,
                is_previous,
                count_20,
                count_10,
                count_5,
                steps_back,
                is_previous * run / n,
                is_previous * distinct / n,
                count_20 * distinct / n,
            ]
        )
        names.append(key)
    return np.array(rows), names


def fit(examples, iterations: int = 3000, rate: float = 1.0, l2: float = 1e-3) -> np.ndarray:
    """Logistic regression by gradient descent, on examples whose answer is in the prompt."""
    features, labels = [], []
    for history, target in examples:
        x, names = candidate_features(history)
        wanted = sc.normalize_artist(target)
        if wanted in names:
            features.append(x)
            labels.append(np.array([name == wanted for name in names], dtype=float))
    x_all, y_all = np.vstack(features), np.concatenate(labels)
    weights = np.zeros(x_all.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-x_all @ weights))
        weights -= rate * (x_all.T @ (p - y_all) / len(y_all) + l2 * weights)
    return weights


def evaluate(examples, weights) -> dict[str, float]:
    hits1 = hits5 = repeat = recent1 = 0
    for history, target in examples:
        x, names = candidate_features(history)
        wanted = sc.normalize_artist(target)
        if wanted not in names:
            continue
        repeat += 1
        order = [names[i] for i in np.argsort(-(x @ weights))]
        hits1 += order[0] == wanted
        hits5 += wanted in order[:5]
        recent1 += names[0] == wanted
    n = len(examples)
    return {
        "n": n,
        "repeat": repeat,
        "repeat_hit1": hits1 / repeat,
        "repeat_hit5": hits5 / repeat,
        "rule_recent_repeat_hit1": recent1 / repeat,
        "overall_hit1": hits1 / n,
        "overall_hit5": hits5 / n,
    }


def main() -> None:
    train, test = load("train"), load("test")
    weights = fit(train)
    names = [
        "bias",
        "is_previous",
        "count_20",
        "count_10",
        "count_5",
        "steps_back",
        "previous*run",
        "previous*variety",
        "count*variety",
    ]
    print("learned weights:", {k: round(float(w), 2) for k, w in zip(names, weights, strict=True)})
    for label, data in (("train", train), ("test", test)):
        r = evaluate(data, weights)
        print(
            f"\n{label}: {r['n']} examples, {r['repeat']} where the answer is in the prompt\n"
            f"  among those: ranker hit@1 {r['repeat_hit1']:.1%}, hit@5 {r['repeat_hit5']:.1%}; "
            f"rule 'previous artist' hit@1 {r['rule_recent_repeat_hit1']:.1%}\n"
            f"  over all examples (new artists count as misses): hit@1 {r['overall_hit1']:.1%}, "
            f"hit@5 {r['overall_hit5']:.1%}"
        )


if __name__ == "__main__":
    main()
