"""Sort a model's top answers into kinds of right and wrong, to see which fixes could matter.

Usage (after src/evaluate.py wrote results/<label>.json):

    uv run python scripts/analyze_errors.py lora_qwen2.5-1.5b 0.0
"""

import collections
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402

NEAR_MISS = 0.85  # similarity above which a wrong spelling counts as a copy slip


def kind(top1: str, history: list[str], target: str) -> str:
    answer, wanted = sc.normalize_artist(top1), sc.normalize_artist(target)
    in_prompt = {sc.normalize_artist(a) for a in history}
    if answer == wanted:
        return "correct"
    if wanted in in_prompt:
        if difflib.SequenceMatcher(None, answer, wanted).ratio() >= NEAR_MISS:
            return "repeat example: near-miss spelling of the right artist"
        if answer in in_prompt:
            return "repeat example: picked the wrong artist from the prompt"
        return "repeat example: named an artist that is not in the prompt"
    if answer in in_prompt:
        return "new example: named an artist from the prompt (cannot be right)"
    return "new example: named some other artist (wrong)"


def main(label: str, temperature: str) -> None:
    results = json.loads((ROOT / "results" / f"{label}.json").read_text())
    config = results["config"]
    examples = evaluate.load_examples(config["n_examples"], split=config.get("split", "test"))
    preds = results["model_runs"][temperature]["predictions"]
    assert [p["target"] for p in preds] == [e["target"] for e in examples], "misaligned"
    counts = collections.Counter(
        kind(p["ranked"][0] if p["ranked"] else "", e["history"], e["target"])
        for p, e in zip(preds, examples, strict=True)
    )
    n = len(examples)
    print(f"{label}, T={temperature}, {n} examples")
    for name, count in counts.most_common():
        print(f"  {count / n:6.1%}  ({count:3d})  {name}")
    slips = counts["repeat example: near-miss spelling of the right artist"]
    print(f"\nFixing every near-miss spelling would add {slips / n:.1%} to hit@1.")
    wrong_pick = counts["repeat example: picked the wrong artist from the prompt"]
    print(
        f"Choosing perfectly among the prompt's artists would add up to {wrong_pick / n:.1%} more."
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
