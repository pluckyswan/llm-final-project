"""Explain how a model scores: does it just copy the previous artist, and does it beat the rule?

Usage (from the project root, after src/evaluate.py wrote results/<label>.json):

    uv run python scripts/analyze_predictions.py lora_qwen2.5-1.5b

The test subset is rebuilt with the same seed evaluate.py used, so predictions line up with prompts.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def main(label: str) -> None:
    results = json.loads((ROOT / "results" / f"{label}.json").read_text())
    examples = evaluate.load_examples(results["config"]["n_examples"])
    n = len(examples)
    rule_hits = [sc.hit_at_k(sc.rank_recent(e["history"]), e["target"], 1) for e in examples]
    flags = [sc.slice_flags(e["history"], e["target"]) for e in examples]
    n_new = sum(f["new"] for f in flags)
    print(f"{label}: {n} examples ({n - n_new} repeat, {n_new} new)")
    lo, hi = wilson(sum(rule_hits), n)
    print(f"rule 'previous artist' hit@1: {sum(rule_hits) / n:.1%} (95% CI {lo:.1%} to {hi:.1%})")

    for temperature, run in results["model_runs"].items():
        preds = run["predictions"]
        assert [p["target"] for p in preds] == [e["target"] for e in examples], "misaligned"
        top1 = [p["ranked"][0] if p["ranked"] else "" for p in preds]
        hits = [
            sc.hit_at_k(p["ranked"], e["target"], 1) for p, e in zip(preds, examples, strict=True)
        ]
        copies = [
            sc.normalize_artist(t) == sc.normalize_artist(e["history"][-1])
            for t, e in zip(top1, examples, strict=True)
        ]
        in_history = [
            sc.normalize_artist(t) in {sc.normalize_artist(a) for a in e["history"]}
            for t, e in zip(top1, examples, strict=True)
        ]
        both = sum(h and r for h, r in zip(hits, rule_hits, strict=True))
        only_model = sum(h and not r for h, r in zip(hits, rule_hits, strict=True))
        only_rule = sum(r and not h for h, r in zip(hits, rule_hits, strict=True))
        lo, hi = wilson(sum(hits), n)
        new_idx = [i for i, f in enumerate(flags) if f["new"]]
        new_hits = [examples[i]["target"] for i in new_idx if hits[i]]
        print(f"\nT={temperature}:")
        print(f"  hit@1 {sum(hits) / n:.1%} (95% CI {lo:.1%} to {hi:.1%})")
        print(f"  top answer equals the previous artist: {sum(copies) / n:.1%}")
        print(f"  top answer is some artist from the prompt: {sum(in_history) / n:.1%}")
        new_in_prompt = sum(in_history[i] for i in new_idx) / n_new
        print(
            f"  on the {n_new} new-artist examples, top answer comes from the prompt "
            f"(so cannot be right): {new_in_prompt:.1%}; correct: {len(new_hits)}"
        )
        print(
            f"  vs. rule: both right {both}, only model right {only_model}, "
            f"only rule right {only_rule}"
        )


if __name__ == "__main__":
    main(sys.argv[1])
