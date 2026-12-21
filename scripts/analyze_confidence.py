"""Does the model's agreement with itself tell us when it is right?

With several sampled answers per prompt, the share of answers that agree on the top artist is a
free confidence signal. This checks whether it separates right from wrong, and whether it adds
anything over a trivial signal from the history alone.

Usage (after a sampled src/evaluate.py run wrote results/<label>.json with vote counts):

    uv run python scripts/analyze_confidence.py lora_seeded_t0.7 0.7
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import artist_scoring as sc  # noqa: E402
import evaluate  # noqa: E402


def main(label: str, temperature: str) -> None:
    results = json.loads((ROOT / "results" / f"{label}.json").read_text())
    config = results["config"]
    examples = evaluate.load_examples(config["n_examples"], split=config.get("split", "test"))
    preds = results["model_runs"][temperature]["predictions"]
    assert [p["target"] for p in preds] == [e["target"] for e in examples], "misaligned"

    shares = [p["votes"][0] / p["answers_used"] if p["votes"] else 0.0 for p in preds]
    hits = [sc.hit_at_k(p["ranked"], e["target"], 1) for p, e in zip(preds, examples, strict=True)]
    flags = [sc.slice_flags(e["history"], e["target"]) for e in examples]
    # A trivial confidence from the history alone: how many of the last 5 listens were by the
    # artist played just before.
    last = [sc.normalize_artist(e["history"][-1]) for e in examples]
    history_conf = [
        sum(sc.normalize_artist(a) == previous for a in e["history"][-5:]) / 5
        for e, previous in zip(examples, last, strict=True)
    ]
    n = len(examples)
    print(f"{label}, T={temperature}, {n} examples, hit@1 {sum(hits) / n:.1%}")

    print("\nHit rate by how many sampled answers agreed on the top artist:")
    for row in sc.calibration_table(shares, hits):
        rate = "n/a" if row["hit@1"] is None else f"{row['hit@1']:.1%}"
        print(f"  agreement {row['bucket']:>14}: {row['n']:4d} examples, hit@1 {rate}")

    print("\nAnswering only when agreement is at least a threshold:")
    for row in sc.selective_accuracy(shares, hits, thresholds=(0.0, 0.5, 0.75, 1.0)):
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.1%}"
        print(f"  at least {row['min_share']:.2f}: answers {row['coverage']:.1%}, right {acc}")

    print("\nHow well each signal separates right from wrong answers (AUC; 0.5 = no signal):")
    print(f"  model agreement: {sc.auc(shares, hits):.3f}")
    print(
        f"  history only (previous artist's share of the last 5 listens): "
        f"{sc.auc(history_conf, hits):.3f}"
    )

    # Fair comparison: give the "previous artist" rule its own confidence signal too.
    rule_hits = [sc.hit_at_k(sc.rank_recent(e["history"]), e["target"], 1) for e in examples]
    print("\nThe 'previous artist' rule, answering only when the previous artist is at least this")
    print("share of the last 5 listens (its history-only confidence):")
    for row in sc.selective_accuracy(history_conf, rule_hits, thresholds=(0.0, 0.4, 0.8, 1.0)):
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.1%}"
        print(f"  at least {row['min_share']:.2f}: answers {row['coverage']:.1%}, right {acc}")

    for name in ("repeat", "new"):
        idx = [i for i, f in enumerate(flags) if f[name]]
        full = sum(shares[i] == 1.0 for i in idx) / len(idx)
        mean = sum(shares[i] for i in idx) / len(idx)
        print(f"\n{name} examples ({len(idx)}): mean agreement {mean:.2f}, fully agreed {full:.1%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
