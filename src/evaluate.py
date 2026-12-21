"""Score rule baselines and the model on held-out test users (see ADR 0006).

Examples:
    uv run python src/evaluate.py --baselines-only
    uv run python src/evaluate.py --label base --n-examples 300
    uv run python src/evaluate.py --label lora --adapter adapters/qwen2.5-1.5b --n-examples 300

Results are written to results/<label>.json and printed as a Markdown table.
"""

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import artist_scoring as sc
from predictor import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RULES = {
    "rule: most recent artists": sc.rank_recent,
    "rule: most frequent in prompt": sc.rank_frequent,
}


def load_examples(n_examples: int, seed: int = 0) -> list[dict]:
    """Test examples (prompt messages, history, target). n_examples=0 means all of them."""
    with open(DATA / "test.jsonl") as f:
        messages = [json.loads(line)["messages"] for line in f]
    with open(DATA / "test_meta.jsonl") as f:
        metas = [json.loads(line) for line in f]
    examples = [
        {"messages": m[:2], "history": meta["history_artists"], "target": meta["target"]}
        for m, meta in zip(messages, metas, strict=True)
    ]
    if n_examples and n_examples < len(examples):
        examples = random.Random(seed).sample(examples, n_examples)
    return examples


def run_rules(examples: list[dict]) -> dict:
    results = {}
    for name, rank in RULES.items():
        records = [
            sc.score_example(rank(e["history"]), e["history"], e["target"]) for e in examples
        ]
        results[name] = sc.aggregate(records)
    return results


def run_model(predictor, examples: list[dict], temperature: float, samples: int) -> dict:
    records, predictions = [], []
    start = time.time()
    for i, example in enumerate(examples, 1):
        answers = predictor.sample_answers(example["messages"], samples, temperature)
        ranked = [name for name, _ in sc.rank_by_frequency(answers)]
        records.append(sc.score_example(ranked, example["history"], example["target"]))
        predictions.append({"target": example["target"], "ranked": ranked[:5]})
        if i % 25 == 0:
            elapsed = time.time() - start
            eta = elapsed / i * (len(examples) - i)
            print(
                f"  T={temperature}: {i}/{len(examples)} done, ~{eta / 60:.1f} min left", flush=True
            )
    return {
        "metrics": sc.aggregate(records),
        "seconds": round(time.time() - start, 1),
        "predictions": predictions,
    }


def format_table(rows: dict[str, dict]) -> str:
    """Markdown table: one row per system, hit rates overall and per slice."""
    header = (
        "| System | n | hit@1 all | hit@5 all | hit@1 repeat | hit@1 new | hit@5 new "
        "| hit@1 low-variety |\n|---|---|---|---|---|---|---|---|"
    )

    def rate(summary, slice_name, key):
        value = summary[slice_name].get(key)
        return "n/a" if value is None else f"{value:.1%}"

    lines = [header]
    for name, s in rows.items():
        lines.append(
            f"| {name} | {s['all']['n']} | {rate(s, 'all', 'hit@1')} | {rate(s, 'all', 'hit@5')} "
            f"| {rate(s, 'repeat', 'hit@1')} | {rate(s, 'new', 'hit@1')} "
            f"| {rate(s, 'new', 'hit@5')} | {rate(s, 'low_variety', 'hit@1')} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--baselines-only", action="store_true", help="score the rules only (no model)"
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=None,
        help="test subset size; 0 = all (default: all for --baselines-only, else 300)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None, help="path to a LoRA adapter directory")
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.0, 0.7, 1.0])
    parser.add_argument(
        "--samples", type=int, default=8, help="answers sampled per prompt when T>0"
    )
    parser.add_argument("--label", default="run", help="name of the results file")
    args = parser.parse_args()

    n_examples = args.n_examples
    if n_examples is None:
        n_examples = 0 if args.baselines_only else 300
    examples = load_examples(n_examples)
    print(f"Scoring {len(examples)} test examples")
    systems = run_rules(examples)
    output = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "n_examples": len(examples),
            "model": None if args.baselines_only else args.model,
            "adapter": args.adapter,
            "temperatures": None if args.baselines_only else args.temperatures,
            "samples": None if args.baselines_only else args.samples,
        },
        "rules": systems,
    }

    if not args.baselines_only:
        from predictor import ArtistPredictor

        predictor = ArtistPredictor(args.model, args.adapter)
        label = "LoRA" if args.adapter else "base"
        output["model_runs"] = {}
        for temperature in args.temperatures:
            run = run_model(predictor, examples, temperature, args.samples)
            output["model_runs"][str(temperature)] = run
            systems[f"{label} model, T={temperature}"] = run["metrics"]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.label}.json").write_text(json.dumps(output, indent=2))
    print(format_table(systems))


if __name__ == "__main__":
    main()
