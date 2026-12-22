#!/usr/bin/env python3
"""Send a demo listener to the running API and print only what is worth saying out loud.

The API must already be running (see docs/deployment.md). From the project root:

    scripts/demo_predict.py                         # guided: Enter or c runs the next step
    scripts/demo_predict.py repeat_heavy            # one listener, sampled: 8 answers by votes
    scripts/demo_predict.py repeat_heavy --greedy   # temperature 0: one answer, no sampling
    scripts/demo_predict.py varied                  # a listener whose answers split

In guided mode: Enter or c runs the next step, r runs the last step again (sampled answers
differ each time), q quits. A step that fails (say, the API is down) does not advance, so you can
fix it and press Enter again.

The name is a file in docs/demo/ (without .json); a path to any request file also works.
It uses only the standard library, so plain python3 is enough.
"""

import argparse
import collections
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000"
DEMO_DIR = Path(__file__).resolve().parent.parent / "docs" / "demo"
START_COMMAND = "uv run uvicorn api:create_app --factory --app-dir src --port 8000"
LABEL_WIDTH = 10

# The guided run, in talk-track order: (what to point at, listener file, greedy?)
STEPS = [
    ("A listener who keeps replaying one band", "repeat_heavy", False),
    ("The same listener, greedy: one answer", "repeat_heavy", True),
    ("A listener with varied taste", "varied", False),
]


def load_request(name: str) -> dict:
    path = Path(name)
    if not path.suffix:
        path = DEMO_DIR / f"{name}.json"
    return json.loads(path.read_text())


def post_predict(body: dict) -> tuple[dict, float]:
    request = urllib.request.Request(
        f"{URL}/predict",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    return result, time.perf_counter() - started


def row(label: str, text: str) -> None:
    print(f"{label:<{LABEL_WIDTH}}{text}")


def show(history: list[dict], result: dict, seconds: float) -> None:
    """Print the few facts the talk track points at, nothing else."""
    counts = collections.Counter(listen["artist"] for listen in history)
    most_played = ", ".join(f"{artist} {n}" for artist, n in counts.most_common(3))
    row("history", f"{len(history)} listens, last: {history[-1]['artist']}")
    row("", f"most played: {most_played}")

    answers = result["answers_used"]
    if result["temperature"] == 0:
        row("sampling", "greedy (temperature 0), 1 answer")
    else:
        row("sampling", f"{answers} answers at temperature {result['temperature']}")

    guesses = result["guesses"]
    width = max(len(guess["artist"]) for guess in guesses)
    for i, guess in enumerate(guesses):
        label = ("answer" if len(guesses) == 1 else "answers") if i == 0 else ""
        row(label, f"{guess['artist']:<{width}}  {guess['votes']} of {answers}")
    row("time", f"{seconds:.1f} s")


def run(listener: str, greedy: bool) -> int:
    """Send one listener to the API and print the summary. Returns 0 on success."""
    try:
        body = load_request(listener)
    except FileNotFoundError:
        names = ", ".join(sorted(path.stem for path in DEMO_DIR.glob("*.json")))
        print(f"No request file called {listener!r}. Available: {names}", file=sys.stderr)
        return 1
    if greedy:
        body["temperature"] = 0

    try:
        result, seconds = post_predict(body)
    except urllib.error.HTTPError as error:  # before URLError: it is a subclass
        print(f"The API answered {error.code}: {error.read().decode()[:300]}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError):
        print(f"Cannot reach the API at {URL}. Start it with:\n  {START_COMMAND}", file=sys.stderr)
        return 1

    show(body["history"], result, seconds)
    return 0


def walkthrough() -> int:
    """Run STEPS one at a time, waiting for a key between them."""
    last = None  # the step most recently run, for "r"
    position = 0
    while True:
        finished = position >= len(STEPS)
        if finished:
            prompt = "\nEnd of demo. r = run the last step again, Enter = quit > "
        else:
            title = STEPS[position][0]
            prompt = (
                f"\n[{position + 1}/{len(STEPS)}] Next: {title}\n"
                "  Enter or c = run, r = run the last one again, q = quit > "
            )
        try:
            key = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if key == "q" or (finished and key != "r"):
            return 0
        if key == "r":
            if last is None:
                print("Nothing to repeat yet.")
                continue
            print()
            run(last[1], last[2])
        elif key in ("", "c"):
            print()
            if run(STEPS[position][1], STEPS[position][2]) == 0:
                last = STEPS[position]
                position += 1
        else:
            print("Enter or c to run, r to repeat, q to quit.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Print a demo listener's prediction, briefly.")
    parser.add_argument(
        "listener",
        nargs="?",
        help="a file in docs/demo/ (repeat_heavy, varied) or a path; leave out for the guided run",
    )
    parser.add_argument("--greedy", action="store_true", help="temperature 0: one answer")
    args = parser.parse_args()

    if args.listener is None:
        if args.greedy:
            parser.error("--greedy needs a listener name")
        return walkthrough()
    return run(args.listener, args.greedy)


if __name__ == "__main__":
    raise SystemExit(main())
