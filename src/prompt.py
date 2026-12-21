"""Prompt construction shared by data preparation, evaluation and the API.

Training and inference must build prompts the same way, so there is exactly one definition here.
"""

import re

HISTORY = 20
MAX_FIELD_CHARS = 60

SYSTEM_PROMPT = (
    "You are a music recommender. Given a listener's recent listens (oldest first), "
    "reply with only the name of the artist they are most likely to play next."
)


def clean(text: str | None) -> str:
    """Single-line, trimmed text so one listen always fits on one prompt line."""
    return re.sub(r"\s+", " ", text or "").strip()[:MAX_FIELD_CHARS]


def build_prompt(history: list[tuple[str, str]]) -> str:
    """Numbered list of (artist, track) listens, oldest first, ending with the question."""
    lines = [f"{i}. {artist} - {track}" for i, (artist, track) in enumerate(history, 1)]
    return "Recent listens:\n" + "\n".join(lines) + "\n\nNext artist?"


def build_messages(history: list[tuple[str, str]]) -> list[dict]:
    """Chat messages for a request (system + user). Training adds the assistant answer."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(history)},
    ]
