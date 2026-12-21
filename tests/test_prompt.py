"""Tests for prompt construction shared by training and inference."""

import prompt


def test_clean_collapses_whitespace_and_truncates():
    assert prompt.clean("  A \n  B\t C ") == "A B C"
    assert prompt.clean(None) == ""
    assert len(prompt.clean("x" * 500)) == prompt.MAX_FIELD_CHARS


def test_build_prompt_numbers_listens_oldest_first_and_asks_for_artist():
    text = prompt.build_prompt([("Artist One", "Song A"), ("Artist Two", "Song B")])
    assert text.startswith("Recent listens:\n1. Artist One - Song A\n2. Artist Two - Song B")
    assert text.endswith("Next artist?")


def test_build_messages_has_system_then_user_and_no_answer():
    messages = prompt.build_messages([("Artist One", "Song A")])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == prompt.SYSTEM_PROMPT
    assert "Artist One - Song A" in messages[1]["content"]
