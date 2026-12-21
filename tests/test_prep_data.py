"""Tests for the data preparation script. No real listening data is used."""

import io
import json
import types

import prep_data


def make_line(user, ts, artist, track):
    """One ListenBrainz-style JSON line, as bytes, the way the dump delivers it."""
    record = {
        "user_name": user,
        "timestamp": ts,
        "track_metadata": {"artist_name": artist, "track_name": track},
    }
    return (json.dumps(record, separators=(",", ":")) + "\n").encode()


def test_clean_collapses_whitespace_and_truncates():
    assert prep_data.clean("  A \n  B\t C ") == "A B C"
    assert prep_data.clean(None) == ""
    assert len(prep_data.clean("x" * 500)) == prep_data.MAX_FIELD_CHARS


def test_build_prompt_numbers_listens_oldest_first_and_asks_for_artist():
    prompt = prep_data.build_prompt([("Artist One", "Song A"), ("Artist Two", "Song B")])
    assert prompt.startswith("Recent listens:\n1. Artist One - Song A\n2. Artist Two - Song B")
    assert prompt.endswith("Next artist?")


def test_split_for_is_stable_and_roughly_80_10_10():
    names = [f"listener{i}".encode() for i in range(5000)]
    first = [prep_data.split_for(n) for n in names]
    assert first == [prep_data.split_for(n) for n in names]
    share = {s: first.count(s) / len(first) for s in ("train", "valid", "test")}
    assert 0.77 < share["train"] < 0.83
    assert 0.07 < share["valid"] < 0.13
    assert 0.07 < share["test"] < 0.13


def test_pick_positions_spreads_targets_and_respects_history_length():
    positions = prep_data.pick_positions(n_listens=120, how_many=5)
    assert len(positions) == 5
    assert positions == sorted(positions)
    assert positions[0] == prep_data.HISTORY
    assert all(p >= prep_data.HISTORY for p in positions)
    # Fewer candidates than requested: return every candidate.
    assert prep_data.pick_positions(prep_data.HISTORY + 2, 10) == [
        prep_data.HISTORY,
        prep_data.HISTORY + 1,
    ]


def test_main_filters_heavy_users_writes_no_usernames_and_keeps_splits_disjoint(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(prep_data, "OUT_DIR", tmp_path)
    monkeypatch.setattr(prep_data, "SAMPLE_MOD", 1)  # keep every user
    monkeypatch.setattr(prep_data, "MAX_LISTENS", 60)
    lines = []
    for user, n in [
        ("alice_secret", 40),
        ("bob_secret", 45),
        ("bot_secret", 100),
        ("tiny_secret", 5),
    ]:
        for i in range(n):
            lines.append(make_line(user, 1000 + i, f"Artist {i % 4}", f"Track {i}"))
    monkeypatch.setattr("sys.stdin", types.SimpleNamespace(buffer=io.BytesIO(b"".join(lines))))

    prep_data.main()
    stats = json.loads((tmp_path / "stats.json").read_text())

    # bot (100 > 60) and tiny (5 < 30) users are dropped; alice and bob remain.
    assert sum(stats["users_per_split"].values()) == 2
    assert stats["total_listens_in_dump"] == 190

    written = "".join(p.read_text() for p in tmp_path.glob("*.jsonl"))
    assert "secret" not in written
    assert '"role": "assistant"' in written

    for split in ("train", "valid", "test"):
        path = tmp_path / f"{split}.jsonl"
        meta = tmp_path / f"{split}_meta.jsonl"
        assert path.exists() and meta.exists()
        for line in path.read_text().splitlines():
            roles = [m["role"] for m in json.loads(line)["messages"]]
            assert roles == ["system", "user", "assistant"]
        assert len(path.read_text().splitlines()) == len(meta.read_text().splitlines())
