import math

import numpy as np

import artist_embeddings as emb


def test_build_vocab_keeps_artists_with_enough_listeners_most_listened_first():
    baskets = [["b", "a", "c"], ["a", "b"], ["a", "d"], ["a", "a", "a"]]
    # a: 4 listeners, b: 2, c: 1, d: 1 (repeats inside one basket count once)
    assert emb.build_vocab(baskets, min_listeners=2) == ["a", "b"]
    assert emb.build_vocab(baskets, min_listeners=1, max_vocab=3) == ["a", "b", "c"]


def test_build_vocab_breaks_ties_by_name():
    assert emb.build_vocab([["z", "m"], ["z", "m"]], min_listeners=1) == ["m", "z"]


def test_basket_keys_make_one_key_per_pair_and_ignore_duplicates():
    keys = emb.basket_keys(np.array([2, 0, 2, 1]), size=10)
    assert sorted(keys.tolist()) == [0 * 10 + 1, 0 * 10 + 2, 1 * 10 + 2]
    assert emb.basket_keys(np.array([5, 5]), size=10).size == 0


def test_window_keys_pair_only_nearby_different_artists_and_skip_unknown_ids():
    sequence = np.array([0, 1, 2, -1, 3, 3])
    keys = emb.window_keys(sequence, size=10, window=1)
    # neighbouring pairs: (0,1) (1,2) (2,-1 skipped) (-1,3 skipped) (3,3 same artist skipped)
    assert sorted(keys.tolist()) == [0 * 10 + 1, 1 * 10 + 2]
    wider = emb.window_keys(sequence, size=10, window=2)
    assert 0 * 10 + 2 in wider.tolist()  # two apart is inside a window of 2
    assert 0 * 10 + 3 not in wider.tolist()  # four apart is not


def test_pair_counts_are_symmetric_and_count_listeners():
    listeners = [emb.basket_keys(np.array(ids), size=3) for ids in ([0, 1], [0, 1], [0, 2])]
    rows, cols, counts = emb.pair_counts(listeners, size=3)
    table = {(int(r), int(c)): float(n) for r, c, n in zip(rows, cols, counts, strict=True)}
    assert table == {(0, 1): 2.0, (1, 0): 2.0, (0, 2): 1.0, (2, 0): 1.0}


def test_ppmi_matches_a_hand_calculation_without_smoothing():
    # artist totals: 0 -> 3, 1 -> 2, 2 -> 1; with smoothing 1 the context total is 6
    rows = np.array([0, 1, 0, 2])
    cols = np.array([1, 0, 2, 0])
    counts = np.array([2.0, 2.0, 1.0, 1.0])
    values = emb.ppmi_values(rows, cols, counts, size=3, smoothing=1.0)
    assert np.allclose(values, math.log(2))


def test_ppmi_clips_pairs_that_co_occur_less_than_chance():
    keys = (
        [emb.basket_keys(np.array([0, 2]), 3)] * 5
        + [emb.basket_keys(np.array([1, 2]), 3)] * 5
        + [emb.basket_keys(np.array([0, 1]), 3)]
    )
    rows, cols, counts = emb.pair_counts(keys, size=3)
    values = emb.ppmi_values(rows, cols, counts, size=3, smoothing=1.0)
    by_pair = {(int(r), int(c)): v for r, c, v in zip(rows, cols, values, strict=True)}
    assert by_pair[(0, 1)] == 0.0  # popular artists that rarely meet: negative PMI, clipped
    assert by_pair[(0, 2)] > 0.0
    assert (values >= 0).all()


def test_truncated_svd_recovers_the_top_singular_values_of_a_low_rank_matrix():
    rng = np.random.default_rng(1)
    matrix = (rng.standard_normal((200, 5)) @ rng.standard_normal((5, 150))).astype(np.float32)
    u, singular = emb.truncated_svd(matrix, dim=5, seed=2)
    expected = np.linalg.svd(matrix, compute_uv=False)[:5]
    assert np.allclose(singular, expected, rtol=1e-3)
    assert np.allclose(u.T @ u, np.eye(5), atol=1e-3)  # orthonormal directions


def _two_taste_clusters():
    rock = ["rock a", "rock b", "rock c", "rock d"]
    jazz = ["jazz a", "jazz b", "jazz c", "jazz d"]
    baskets = [rock] * 6 + [jazz] * 6 + [["rock a", "jazz a"]]
    vocab = emb.build_vocab(baskets, min_listeners=2)
    index = {name: i for i, name in enumerate(vocab)}
    keys = [emb.basket_keys(np.array([index[a] for a in basket]), len(vocab)) for basket in baskets]
    rows, cols, counts = emb.pair_counts(keys, len(vocab))
    u, singular = emb.factorize(rows, cols, counts, len(vocab), dim=3)
    return vocab, index, emb.to_vectors(u, singular, dim=3)


def test_recommendations_stay_inside_the_listeners_taste_cluster():
    vocab, index, vectors = _two_taste_clusters()
    picks = emb.recommend(vectors, index, vocab, ["rock b"], k=3)
    assert len(picks) == 3
    assert all(name.startswith("rock") for name in picks)
    assert "rock b" not in picks


def test_recommend_excludes_every_history_artist_and_handles_unknown_artists():
    vocab, index, vectors = _two_taste_clusters()
    picks = emb.recommend(vectors, index, vocab, ["rock a", "rock b", "not an artist"], k=8)
    assert not {"rock a", "rock b"} & set(picks)
    assert emb.recommend(vectors, index, vocab, ["not an artist"]) == []
    assert emb.recommend(vectors, index, vocab, []) == []


def test_to_vectors_are_unit_length_and_zero_rows_stay_zero():
    u = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    vectors = emb.to_vectors(u, np.array([1.0, 1.0]), dim=2)
    assert np.allclose(np.linalg.norm(vectors[0]), 1.0)
    assert not vectors[1].any()
