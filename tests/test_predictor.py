"""Predictor tests with a stand-in for MLX, so no model is loaded."""

import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import predictor


def install_fake_mlx(monkeypatch, seen):
    """Replace mlx_lm with a stub that records which thread loads and generates."""
    mlx_lm = types.ModuleType("mlx_lm")
    generate = types.ModuleType("mlx_lm.generate")
    sample_utils = types.ModuleType("mlx_lm.sample_utils")

    class FakeTokenizer:
        def apply_chat_template(self, messages, add_generation_prompt):
            seen["messages"] = messages
            return [1, 2, 3]

    def load(model_id, adapter_path=None):
        seen["load"] = threading.get_ident()
        return object(), FakeTokenizer()

    def batch_generate(model, tokenizer, prompts, max_tokens, sampler):
        seen.setdefault("generate", []).append(threading.get_ident())
        return types.SimpleNamespace(texts=["Pixies\nextra line ignored"] * len(prompts))

    mlx_lm.load = load
    generate.batch_generate = batch_generate
    sample_utils.make_sampler = lambda temp: ("sampler", temp)
    for name, module in {
        "mlx_lm": mlx_lm,
        "mlx_lm.generate": generate,
        "mlx_lm.sample_utils": sample_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_model_loads_and_generates_on_one_dedicated_thread(monkeypatch):
    # MLX streams are per thread: loading on one thread and generating on another fails.
    seen = {}
    install_fake_mlx(monkeypatch, seen)
    model = predictor.ArtistPredictor("any-model")
    with ThreadPoolExecutor(max_workers=3) as callers:
        results = list(
            callers.map(lambda _: model.predict([("A", "t")], samples=3, temperature=0.7), range(4))
        )
    assert all(result == [("Pixies", 3)] for result in results)
    assert set(seen["generate"]) == {seen["load"]}
    assert seen["load"] != threading.get_ident()


def test_greedy_decoding_asks_for_a_single_answer(monkeypatch):
    install_fake_mlx(monkeypatch, {})
    model = predictor.ArtistPredictor("any-model")
    assert model.predict([("A", "t")], samples=8, temperature=0) == [("Pixies", 1)]


def test_only_the_last_twenty_listens_reach_the_prompt(monkeypatch):
    seen = {}
    install_fake_mlx(monkeypatch, seen)
    model = predictor.ArtistPredictor("any-model")
    history = [(f"Artist {i}", f"Track {i}") for i in range(30)]
    model.predict(history, samples=1, temperature=0)
    user_text = seen["messages"][1]["content"]
    assert "Artist 10 - Track 10" in user_text
    assert "Artist 29 - Track 29" in user_text
    assert "Artist 9 - Track 9" not in user_text


def test_seed_runs_on_the_model_thread(monkeypatch):
    seen = {}
    install_fake_mlx(monkeypatch, seen)
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.random = types.SimpleNamespace(
        seed=lambda value: seen.update(seed=(value, threading.get_ident()))
    )
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    model = predictor.ArtistPredictor("any-model")
    model.seed(5)
    assert seen["seed"] == (5, seen["load"])
