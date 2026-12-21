"""Loads the model (optionally with a LoRA adapter) and ranks next-artist guesses.

Shared by the evaluation script and the API, so both measure and serve the same pipeline:
history -> prompt -> N sampled answers -> ranked by how often each artist was sampled.
"""

import importlib
import threading

from artist_scoring import rank_by_frequency
from prompt import HISTORY, build_messages, clean

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_ANSWER_TOKENS = 32


class ArtistPredictor:
    def __init__(self, model_id: str = DEFAULT_MODEL, adapter_path: str | None = None):
        # Imported here so the scoring and prompt code can be tested without MLX installed.
        import mlx_lm

        self._model, self._tokenizer = mlx_lm.load(model_id, adapter_path=adapter_path)
        self._lock = threading.Lock()  # one generation at a time on the GPU

    def sample_answers(
        self,
        messages: list[dict],
        samples: int,
        temperature: float,
        max_tokens: int = MAX_ANSWER_TOKENS,
    ) -> list[str]:
        """Draw answers for one prompt. Greedy decoding (temperature 0) returns a single answer."""
        from mlx_lm.sample_utils import make_sampler

        batch_generate = importlib.import_module("mlx_lm.generate").batch_generate
        ids = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        ids = ids if isinstance(ids, list) else ids["input_ids"]
        count = 1 if temperature <= 0 else samples
        with self._lock:
            out = batch_generate(
                self._model,
                self._tokenizer,
                prompts=[ids] * count,
                max_tokens=max_tokens,
                sampler=make_sampler(temp=max(temperature, 0.0)),
            )
        return [(text.strip().splitlines() or [""])[0].strip() for text in out.texts]

    def predict(
        self,
        history: list[tuple[str, str]],
        samples: int = 8,
        temperature: float = 0.8,
    ) -> list[tuple[str, int]]:
        """Ranked (artist, times sampled) for the next listen, given (artist, track) pairs."""
        recent = [(clean(artist), clean(track)) for artist, track in history][-HISTORY:]
        answers = self.sample_answers(build_messages(recent), samples, temperature)
        return rank_by_frequency(answers)
