"""Local API: POST /predict takes a listening history and returns ranked next-artist guesses.

Run it (the model and adapter load once at startup):

    uv run uvicorn api:create_app --factory --app-dir src --port 8000

Then open http://127.0.0.1:8000/docs for the interactive page.

Configuration (environment variables):
    MODEL_ID      base model, default Qwen/Qwen2.5-1.5B-Instruct
    ADAPTER_PATH  LoRA adapter directory, default adapters/qwen2.5-1.5b (must exist if set).
                  Set to "none" to serve the untuned base model.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from predictor import DEFAULT_MODEL, ArtistPredictor
from prompt import HISTORY

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADAPTER = ROOT / "adapters" / "qwen2.5-1.5b"
TOP_GUESSES = 5


class Listen(BaseModel):
    artist: str = Field(min_length=1, max_length=200, examples=["Deftones"])
    track: str = Field(min_length=1, max_length=200, examples=["Change (In the House of Flies)"])


class PredictRequest(BaseModel):
    history: list[Listen] = Field(
        min_length=1,
        max_length=100,
        description=f"Recent listens, oldest first. Only the last {HISTORY} are used.",
    )
    samples: int = Field(
        default=8, ge=1, le=32, description="Answers to sample (ignored when temperature is 0)."
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. 0 is greedy decoding and returns a single answer.",
    )


class Guess(BaseModel):
    artist: str
    votes: int = Field(description="How many sampled answers named this artist.")
    share: float = Field(description="votes divided by all usable sampled answers.")


class PredictResponse(BaseModel):
    guesses: list[Guess]
    answers_used: int
    temperature: float
    model: str
    adapter: str | None


def load_default_predictor() -> tuple[ArtistPredictor, str, str | None]:
    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL)
    adapter = os.environ.get("ADAPTER_PATH")
    if adapter is None and DEFAULT_ADAPTER.exists():
        adapter = str(DEFAULT_ADAPTER)
    if adapter in ("", "none"):
        adapter = None  # serve the untuned base model, for comparison
    if adapter is not None and not Path(adapter).exists():
        raise RuntimeError(f"ADAPTER_PATH does not exist: {adapter}")
    return ArtistPredictor(model_id, adapter), model_id, adapter


def create_app(predictor=None, model_id: str = DEFAULT_MODEL, adapter: str | None = None):
    """Build the app. Pass a predictor to skip loading the real model (used by tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if predictor is None:
            app.state.predictor, app.state.model_id, app.state.adapter = load_default_predictor()
        else:
            app.state.predictor, app.state.model_id, app.state.adapter = (
                predictor,
                model_id,
                adapter,
            )
        yield

    app = FastAPI(
        title="Next-artist prediction",
        version="0.1.0",
        description=(
            "Predicts the next artist a listener will play, from their recent listens. "
            "A LoRA-tuned small language model samples several answers and the API ranks "
            "them by how often each artist was sampled."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        state = request.app.state
        return {"status": "ok", "model": state.model_id, "adapter": state.adapter}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        state = request.app.state
        history = [(listen.artist, listen.track) for listen in body.history]
        ranked = state.predictor.predict(
            history, samples=body.samples, temperature=body.temperature
        )
        if not ranked:
            raise HTTPException(status_code=502, detail="The model returned no usable answer.")
        total = sum(votes for _, votes in ranked)
        guesses = [
            Guess(artist=artist, votes=votes, share=votes / total)
            for artist, votes in ranked[:TOP_GUESSES]
        ]
        return PredictResponse(
            guesses=guesses,
            answers_used=total,
            temperature=body.temperature,
            model=state.model_id,
            adapter=state.adapter,
        )

    return app
