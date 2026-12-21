# Deployment

How to run the model as a service, what it needs, and what it does not do. Everything in the "Checked" notes was
run on 2026-12-21 on the development machine (Apple M3 Pro, 36 GB); nothing here was tested on other hardware.

## Environment
- **Target:** a local process on an Apple-silicon Mac. There is no container, no cloud deployment and no
  process manager. The reasoning for FastAPI is in [ADR 0005](adr/0005-serve-with-fastapi.md).
- **Why Apple silicon only:** the model runs through [MLX](https://github.com/ml-explore/mlx), which targets Apple
  silicon. It will not run on Linux or on an NVIDIA GPU without changing `src/predictor.py`.
- **Software:** Python 3.13 or newer (`requires-python` in `pyproject.toml`) and [`uv`](https://docs.astral.sh/uv/).
  Dependencies are pinned in `uv.lock`; `uv sync --locked` installs exactly those.
- **Disk:** the base model (Qwen2.5-1.5B-Instruct) is downloaded from Hugging Face the first time the service
  starts and cached under `~/.cache/huggingface` (about 2.9 GB). The tuned adapter is in the repository
  (`adapters/qwen2.5-1.5b`, 20 MB).
- **Memory:** the running service held about 3.1 GB resident.

## Start the service
```bash
uv sync --locked
uv run uvicorn api:create_app --factory --app-dir src --port 8000
```
The model and adapter load once, at startup, before the first request is accepted. Uvicorn binds to
`127.0.0.1` by default, so the service is reachable only from the same machine.

*Checked:* with the model already cached, `/health` answered about 2 seconds after the command was run. The first
ever start takes longer because of the download.

### Configuration
Set these environment variables before the command above.

| Variable | Default | Effect |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model to load |
| `ADAPTER_PATH` | `adapters/qwen2.5-1.5b` if that folder exists | LoRA adapter folder. `none` or an empty value serves the untuned base model |

If `ADAPTER_PATH` points to a folder that does not exist, startup fails with
`RuntimeError: ADAPTER_PATH does not exist: <path>`. The service does not fall back to the base model, so a typo
cannot silently serve the wrong model. The response and `/health` always report which model and adapter are loaded.

Examples:
```bash
ADAPTER_PATH=none uv run uvicorn api:create_app --factory --app-dir src --port 8000   # untuned model
uv run uvicorn api:create_app --factory --app-dir src --port 8001                      # second port
```

## Check that it works
```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @docs/demo/repeat_heavy.json
```
The first call returns `{"status":"ok","model":...,"adapter":...}`. The second returns up to five guesses, each with
`votes` and `share`, plus `answers_used`, `temperature`, `model` and `adapter`. The interactive page is at
`/docs`. The request and response fields are in [architecture](architecture.md#api).

*Checked:* the demo request above returned HTTP 200 with the artist named by 8 of 8 samples, in about 1.8 seconds.
A greedy request (`"temperature": 0`) returned in about 0.26 seconds. An empty `history` returned HTTP 422.

## Update the model
The adapter is read only at startup. To serve a new one: train it (`scripts/train.sh`, [training notes](training.md)),
set `ADAPTER_PATH` to the new folder, and restart the service. There is no hot reload and no version routing.

## Operating notes
- **One request at a time.** All generation runs on one dedicated thread (MLX streams are per thread, so loading and
  generating must share a thread; see the regression test in `tests/test_predictor.py`). Concurrent requests wait
  in line, so latency should grow with the queue. The service was not load-tested.
- **Logs.** Uvicorn writes one access line per request to standard output. The service does not log request
  bodies, so listening histories are not written anywhere.
- **Stopping.** Ctrl+C in the terminal that runs it.
- **Errors.** `422` means the body failed validation (for example an empty history or `samples` above 32). `502`
  means the model produced no usable answer.

## Troubleshooting
| Symptom | Cause | What to do |
|---|---|---|
| `ADAPTER_PATH does not exist` at startup | The folder is missing or mistyped | Check the path, or set `ADAPTER_PATH=none` |
| `Address already in use` | Another process holds port 8000 | Use `--port 8001`, or stop the other process |
| `There is no Stream(cpu, 0) in current thread` | Model loaded on one thread, used on another | Fixed in `ArtistPredictor`; if it returns, a change broke the one-thread rule |
| First start is slow | The 2.9 GB base model is downloading | Wait; later starts reuse the cache |

## Limits
- Local only: no authentication, no TLS, no rate limiting. Do not bind it to a public address (`--host 0.0.0.0`)
  without adding them.
- One request at a time, and no batching across requests.
- Apple silicon only (see above).
- Continuous integration (`.github/workflows/ci.yml`) runs lint and the tests with a fake predictor, so it never
  loads the real model. The check under "Check that it works" is manual.
