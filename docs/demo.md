# Demo script (about 3 minutes)

A walkthrough that shows the working system and then tells the truth about the results.
The recording itself is not part of the repository.

## Before recording
- Plug the laptop in, and keep it awake: `caffeinate -dims` in a spare terminal.
- Close other apps that use the GPU.
- Start the API in one terminal and leave it running. The model loads once at startup.
  ```bash
  uv run uvicorn api:create_app --factory --app-dir src --port 8000
  ```
- Check it: `curl -s http://127.0.0.1:8000/health` should show the model and the adapter path.
- Open <http://127.0.0.1:8000/docs> in a browser, and have the results table in `docs/evaluation.md` ready.
- Run each request once before recording, so you know what it returns. Sampled answers differ between runs.

## Script
**0:00 to 0:25. The question and the data.**
"Given someone's last 20 listens, who do they play next? I used public ListenBrainz listening data, one day with
8.8 million listens. 1.2% of users made 82% of the listens, which is not human behavior, so I filtered them out,
and I split by listener so the test listeners were never seen in training."

**0:25 to 1:45. The live API** (the files are in `docs/demo/`).
1. Open `/docs`, expand `POST /predict`, and point out the fields: `history`, `samples`, `temperature`.
2. A listener who keeps replaying one band:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
     -d @docs/demo/repeat_heavy.json | python3 -m json.tool
   ```
   Measured on the tuned adapter: `Pixies` with 8 of 8 votes in about 1.4 seconds.
3. Same history with `"temperature": 0` (greedy): one answer, about 0.3 seconds. Explain that sampling draws 8
   answers and ranks them by how often each appears.
4. A listener with varied taste: `-d @docs/demo/varied.json`. Say that the answers are a spread, not a confident
   single guess.

**1:45 to 2:40. The results, honestly.**
Show the table from `docs/evaluation.md`.
- On a 500-example subset the untuned model gets 18.0% right on the first guess; the tuned model gets 33.6%.
- But the simple rule "guess the previous artist" gets 35.4% on the full test set, and the tuned model 34.8%. It
  does not beat the rule.
- On artists the listener had not played in the last 20 listens, it got 3 of 1,597 right at greedy decoding.
- "It learned to copy. Fine-tuning worked, but discovering new music is still unsolved here."

**2:40 to 3:00. What is next.**
"The honest next step is giving the model more to work with than names, such as tags or similar-artist data, and a
bigger test set for the new-artist cases. I would also try a second model size."

## Cautions
- At `"temperature": 1.0` the model sometimes returns names that may not be real artists. Use the default (0.7) or
  greedy for the demo, or show it deliberately as a known limit.
- Requests are handled one at a time. Do not send two at once while recording.
- If a request returns a 500 error, read the server terminal. A `Stream(cpu, 0)` message means the model is being
  called from the wrong thread; `ArtistPredictor` was changed to prevent this (see the evaluation PR).
- If port 8000 is busy: `lsof -i :8000`.
