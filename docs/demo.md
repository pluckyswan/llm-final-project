# Demo talk track (about 5 minutes)

A draft for the recording. The words are suggestions to be said in your own voice; the numbers and the commands are
checked against the repository and a live run on 2026-12-21. The recording itself is not part of the repository.

The shape: show that it works, then tell the truth about how well, then say what was learned and what comes next.
The honest part is the strongest part, because the evidence for it is strong.

## Slides
[`docs/slides.html`](slides.html) is a 17-slide deck that follows the talk track beat by beat. Open it in a browser.
Arrow keys move between slides, N shows speaker notes, and each chart has a "View data" table. Slides 1 to 4 are the
question, the data and the model. Slides 5 to 8 are screenshots of the API page and of three runs of
`scripts/demo_predict.py`, so the demo can be shown without running it live; the speaker notes say how to run it if
someone asks. Slides 9 to 15 are the result, what was tried, what is next and what was learned, and slides 16 and 17
are reference (numbers to remember, likely questions). The screenshots are in `slides-img/` next to the deck. It works
offline apart from the font, which falls back to the system font.

## Before recording
- Plug the laptop in, and keep it awake with `caffeinate -dims` in a spare terminal.
- Close apps that use a lot of memory. The running service holds about 3.1 GB.
- Start the API in one terminal and leave it running. The model loads once, in about 2 seconds with a warm cache.
  ```bash
  uv run uvicorn api:create_app --factory --app-dir src --port 8000
  ```
- Check it: `curl -s http://127.0.0.1:8000/health` shows the model and the adapter path.
- Open three things: <http://127.0.0.1:8000/docs>, the results table in the [README](../README.md), and a terminal with a
  large font.
- Run each request once before recording. Sampled answers differ between runs, so say what you see, not what you saw
  in rehearsal.
- Rehearse once against a timer. Record two takes if you can.

## Talk track
**0:00 to 0:30. The question.**
> "Given someone's last 20 listens, who do they play next? It's the problem behind music queues and radio features. I
> wanted to build it with a small language model on a laptop, and, more than that, find out honestly how well it
> works."

**0:30 to 1:00. The data.**
> "I used public ListenBrainz listening data: one day, 8.8 million listens. About 1% of accounts made over 80% of the
> listens, which isn't human behavior, so I filtered them out. I split by listener, so the people I test on were never
> seen in training. I didn't use Spotify data because its developer policy forbids training models on it."

**1:00 to 1:30. The model.**
> "The model is Qwen2.5-1.5B-Instruct, fine-tuned with LoRA. Instead of retraining all 1.5 billion numbers, LoRA trains
> a small add-on, 0.34% of the model, saved as a 21 megabyte file. It took about an hour on this laptop."

**1:30 to 2:45. The live API.** (files in `docs/demo/`)
1. Show `/docs` and point at the three inputs: `history`, `samples`, `temperature`.
2. A listener who keeps replaying one band:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
     -d @docs/demo/repeat_heavy.json | python3 -m json.tool
   ```
   Last measured: `Pixies`, 8 of 8 votes, about 1.5 seconds.
   > "It draws 8 answers and ranks them by how often each appears. All 8 agree, so it's confident."
3. Same listener, greedy (`"temperature": 0`): one answer, about 0.3 seconds.
4. A listener with varied taste: `-d @docs/demo/varied.json`. Last measured: Radiohead 3, Taylor Swift 2, Deftones 2, The
   Police 1.
   > "Here the answers are split. That spread is the model telling me it isn't sure. Agreement is a confidence signal."

**2:45 to 3:45. The result, honestly.** Show the README table.
> "Fine-tuning worked: on a 500-example subset the untuned model gets 18% right on the first guess, the tuned one 34%.
> But a one-line rule, 'guess the artist they just played,' gets 35.4% on the full 3,320 test examples, and my model
> gets 34.8%. It doesn't beat the rule. And on artists the listener hadn't played in the last 20 listens, it got 3
> right out of 1,597. It learned to copy."
> "That makes sense: people play albums, so the next listen is the same artist about 39% of the time when it comes
> within six minutes. Copying is the cheapest pattern that pays, and that's what it found."

**3:45 to 4:30. What I tried.**
> "So I tested ideas, and each one was measured, not assumed. Agreement among the 8 answers is a useful confidence
> signal: when all 8 agree, the model is right 84% of the time, on 28% of prompts. For new artists I built embeddings,
> vectors learned from who listens to what. They name the next new artist in their top 5 about 3% to 4% of the time,
> against 2% to 3% for simple counts and 1% for popularity. That's small, but it's the only discovery signal I found.
> And about 10% of the 'new' artists were ones the listener had already played that day, so my definition of 'new'
> was too strict."

**4:30 to 5:00. What's next.**
> "The evidence points to two stages: retrieve a shortlist of candidates, then let the model choose. I measured the
> ceiling: a 30-name list contains the right new artist 15 to 17% of the time. Whether a small model can pick well from
> it is the open question, and it's the next experiment. Public descriptions of how Spotify splits the work look the
> same: a recommender picks, and the language model handles language."

**Close (10 seconds).** One sentence of your own on what you learned. Something like: the language model wasn't where
the taste comes from, and finding that out with a proper evaluation was the point.

## Numbers to remember
| Number | What it is | Where it is documented |
|---|---|---|
| 8.8M listens, 1.2% of users made 82.3% | The data and why heavy accounts were dropped | [data card](data.md) |
| 59 minutes, 0.34%, 21 MB | Training time, share of weights trained, adapter size | [training](training.md) |
| 18.0% to 33.6% | Untuned to tuned, first guess, 500 examples | [evaluation](evaluation.md) |
| 34.8% vs. 35.4% | Tuned model vs. "previous artist" rule, full 3,320 | [evaluation](evaluation.md) |
| 3 of 1,597 | New-artist examples the model got right | [evaluation](evaluation.md) |
| 83.7% on 28.2% | Right when all 8 samples agree, share of prompts | [technique fit](technique-fit.md) |
| 3.13% / 3.94% vs. 2.07% / 2.76% | Embedding vs. counts, new-artist hit@5, one and two days | [embedding experiment](embedding-experiment.md) |
| 9.96% | New targets the listener had played earlier that day | [technique fit](technique-fit.md) |
| 15.4% to 17.2% | A 30-name candidate list contains the next new artist | [retrieval direction](retrieval-direction.md) |

## Questions you may get
Short answers, each checked against the docs. Add your own reasoning where a question asks for it.
- **Why doesn't the model beat the simple rule?** About a third of next listens repeat the previous artist, and a
  learned ranker on the same listens also only matched the rule, so the 20 listens hold little more to find.
- **Why split by listener?** So no test listener appeared in training ([data card](data.md)).
- **What is LoRA?** A small trained add-on layer in place of retraining every weight.
- **Did you use RAG?** No. RAG supplies facts to a model at question time. The closest idea here, retrieving
  candidates for the model to choose from, was measured but not built ([retrieval direction](retrieval-direction.md)).
- **Would a bigger model help?** Not tested. My reasoning is that the limit is information, not model size, but that is
  a hypothesis.
- **Is it production-ready?** It is a local service with no authentication that handles one request at a time
  ([deployment](deployment.md)).
- **How sure are the numbers?** Test listeners were held out and baselines compared, but there are only 332 test
  listeners, so the intervals are optimistic ([evaluation](evaluation.md)).

## Cautions
- At `"temperature": 1.0` the model sometimes returns names that may not be real artists. Use the default (0.7) or
  greedy, or show it deliberately as a known limit.
- Requests are handled one at a time. Do not send two at once while recording.
- If a request returns a 500 error, read the server terminal. A `Stream(cpu, 0)` message means the model is being
  called from the wrong thread; `ArtistPredictor` runs it on one dedicated thread to prevent that.
- If port 8000 is busy: `lsof -i :8000`.
- Keep the whole thing under 5 minutes. If it runs long, cut the "What I tried" beat to two sentences.
