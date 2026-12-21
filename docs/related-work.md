# Related work and where this project sits

Only the abstracts below were read, not the full papers, so claims are limited to what the abstracts state.

## What was read
**Epure, Deldjoo, Sguerra, Schedl, Moussallam. "Music Recommendation with Large Language Models: Challenges,
Opportunities, and Evaluation"** ([arXiv 2511.16478](https://arxiv.org/abs/2511.16478)). A perspective and review,
not a benchmark. It argues that LLMs are generative rather than ranking-based, which makes standard accuracy
metrics questionable, and that hallucinations, knowledge cutoffs, non-determinism and opaque training data make
evaluation harder. It concludes that LLM-driven music recommenders require rethinking evaluation.

**Kandagatla et al. "MusicRec: Audio, Lyrics, and Engagement Feature Enrichment for Music Recommendation"**
([arXiv 2606.00125](https://arxiv.org/abs/2606.00125)). Session-based music recommendation on LastFM-1K, extending
the E4SRec framework with audio and lyric embeddings, LLM-generated metadata and listening completion ratios. It
uses LLaMA-2-13B, Qwen2.5-7B-Instruct and LLaMA-3-70B and compares with the ID-only sequential models SASRec,
BERT4Rec and GRU4Rec. The abstract reports content features improving over ID-only baselines by up to 95% in
recall and 79% in NDCG. It gives no absolute values, and does not say what the prediction target is.

## How this project relates
- **Evaluation.** The survey's concern is that a single accuracy number hides how a generative recommender behaves.
  This project reports slices (the true artist is in the prompt, or is not), rule baselines, a fixed-seed test
  subset, and a look at what the model actually answers. That separated "learned to copy" from "can recommend",
  which the overall hit@1 alone did not show ([evaluation](evaluation.md)).
- **Hallucination and non-determinism.** Both appear here. Free-text sampling can name artists that may not exist
  (not measured in this project). Greedy runs are deterministic. Sampled runs can be seeded (`--seed`), but the
  sampled rows in the main results table were run before that existed, so a rerun would differ slightly.
- **Scale and inputs.** MusicRec works with 7B to 70B models and rich item content (audio, lyrics, engagement). This
  project uses a 1.5B model and only artist and track names. That the tuned model mostly copied recent artists is
  consistent with names alone giving a small model little to go on for discovery, but that is a hypothesis, not
  something tested here.
- **No direct comparison.** The tasks, datasets and metrics differ, so none of the papers' numbers can be compared
  with this project's.

## What this project adds
- A fully open, laptop-scale pipeline: CC0 listening data, LoRA on a 1.5B model, a local API.
- A plain negative result with evidence: fine-tuning raised hit@1 from 18.0% to 33.6% on a 500-example subset, but on
  the full test set the tuned model (34.8%) did not beat a one-line rule (35.4%), with essentially no success on new
  artists.
- A data-quality finding that affects anyone using ListenBrainz dumps: 1.2% of users produced 82.3% of listens in
  one 24-hour dump ([data card](data.md)).

## Methods behind the embedding experiment
These three were checked through a web search that returned summaries of their abstracts. The papers themselves
were not read, so only what the abstracts state is claimed. They support the method of the
[embedding experiment](embedding-experiment.md); they are not music-recommendation results to compare against.

**Levy, Goldberg. "Neural Word Embedding as Implicit Matrix Factorization"** (NeurIPS 2014,
[abstract](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html)). Shows
that skip-gram with negative sampling implicitly factorizes a word-context matrix of PMI values shifted by a
constant, and proposes a sparse Shifted Positive PMI matrix. Factorizing it with SVD matched skip-gram on word
similarity tasks, while skip-gram stayed better on analogies. This is why the experiment factorizes a PPMI matrix
instead of training a skip-gram model, and why that choice is a simplification.

**Levy, Goldberg, Dagan. "Improving Distributional Similarity with Lessons Learned from Word Embeddings"**
(TACL 2015, [page](https://aclanthology.org/Q15-1016/)). Argues that much of the gain of word embeddings comes from
design choices and hyperparameters, and adapts word2vec's smoothing of the sampling distribution to PPMI. The
experiment uses its smoothing exponent of 0.75 without tuning it; a later replication reported a different best
value, so 0.75 is a default and not a measured optimum.

**Barkan, Koenigstein. "Item2Vec: Neural Item Embedding for Collaborative Filtering"**
([arXiv 1603.04259](https://arxiv.org/abs/1603.04259), 2016). Casts item-based collaborative filtering in the word
embedding framework, and reports performance comparable to an SVD-based item similarity method. That is the
premise of treating each listener's artists as a "sentence".

## Not done
A literature search beyond these papers, and any reading of their full text.
