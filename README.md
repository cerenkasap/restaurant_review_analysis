# Restaurant review sentiment

[![CI](https://github.com/cerenkasap/restaurant_review_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenkasap/restaurant_review_analysis/actions/workflows/ci.yml)

Tells whether a short restaurant review is positive or negative, and shows which words decided it.
It gets **90%** of unseen reviews right, against 82% for a model that counts words and 50% for
always giving the same answer.

**[Try the live demo](https://reviews.cerenkasap.ca)**

[![Demo: a review is marked positive, with the words that decided it highlighted](docs/demo.png)](https://reviews.cerenkasap.ca)

A restaurant with hundreds of reviews could use a model like this to find the unhappy ones first. The hard part is
that small words change everything: "good" and "not good" share almost every word and mean the
opposite.

## Choices

- **Sentence embeddings instead of word counts.** A small pretrained encoder turns each review into
  384 numbers that capture its meaning, and a logistic regression learns from them. With only 995
  labelled reviews, borrowing what a pretrained model already knows is worth 8 points of accuracy.
- **No text cleaning.** Removing stop words is a standard step, but the usual list contains "not",
  "no" and "nor". In my tests it lowered a word-count model from 82% to 78%.
- **A frozen encoder on a CPU.** It needs no graphics card, no API key and about 300 MB of memory, so it
  can run on a small server. Fine-tuning is a possible next step.
- **A separate score for negation.** One average would hide the hardest reviews, so I score them on
  their own and block a release that gets worse at them.

## Results

Every recipe was tested on the same splits: 5-fold cross-validation repeated 10 times. Each one
ends in a logistic regression whose penalty is tuned inside the training folds. "Counts" are TF-IDF
weights.

| Recipe | Accuracy | Gain over word counts, in points (95% interval) | Negation pairs both right |
|---|:---:|:---:|:---:|
| Always one class | 50.2% | | 0 of 48 |
| Word counts, stop words removed | 77.9% | -3.6 (-7.0 to -0.2) | 0 of 48 |
| Word counts, stop words removed but negations kept | 82.3% | +0.7 (-2.1 to 3.5) | 36 of 48 |
| Word counts (baseline) | 81.6% | | 40 of 48 |
| Character counts | 83.5% | +1.9 (-0.3 to 4.1) | 28 of 48 |
| **Sentence embeddings** | **90.0%** | **+8.4 (5.4 to 11.5)** | **42 of 48** |

A negation pair is two made-up sentences such as "The soup was fresh." and "The soup was not fresh."
A recipe gets the pair only if it calls the first positive and the second negative.

![Accuracy of each recipe on reviews with and without a negation](reports/accuracy.png)

**Negation is still the weak spot.** The model gets 86% of those reviews right, against 91% of the
others. Because 82% of reviews with a negation are negative, always answering "negative" would
already score 82% there.

## How it works

```mermaid
flowchart TB
    P([Data, code or library<br/>changes on master]) --> D[Remove repeated reviews]
    D --> S[5-fold split,<br/>repeated 10 times]
    S -->|4 training folds| T[Turn text into features,<br/>tune and fit]
    S -->|1 test fold| E[Score unseen reviews]
    T --> E
    E --> G{Quality gate}
    G -->|worse| X[Stop: keep the<br/>released model]
    G -->|passes| V[(Versioned release:<br/>model, metrics, image)]
    V -.->|metrics to beat| G
    V --> A[Demo page and API<br/>in Docker]
    A --> L[Live metrics and drift<br/>GET /metrics]
```

The encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
The scores come from cross-validation, and the released model is then fitted on all 995 reviews. To
show which words mattered, the demo scores the review again without each word and measures how far
the answer moves.

## MLOps

| Need | How it works here |
|---|---|
| Retraining | [`release-model.yml`](.github/workflows/release-model.yml) retrains when data, code or dependencies change on `master`, or on request |
| Quality gate | [`gate.py`](src/restaurant_sentiment/gate.py) stops the release if accuracy is below 87%, if fewer than 36 of the 48 negation pairs are right, if counting words handles negation as well, or if accuracy falls clearly below the released model |
| Versioning | Each [release](https://github.com/cerenkasap/restaurant_review_analysis/releases) holds the model, its metrics and the hash of its training data, with a matching Docker image |
| Rollback | Run the image of an earlier version. `GET /health` shows which version is live |
| Drift | [`drift.py`](src/restaurant_sentiment/drift.py) compares new reviews with the training reviews on length, negation, meaning and score. It can check a file, and the API checks the last 500 live reviews |
| Live monitoring | `GET /metrics` reports drift, request times and scores in the Prometheus format |

Pull requests run the same build and gate, so a worse model is caught before it is merged. The
image is also started on ARM, because the demo server uses ARM processors.

**Choices and limits**

- The API keeps four numbers for each recent review and never its text.
- GitHub Releases acts as the model registry because it needs no server.
- The deploy script blocks `/metrics` from the internet. Nothing collects the metrics or sends alerts yet.
- Visitors to a demo often click the examples, so live drift there says little about real reviews.

## Try it

You need [uv](https://docs.astral.sh/uv/). The first run downloads the encoder (about 80 MB).

```bash
git clone https://github.com/cerenkasap/restaurant_review_analysis
cd restaurant_review_analysis
uv sync --all-extras

uv run python -m restaurant_sentiment.train          # about 30 seconds on 4 cores
uv run uvicorn restaurant_sentiment.api:app          # demo at localhost:8000
uv run restaurant-sentiment "The tacos were great" "The tacos were not great"
```

```
positive  0.88  The tacos were great
negative  0.12  The tacos were not great
```

To repeat the full comparison and run the tests:

```bash
uv run python -m restaurant_sentiment.evaluate       # about 2 minutes on 4 cores
uv run python -m restaurant_sentiment.plot
uv run pytest
```

To run the demo in Docker, use `docker build -t reviews .` and then
`docker run -p 8000:8000 reviews`. The image trains the model while it builds. To put a release
online, run [`deploy/deploy.sh`](deploy/deploy.sh) on a server that already runs
[Book Finder](https://github.com/cerenkasap/book-finder). It shares that server's HTTPS proxy.

## Where it still fails

[`reports/errors.csv`](reports/errors.csv) lists the 99 reviews that the final model gets wrong in
at least half of the repeats. The common kinds are:

- **Praise phrased with a negative:** "You won't be disappointed.", "You can't beat that."
- **Figures of speech:** "Omelets are to die for!", "The live music on Fridays totally blows."
- **Lukewarm reviews:** "Food was average at best.", "The service here is fair at best."
- **Spelling:** "Food was so gooodd."

Some limits to keep in mind:

- The data is 995 short sentences, half positive and half negative. Real reviews are longer and mostly
  not balanced, so expect different numbers there.
- I picked the final recipe with the same cross-validation that scores it, so 90% may be slightly
  optimistic. The gap to the next recipe is much larger than that effect is likely to be.
- There is no "neutral" or "mixed" class.

## Project layout

```
data/                         the labelled reviews
src/restaurant_sentiment/
    data.py                   loading and removing repeats
    text.py                   negation detection, and the cleaning that is compared
    embeddings.py             the sentence encoder
    models.py                 the recipes that are compared
    evaluate.py               cross-validation, intervals and negation pairs
    plot.py                   the figure
    train.py                  fits the released models
    gate.py                   decides whether a model may be released
    drift.py                  compares new reviews with the training reviews
    explain.py                which words moved the answer
    api.py, static/           the demo page and its API
    predict.py                the command line tool
scripts/, deploy/             building, checking and running the Docker image
reports/                      metrics, errors and the figure
legacy_2022/                  the first version of this project, from 2022
tests/
```

## Data

[Restaurant Reviews on Kaggle](https://www.kaggle.com/d4rklucif3r/restaurant-reviews): 1,000
sentences, 500 positive and 500 negative. The code is under the [MIT license](LICENSE).
