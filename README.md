# Restaurant review sentiment

[![CI](https://github.com/cerenkasap/restaurant_review_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenkasap/restaurant_review_analysis/actions/workflows/ci.yml)

Is a one-sentence restaurant review positive or negative? This project started in 2022 as a
TF-IDF model with 77% accuracy. When I went back to its mistakes, I found that a standard cleaning step was
deleting the word "not". Fixing that, and then moving to sentence embeddings, took
cross-validated accuracy **from 78% to 90%** on the same reviews.

**[Try the live demo](https://reviews.cerenkasap.ca):** type a review and watch both models read it.

| Review | After the 2022 cleaning |
|---|---|
| The crust is good. | `crust good` |
| The crust is **not** good. | `crust good` |

NLTK's English stop word list contains "not", "no" and "nor", so these two reviews became the
same input. No classifier could tell them apart, and the 2022 project had compared six.

The demo runs both models side by side and shows what each one reads:

[![Demo: the 2022 model reads "crust good" and says positive, the rebuilt model says negative](docs/demo.png)](https://reviews.cerenkasap.ca)

## Results

Every recipe was tested on the same splits: 5-fold cross-validation repeated 10 times. Each one
ends in a logistic regression whose penalty is tuned inside the training folds.

| Recipe | Accuracy | Gain over 2022, in points (95% interval) | Negation pairs both right |
|---|:---:|:---:|:---:|
| Always one class | 50.2% | | 0 of 48 |
| 2022 cleaning + TF-IDF | 77.9% | | 0 of 48 |
| 2022 cleaning, negations kept | 82.3% | +4.4 (1.9 to 6.9) | 36 of 48 |
| Raw text, word TF-IDF | 81.6% | +3.6 (0.2 to 7.0) | 40 of 48 |
| Raw text, character TF-IDF | 83.5% | +5.5 (2.9 to 8.1) | 28 of 48 |
| **Sentence embeddings** | **90.0%** | **+12.0 (8.9 to 15.1)** | **42 of 48** |

A negation pair is two made-up sentences such as "The soup was fresh." and "The soup was not fresh."
A recipe gets the pair only if it calls the first positive and the second negative.

![Accuracy of each recipe on reviews with and without a negation](reports/accuracy.png)

What I take from this:

- **Three words were worth 4 points.** Keeping "not", "no" and "nor" changes nothing else in the
  2022 recipe.
- **The 2022 model was worse than guessing on reviews with a negation.** 82% of those reviews are
  negative, so always answering "negative" scores 82%. The 2022 recipe scored 69%.
- **Negation is still the weak spot.** The final model gets 86% there, only 4 points above that
  guess, against 91% on other reviews.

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

The final recipe turns each review into 384 numbers with
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a small
pretrained sentence encoder, and trains a logistic regression on them. The encoder is not
fine-tuned. It runs locally on a CPU, with no API key. The scores come from cross-validation, and the
released model is then fitted on all 995 reviews.

## MLOps

| Need | How it works here |
|---|---|
| Retraining | [`release-model.yml`](.github/workflows/release-model.yml) retrains when data, code or dependencies change on `master`, or on request |
| Quality gate | [`gate.py`](src/restaurant_sentiment/gate.py) stops the release if accuracy is below 87%, if fewer than 36 of the 48 negation pairs are right, or if accuracy falls clearly below the released model |
| Versioning | Each [release](https://github.com/cerenkasap/restaurant_review_analysis/releases) holds the model, its metrics and the hash of its training data, with a matching Docker image |
| Rollback | Run the image of an earlier version. `GET /health` shows which version is live |
| Drift | [`drift.py`](src/restaurant_sentiment/drift.py) compares new reviews with the training reviews on length, negation, meaning and score. It can check a file, and the API checks the last 500 live reviews |
| Live monitoring | `GET /metrics` reports drift, request times, scores and how often the two models disagree, in the Prometheus format |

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

## What was wrong in 2022

The original scripts are in [`legacy_2022/`](legacy_2022). Rerunning that model gives the same 77%
on its 200 test reviews. These were the problems:

| Problem | Effect | Now |
|---|---|---|
| Stop word removal deleted "not" | Opposite reviews became identical | The final recipe reads the raw text |
| TF-IDF was fitted on all reviews before the split | Test text leaked into the features. The effect was small: a clean fit scores 78% | Features are fitted inside each training fold |
| One split with 200 test reviews | The 95% margin is about 6 points either way | 50 train and test splits, with intervals |
| Confusion matrix labels were swapped | "Positive" and "Negative" were the wrong way round | Rebuilt from the predictions |
| 79% was described as training accuracy | It was the cross-validation score. Training accuracy was 95% | Only scores on unseen reviews are reported |

## Project layout

```
data/                         the labelled reviews
src/restaurant_sentiment/
    data.py                   loading and removing repeats
    text.py                   the 2022 cleaning and negation detection
    embeddings.py             the sentence encoder
    models.py                 the recipes that are compared
    evaluate.py               cross-validation, intervals and negation pairs
    plot.py                   the figure
    train.py                  fits the released models
    gate.py                   decides whether a model may be released
    drift.py                  compares new reviews with the training reviews
    explain.py                what each model reads, and which words matter
    api.py, static/           the demo page and its API
    predict.py                the command line tool
scripts/, deploy/             building, checking and running the Docker image
reports/                      metrics, errors and the figure
legacy_2022/                  the original scripts and notebook
tests/
```

## Data

[Restaurant Reviews on Kaggle](https://www.kaggle.com/d4rklucif3r/restaurant-reviews): 1,000
sentences, 500 positive and 500 negative. The code is under the [MIT license](LICENSE).
