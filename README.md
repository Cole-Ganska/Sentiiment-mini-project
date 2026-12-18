# Sentiment Analysis Mini Project

A small Python script that labels text as Positive, Negative, or Neutral using NLTK's VADER model.

## Setup

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the VADER lexicon (about 90 KB), so it needs an internet connection.

## Run

```bash
python sentiment.py                       # type sentences, get predictions
python evaluate.py                        # 15-sentence evaluation
python -m pytest                          # unit tests
```

It can also be imported:

```python
from sentiment import predict_sentiment

predict_sentiment("I love this phone")
# {'text': 'I love this phone', 'sentiment': 'Positive', 'score': 0.6369}
```

## How it works

VADER is a lexicon and rule-based model. Each word it knows has a human-rated score, and rules adjust for things like negation, punctuation, and intensifiers. The result is a compound score from -1 to +1:

| Compound score | Label |
| --- | --- |
| 0.05 or higher | Positive |
| Between -0.05 and 0.05 | Neutral |
| -0.05 or lower | Negative |

I chose VADER because it is fast, runs without a GPU or API key, and has a built-in way to express neutral. It is also easy to trace why it made a prediction. The trade-off is that it scores words and does not understand context.

## Input checks

- Empty or whitespace-only text raises `ValueError`.
- Anything that is not a string raises `TypeError`.

The interactive program shows empty input as a readable error and does not crash.

## Results

11 of 15 correct (73%): Positive 4/5, Negative 3/5, Neutral 4/5. Full output is in [results/test_results.txt](results/test_results.txt).

The set is small and hand-written, and it includes some deliberately hard sentences. The 73% shows how the model behaves on these examples. It is not an estimate of real-world accuracy.

## Error analysis

**1. "Oh great, my flight got cancelled again."** Expected Negative, predicted Positive (+0.4767).

VADER scores "great" at +3.1 and "cancelled" at only -1.0, so the positive word wins. It has no concept of sarcasm. Without "Oh great," the same sentence scores -0.2500 and is labeled correctly.

**2. "Please share the quarterly report with the finance team."** Expected Neutral, predicted Positive (+0.5423).

The lexicon gives "please" +1.3 and "share" +1.2. Here they are just the wording of a routine request, but VADER reads politeness as positive feeling. Changing it to "Send the quarterly report to the finance team" scores 0.0000.

The other two misses ("twice as fast" and "nobody ever called me back") both scored exactly 0. None of their words are in the lexicon, so in this model Neutral can mean "no emotion" or "no words I recognize."

## Possible improvement

Run the same test set through a Hugging Face transformer trained on three sentiment classes. It uses the whole sentence as context, which should help with implied sentiment, at the cost of a much larger download and slower predictions.

## Troubleshooting

If the lexicon download fails (common on macOS because of Python's SSL certificates), install it manually:

```bash
mkdir -p ~/nltk_data/sentiment
curl -L -o ~/nltk_data/sentiment/vader_lexicon.zip https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/sentiment/vader_lexicon.zip
```
