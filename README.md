# Arabic Book Review Sentiment Analysis (LSTM) — v3

An NLP project that classifies an Arabic book review as **positive** or
**negative** using a single **bidirectional LSTM** model, with a Streamlit
interface. This README describes the final submitted version (**v3**).

## Problem

Given a free-text Arabic review of a book, predict whether the reviewer's
opinion is positive or negative, with a confidence score. Word order and
context matter: negation words such as لا / لم / مش can flip the meaning of
a sentence.

## Dataset

**LABR — Large-Scale Arabic Book Reviews**
(https://huggingface.co/datasets/mohamedadaly/labr)

- Arabic book reviews from Goodreads, each with a rating from 1 to 5.
- Ratings are converted to sentiment: **1–2 = negative**, **4–5 = positive**,
  and neutral rating **3 is dropped**.
- After cleaning and deduplication, **47,729 binary reviews** remain.
- Stratified split: train 70%, validation 15%, test 15%. Validation and
  test are balanced (equal positive/negative), giving a balanced test set
  of **2,336 reviews**. The vocabulary is built from the training split
  only, so no test information leaks into training.

> Scope note: the assignment suggested 3,000–5,000 reviews. The first
> version followed that scope (4,000 reviews, Test F1 71.91% on Colab).
> This final v3 intentionally uses the fuller LABR data to improve the
> result, so it exceeds the suggested sample size. A compliant
> 5,000-review version of the same pipeline reached Test F1 78.70%.

## Preprocessing

Applied identically in training and in the Streamlit app:

1. Remove URLs and e-mails, Arabic diacritics (harakat) and tatweel.
2. Unify letter forms: إ/أ/آ → ا, ى → ي, ة → ه, ؤ → و, ئ → ي.
3. Keep punctuation as tokens (it ends a negation scope) and add tokens
   for emoticons and elongated words.
4. **Negation marking:** the three words after a negation word
   (لا، لم، لن، ما، مش، ...) get a `NEG_` prefix, so the model can tell
   «الكتاب جميل» from «الكتاب مش جميل».
5. Tokenize on whitespace; words appearing at least twice in training form
   the vocabulary (`<PAD>` = 0, `<UNK>` = 1).
6. Long reviews are truncated head+tail to **96 tokens**, keeping both the
   opening and the conclusion of the review.

## Model

One LSTM architecture only, as required:

`Pretrained embeddings (300d) → BiLSTM (hidden 192) → mean+max pooling → Dropout (0.40) → Linear → Sigmoid`

- Word vectors start from pretrained Arabic-news embeddings (300
  dimensions) and are fine-tuned during training.
- The bidirectional LSTM reads the review forwards and backwards; mean
  and max pooling over both directions summarize the whole review.
- Training: class-weighted `BCEWithLogitsLoss`, AdamW (lr 6e-4, weight
  decay 1e-4), cosine schedule, up to 30 epochs, early
  stopping on validation F1. The decision **threshold is chosen on the
  validation set only**; the test set is evaluated once at the end.

## Results (official Colab run, 2026-12-18)

Best epoch: **4** · Threshold (from validation): **0.49** ·
Balanced test set: **2,336 reviews**

| Split | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Test | 0.8309 | 0.8051 | 0.8733 | **0.8378** |

Confusion matrix (test): TN 921, FP 247, FN 148, TP 1020
(see `figures/confusion_matrix.png`).

The journey: v1 (in-scope 4,000 reviews) Test F1 71.91% → v2 (full data,
negation marking, pretrained embeddings) 83.31% → v3 (hidden size
128 → 192 and dropout 0.45 → 0.40, chosen on validation) **83.78%**.
Results above 85% were not reached with a single LSTM on this balanced
test set; published LABR scores in the high 80s/90s typically use the
imbalanced full set (about 84% positive, which inflates accuracy) or
additional architectures such as CNN/BERT, which this assignment excludes.

## How to run

### 1. Train (Google Colab)

Open `Arabic_Book_Review_Sentiment_LSTM_LABR_Colab_v3.ipynb` in Colab and
run all cells top to bottom. It downloads LABR and the embeddings, shows
sample reviews and plots, trains the model, evaluates on the test split,
and saves `sentiment_model.pt`, `vocab.json`, and `metrics.json`.

### 2. Streamlit app (local)

```bash
pip install -r requirements.txt
# put sentiment_model.pt (from the notebook run) next to app.py
streamlit run app.py
```

Type an Arabic review (or use the Positive / Negative / Neutral example
buttons) and click **Analyze Sentiment** to see the predicted sentiment
and confidence. The interface is in English with a model-performance
sidebar; neutral reviews are still classified as positive or negative,
usually with low confidence, because the model has two classes only.

![Streamlit interface](screenshots/streamlit_ui.jpg)

Note: `sentiment_model.pt` is not included in this repository because of
its size; the notebook regenerates it. `vocab.json` and `metrics.json`
from the official run are included.

## Limitations

- Only book reviews from Goodreads (2013); the model may not generalize to
  other domains (products, movies, social media) or newer slang.
- Binary sentiment only: neutral/mixed reviews (rating 3) were excluded,
  so mixed opinions are forced into one class.
- Word-level tokenization: unseen words become `<UNK>`.
- Sarcasm and implicit opinions are hard for one LSTM without a
  transformer.
- Star ratings are a noisy proxy for sentiment: some reviews' text does
  not match their rating.

## Files

| File | Purpose |
|------|---------|
| `Arabic_Book_Review_Sentiment_LSTM_LABR_Colab_v3.ipynb` | Training + evaluation notebook (v3) |
| `app.py` | Streamlit user interface |
| `requirements.txt` | Python dependencies for the app |
| `vocab.json`, `metrics.json` | Vocabulary and official test metrics |
| `figures/` | Rating distribution, review length, training curves, confusion matrix |
| `screenshots/` | Streamlit interface screenshots |
| `presentation_v3_english.pptx` | Project presentation (13 slides, with speaker notes) |
