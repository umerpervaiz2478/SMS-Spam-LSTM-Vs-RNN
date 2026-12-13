# SMS Spam Detector — SimpleRNN vs LSTM

A deep learning SMS spam detector that compares two recurrent neural network
architectures — **SimpleRNN** and **LSTM** — on the
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
Both models run **entirely in the browser** with TensorFlow.js: type any SMS and
see both verdicts with spam/ham probabilities. No server, no API keys, no data
leaves the page. A **one-click testing panel** runs 12 held-out test messages
through both models and scores them against the true labels.

## Results

Held-out test set: **762 messages** (675 ham, 87 spam), never seen in training.

| Metric         | SimpleRNN | LSTM       |
|----------------|-----------|------------|
| Accuracy       | 96.98%    | **97.11%** |
| Macro F1       | 0.927     | **0.930**  |
| Spam precision | 84.78%    | **85.71%** |
| Spam recall    | 89.66%    | 89.66%     |
| Spam F1        | 0.872     | **0.876**  |
| Ham F1         | 0.983     | **0.984**  |

Confusion matrices (rows = true, columns = predicted):

```
SimpleRNN                LSTM
          ham   spam             ham   spam
ham       661     14     ham     662     13
spam        9     78     spam      9     78
```

Both models catch 78 of 87 spam messages. LSTM edges ahead on accuracy and
precision. A majority-class baseline (always predicting "ham") scores 88.58% —
both models beat it by more than 8 points while actually detecting spam.

## Dataset

UCI SMS Spam Collection: **5,574 messages** (4,827 ham / 747 spam) — the same
source as Kaggle's `uciml/sms-spam-collection-dataset`. After removing 491
duplicate messages, 5,080 remain, split stratified **70/15/15** (train 3,556 /
validation 762 / test 762) with seed 42.

## Method

- **Cleaning** (identical in Python and JavaScript): lowercase, strip links,
  emails, digits and punctuation, collapse repeated letters (`freeee → free`).
- **Tokenization**: vocabulary of 6,336 words fitted on the training split only
  (cap 10,000, `<OOV>` for unseen words) — no test leakage.
- **Padding**: sequences pre-padded to length 33 (95th percentile), so real words
  sit right before the recurrent layer's final state.
- **Architecture** (both models): `Embedding(128) → SimpleRNN(64) / LSTM(64) →
  Dropout(0.3) → Dense(1, sigmoid)`. Embeddings trained from scratch.
- **Training**: Adam (lr 0.001), batch 32, up to 30 epochs, balanced class
  weights for the spam minority, early stopping on validation accuracy.

## Project structure

```
SMS-Spam-Detector/
├── index.html                  # the web UI
├── SMS_Spam_RNN_vs_LSTM.ipynb  # full notebook: EDA, training, evaluation
├── assets/
│   ├── css/style.css
│   └── js/app.js               # in-browser inference (TensorFlow.js)
├── models/
│   ├── config.json             # vocabulary, sequence length, examples
│   ├── rnn/                    # SimpleRNN in TF.js format
│   └── lstm/                   # LSTM in TF.js format
├── dataset/
│   └── SMSSpamCollection       # UCI SMS Spam Collection
├── training/
│   └── train_sms.py            # retrain + re-export both models
├── vercel.json
└── README.md
```

## Run locally

The page loads model files with `fetch`, so open it through a local server
(double-clicking the HTML file will not work):

```bash
npx serve .
# or
python -m http.server 8000
```

Then open the printed URL in your browser.

## Deploy on Vercel

This is a static site — no build step.

1. Push this folder to a GitHub repository.
2. On [vercel.com](https://vercel.com), choose **Add New → Project** and import
   the repository.
3. Framework Preset: **Other**. Leave Build Command and Output Directory empty.
4. Click **Deploy**. Done — every push to the main branch redeploys automatically.

Alternatively, from this folder: `npx vercel --prod`

## Retrain the models

```bash
pip install tensorflow scikit-learn pandas numpy tensorflowjs
python training/train_sms.py
```

This retrains both models and rewrites `models/rnn`, `models/lstm` and
`models/config.json`. Refresh the page to use the new models.

## Notes

- Browser predictions were verified against the Python models: maximum
  probability difference below 1e-8 on the example messages.
- The TensorFlow.js converter's Keras 3 output needs two fixes before TF.js can
  load it (InputLayer key and weight names); `training/train_sms.py` applies
  both during export.
