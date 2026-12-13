#!/usr/bin/env python3
"""Train SimpleRNN + LSTM SMS spam classifiers and export them for the web UI.

Dataset: UCI SMS Spam Collection (dataset/SMSSpamCollection),
5,574 messages (ham 4,827 / spam 747) — the same source as Kaggle's
uciml/sms-spam-collection-dataset.

Pipeline:
  clean -> deduplicate -> stratified 70/15/15 split (seed 42)
  -> tokenizer fitted on train only (vocab cap 10,000, OOV token)
  -> pre-padding to the 95th-percentile length
  -> Embedding(128) -> SimpleRNN(64) / LSTM(64) -> Dropout(0.3) -> Sigmoid
  -> Adam(lr=0.001), batch 32, max 30 epochs, balanced class weights,
     early stopping on validation accuracy.

Embeddings are trained from scratch (no pretrained vectors).
Models are exported to models/rnn and models/lstm in TensorFlow.js format,
and models/config.json is written for the web UI.

Requirements: tensorflow, scikit-learn, pandas, numpy, tensorflowjs
Run from the project root:  python training/train_sms.py
"""
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (LSTM, Dense, Dropout, Embedding, Input,
                                     SimpleRNN)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "SMSSpamCollection"
NAMES = ["ham", "spam"]
SUFFIXES = {
    "Embedding": ["embeddings"],
    "SimpleRNN": ["kernel", "recurrent_kernel", "bias"],
    "LSTM": ["kernel", "recurrent_kernel", "bias"],
    "Dense": ["kernel", "bias"],
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+")
HTML_RE = re.compile(r"<[^>]+>")
REPEAT_RE = re.compile(r"(.)\1{2,}")


def clean_text(text: str) -> str:
    """Cleaning mirrored exactly in assets/js/app.js."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = REPEAT_RE.sub(r"\1", text)  # freeee -> free
    return " ".join(text.split())


def main():
    df = pd.read_csv(DATA, sep="\t", header=None, names=["label", "text"],
                     quoting=3)
    print(f"Loaded {len(df)} messages:", df["label"].value_counts().to_dict())
    df["cleaned"] = df["text"].apply(clean_text)
    df = df[df["cleaned"].str.strip() != ""].copy()
    n_before = len(df)
    df = df.drop_duplicates(subset=["cleaned"], keep="first").copy()
    print(f"Duplicates removed: {n_before - len(df)} | rows left: {len(df)}")
    df["y"] = (df["label"] == "spam").astype(int)

    X, y = df["cleaned"].tolist(), df["y"].to_numpy()
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=15 / 85, random_state=SEED, stratify=y_temp)
    print(f"Splits: train {len(X_train)} | val {len(X_val)} | test {len(X_test)}")
    print(f"Majority baseline: {(1 - y_test.mean()) * 100:.2f}%")

    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}

    tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)  # train only: no leakage
    vocab_size = min(10000, len(tokenizer.word_index) + 1)
    max_len = int(min(100, np.percentile(
        [len(t.split()) for t in X_train], 95)))
    print(f"Vocab {vocab_size} | max_len {max_len} | padding=pre")

    def padded(texts):
        return pad_sequences(tokenizer.texts_to_sequences(texts),
                             maxlen=max_len, padding="pre",
                             truncating="post")

    X_train_pad, X_val_pad, X_test_pad = (padded(X_train), padded(X_val),
                                          padded(X_test))

    def build(kind):
        recurrent = SimpleRNN(64) if kind == "rnn" else LSTM(64)
        model = Sequential([Input(shape=(max_len,)),
                            Embedding(vocab_size, 128), recurrent,
                            Dropout(0.3), Dense(1, activation="sigmoid")])
        model.build((None, max_len))
        return model

    # Example messages for the UI: first test messages of each class.
    orig = dict(zip(df["cleaned"], df["text"]))
    examples = []
    for cls, count in ((1, 3), (0, 2)):
        picked = 0
        for text, label in zip(X_test, y_test):
            if label == cls and 6 <= len(text.split()) <= 30 and \
                    all(e["cleaned"] != text for e in examples):
                examples.append({"text": orig[text], "cleaned": text,
                                 "true_label": NAMES[cls]})
                picked += 1
                if picked == count:
                    break

    # One-click test cases for the UI: 6 spam + 6 ham from the test set.
    picked = {1: [], 0: []}
    for text, label in zip(X_test, y_test):
        if 6 <= len(text.split()) <= 30 and len(picked[label]) < 6:
            picked[label].append({"text": orig[text],
                                  "true_label": NAMES[label]})
    test_cases = []
    for spam_case, ham_case in zip(picked[1], picked[0]):
        test_cases.extend([spam_case, ham_case])

    for kind, label in (("rnn", "SimpleRNN"), ("lstm", "LSTM")):
        print(f"\n===== Training {label} =====")
        model = build(kind)
        model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                      loss="binary_crossentropy", metrics=["accuracy"])
        callbacks = [
            EarlyStopping(monitor="val_accuracy", mode="max", patience=5,
                          restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_accuracy", mode="max", factor=0.5,
                              patience=2, min_lr=1e-5),
        ]
        t0 = time.time()
        model.fit(X_train_pad, y_train, validation_data=(X_val_pad, y_val),
                  epochs=30, batch_size=32, class_weight=class_weight,
                  callbacks=callbacks, verbose=2)
        prob = model.predict(X_test_pad, verbose=0).ravel()
        pred = (prob >= 0.5).astype(int)
        print(f"\n{label}: accuracy {accuracy_score(y_test, pred) * 100:.2f}% "
              f"| macro F1 {f1_score(y_test, pred, average='macro'):.4f} "
              f"| {time.time() - t0:.0f}s")
        print(classification_report(y_test, pred, target_names=NAMES,
                                    digits=4))
        print(confusion_matrix(y_test, pred))
        export_tfjs(model, kind)

    config = {"maxLen": max_len, "vocabSize": vocab_size,
              "wordIndex": tokenizer.word_index, "examples": examples,
              "testCases": test_cases}
    (ROOT / "models" / "config.json").write_text(json.dumps(config))
    print("\nDone. Web models in models/rnn and models/lstm.")


def export_tfjs(model, kind):
    """Export to TensorFlow.js layers format.

    tensorflowjs_converter's Keras 3 path emits an InputLayer key TF.js
    cannot read and Keras-3 weight names, so we keep its topology, fix the
    InputLayer key, and rewrite the weights manifest + shard from the
    trained weights using TF.js layer names.
    """
    tmp = ROOT / "training" / f"{kind}_model.keras"
    model.save(tmp)
    out_dir = ROOT / "models" / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "tensorflowjs.converters.converter",
         "--input_format=keras_keras", "--output_format=tfjs_layers_model",
         str(tmp), str(out_dir)],
        check=True, capture_output=True, text=True)
    for stray in ("config.json", "metadata.json", "model.weights.h5"):
        p = ROOT / "training" / stray
        if p.exists():
            p.unlink()

    entries = []
    for layer in model.layers:
        cname = type(layer).__name__
        if cname not in SUFFIXES:
            continue
        for suffix, arr in zip(SUFFIXES[cname], layer.get_weights()):
            entries.append((f"{layer.name}/{suffix}",
                            np.asarray(arr, dtype=np.float32)))
    blob = b"".join(arr.tobytes(order="C") for _, arr in entries)
    shard = "group1-shard1of1.bin"
    for old in out_dir.glob("group1-shard*.bin"):
        old.unlink()
    (out_dir / shard).write_bytes(blob)

    mj = json.loads((out_dir / "model.json").read_text())
    for layer in mj["modelTopology"]["model_config"]["config"]["layers"]:
        if layer["class_name"] == "InputLayer" and \
                "batch_shape" in layer["config"]:
            layer["config"]["batchInputShape"] = \
                layer["config"].pop("batch_shape")
    mj["weightsManifest"] = [{
        "paths": [shard],
        "weights": [{"name": n, "shape": list(a.shape), "dtype": "float32"}
                    for n, a in entries],
    }]
    (out_dir / "model.json").write_text(json.dumps(mj))
    print(f"{kind}: TF.js export {len(blob) / 1e6:.2f} MB -> {out_dir}")


if __name__ == "__main__":
    main()
