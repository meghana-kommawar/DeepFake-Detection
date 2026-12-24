from pathlib import Path
from functools import lru_cache
from threading import RLock
from time import perf_counter

from .prediction_utils import (
    create_prediction,
    overall_assessment
)

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models/text"

MODEL_LOCK = RLock()


@lru_cache(maxsize=1)
def load_bilstm():

    import builtins
    import tensorflow as tf

    original_open = builtins.open

    def utf8_open(file, mode="r", *args, **kwargs):

        if "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "utf-8"

        return original_open(file, mode, *args, **kwargs)

    builtins.open = utf8_open

    try:
        return tf.keras.models.load_model(
            MODEL_DIR / "bilstm/bilstm_best.keras",
            compile=False
        )
    finally:
        builtins.open = original_open


@lru_cache(maxsize=1)
def load_distilroberta():

    import torch
    import torch.nn as nn

    from transformers import AutoTokenizer, AutoModel

    path = MODEL_DIR / "distilroberta"

    tokenizer = AutoTokenizer.from_pretrained(
        str(path / "encoder"),
        local_files_only=True
    )

    encoder = AutoModel.from_pretrained(
        str(path / "encoder"),
        local_files_only=True,
        add_pooling_layer=False
    )

    encoder.eval()

    classifier = nn.Sequential(
        nn.LayerNorm(768),
        nn.Linear(768, 128),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(128, 1)
    )

    classifier.load_state_dict(
        torch.load(
            path / "distilroberta_classifier.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    classifier.eval()

    return tokenizer, encoder, classifier


def predict_bilstm(text):

    import tensorflow as tf

    start = perf_counter()

    model = load_bilstm()

    score = model(
        tf.constant([text]),
        training=False
    ).numpy().reshape(-1)[0]

    return create_prediction(
        "BiLSTM V3",
        score,
        "Human-written",
        perf_counter() - start
    )


def predict_distilroberta(text):

    import torch

    start = perf_counter()

    tokenizer, encoder, classifier = load_distilroberta()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    )

    with torch.inference_mode():

        hidden = encoder(**inputs).last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1)
        mask = mask.to(hidden.dtype)

        features = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        score = torch.sigmoid(
            classifier(features)
        ).item()

    return create_prediction(
        "DistilRoBERTa V3",
        score,
        "Human-written",
        perf_counter() - start
    )


def analyze_text(text, selection="both"):

    text = text.strip()

    if not text:
        raise ValueError("Please enter some text.")

    if selection not in {
        "both",
        "bilstm",
        "distilroberta"
    }:
        raise ValueError("Invalid text model selection.")

    start = perf_counter()

    predictions = []

    with MODEL_LOCK:

        if selection in ["both", "bilstm"]:
            predictions.append(predict_bilstm(text))

        if selection in ["both", "distilroberta"]:
            predictions.append(predict_distilroberta(text))

    word_count = len(text.split())

    return {
        "type": "text",
        "word_count": word_count,
        "predictions": predictions,
        "overall": overall_assessment(
            predictions,
            "Human-written",
            word_count
        ),
        "total_time": round(perf_counter() - start, 3)
    }