from pathlib import Path
from functools import lru_cache
from threading import RLock
from time import perf_counter
import re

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
    load_start = perf_counter()

    original_open = builtins.open
    embedding_init = tf.keras.layers.Embedding.__init__
    dense_init = tf.keras.layers.Dense.__init__
    glorot_init = tf.keras.initializers.GlorotUniform.__init__
    orthogonal_init = tf.keras.initializers.Orthogonal.__init__

    def compatible_embedding_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return embedding_init(self, *args, **kwargs)

    def compatible_dense_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return dense_init(self, *args, **kwargs)

    def compatible_glorot_init(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return glorot_init(self, *args, **kwargs)

    def compatible_orthogonal_init(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return orthogonal_init(self, *args, **kwargs)

    tf.keras.layers.Embedding.__init__ = compatible_embedding_init
    tf.keras.layers.Dense.__init__ = compatible_dense_init
    tf.keras.initializers.GlorotUniform.__init__ = compatible_glorot_init
    tf.keras.initializers.Orthogonal.__init__ = compatible_orthogonal_init

    def utf8_open(file, mode="r", *args, **kwargs):

        if "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "utf-8"

        return original_open(file, mode, *args, **kwargs)

    builtins.open = utf8_open

    try:
        model = tf.keras.models.load_model(
            MODEL_DIR / "bilstm/bilstm_best.keras",
            compile=False
        )
        print(
            "MODEL LOAD TIMING:"
            f" BiLSTM V3 loaded in "
            f"{perf_counter() - load_start:.3f}s"
        )
        return model
    finally:
        builtins.open = original_open
        tf.keras.layers.Embedding.__init__ = embedding_init
        tf.keras.layers.Dense.__init__ = dense_init
        tf.keras.initializers.GlorotUniform.__init__ = glorot_init
        tf.keras.initializers.Orthogonal.__init__ = orthogonal_init


@lru_cache(maxsize=1)
def load_distilroberta():

    import torch
    import torch.nn as nn
    load_start = perf_counter()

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

    print(
        "MODEL LOAD TIMING:"
        f" DistilRoBERTa V3 loaded in "
        f"{perf_counter() - load_start:.3f}s"
    )
    return tokenizer, encoder, classifier


def predict_bilstm(text):

    import tensorflow as tf

    start = perf_counter()
    load_start = perf_counter()

    model = load_bilstm()
    print(
        "MODEL LOAD TIMING:"
        f" BiLSTM V3 cache/load call in "
        f"{perf_counter() - load_start:.3f}s"
    )

    preprocessing_start = perf_counter()
    model_input = tf.constant([text])
    print(
        "PREPROCESSING TIME:"
        f" BiLSTM V3 in "
        f"{perf_counter() - preprocessing_start:.3f}s"
    )

    prediction_start = perf_counter()
    score = model(
        model_input,
        training=False
    ).numpy().reshape(-1)[0]
    print(
        "PREDICTION TIME:"
        f" BiLSTM V3 in "
        f"{perf_counter() - prediction_start:.3f}s"
    )

    return create_prediction(
        "BiLSTM V3",
        score,
        "Human-written",
        perf_counter() - start
    )


def predict_distilroberta(text):

    import torch

    start = perf_counter()
    load_start = perf_counter()

    tokenizer, encoder, classifier = load_distilroberta()
    print(
        "MODEL LOAD TIMING:"
        f" DistilRoBERTa V3 cache/load call in "
        f"{perf_counter() - load_start:.3f}s"
    )

    preprocessing_start = perf_counter()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    )
    print(
        "PREPROCESSING TIME:"
        f" DistilRoBERTa V3 in "
        f"{perf_counter() - preprocessing_start:.3f}s"
    )

    prediction_start = perf_counter()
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
    print(
        "PREDICTION TIME:"
        f" DistilRoBERTa V3 in "
        f"{perf_counter() - prediction_start:.3f}s"
    )

    return create_prediction(
        "DistilRoBERTa V3",
        score,
        "Human-written",
        perf_counter() - start
    )


def analyze_text(text, selection="both", progress_callback=None):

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
            if progress_callback:
                progress_callback("model", 1, 2 if selection == "both" else 1, "BiLSTM V3")
            predictions.append(predict_bilstm(text))

        if selection in ["both", "distilroberta"]:
            if progress_callback:
                progress_callback("model", 2 if selection == "both" else 1, 2 if selection == "both" else 1, "DistilRoBERTa V3")
            predictions.append(predict_distilroberta(text))

    word_count = len(text.split())

    return {
        "type": "text",
        "text": text,
        "word_count": word_count,
        "predictions": predictions,
        "overall": overall_assessment(
            predictions,
            "Human-written",
            word_count
        ),
        "total_time": round(perf_counter() - start, 3)
    }


def _predict_bilstm_batch(texts):
    import tensorflow as tf

    model = load_bilstm()
    scores = model(tf.constant(texts), training=False).numpy().reshape(-1)
    return [float(score) for score in scores]


def _predict_distilroberta_batch(texts):
    import torch

    tokenizer, encoder, classifier = load_distilroberta()
    inputs = tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    )

    with torch.inference_mode():
        hidden = encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        features = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )
        scores = torch.sigmoid(classifier(features)).reshape(-1).tolist()

    return [float(score) for score in scores]


def _sentence_candidates(text):
    words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text)
    common = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "has", "have", "in", "is", "it", "of", "on", "or", "that",
        "the", "their", "this", "to", "was", "were", "with", "we", "you"
    }
    candidates = []
    seen = set()

    for word in words:
        key = word.lower()
        if key not in common and len(word) >= 3 and key not in seen:
            candidates.append(word)
            seen.add(key)
        if len(candidates) >= 6:
            break

    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9'-]*\s+[A-Za-z][A-Za-z0-9'-]*)\b",
        text
    ):
        phrase = match.group(1).strip()
        if len(phrase.split()) == 2:
            candidates.append(phrase)
        if len(candidates) >= 8:
            break

    return candidates[:8]


def explain_saved_text(result, model_index):
    predictions = result.get("predictions", [])
    if result.get("type") != "text" or not 0 <= model_index < len(predictions):
        raise ValueError("Invalid text model selection.")

    prediction = predictions[model_index]
    name = prediction["model"]
    text = result.get("text", "")
    if not text:
        raise ValueError("The original text is unavailable. Analyze the text again.")

    candidates = _sentence_candidates(text)
    if not candidates:
        return {
            "available": False,
            "reason": "No suitable words or phrases were found for removal testing."
        }

    modified_texts = []
    for candidate in candidates:
        escaped = re.escape(candidate)
        modified = re.sub(
            r"\b" + escaped + r"\b",
            "",
            text,
            count=1,
            flags=re.IGNORECASE
        )
        modified = re.sub(r"\s+", " ", modified).strip()
        modified_texts.append(modified or "[empty]")

    with MODEL_LOCK:
        if name == "BiLSTM V3":
            modified_scores = _predict_bilstm_batch(modified_texts)
            original_score = _predict_bilstm_batch([text])[0]
        elif name == "DistilRoBERTa V3":
            modified_scores = _predict_distilroberta_batch(modified_texts)
            original_score = _predict_distilroberta_batch([text])[0]
        else:
            raise ValueError("Unsupported text model.")

    tests = []
    for candidate, modified_score in zip(candidates, modified_scores):
        score_change = (modified_score - original_score) * 100
        tests.append({
            "text": candidate,
            "modified_ai_score": round(modified_score * 100, 2),
            "score_change": round(score_change, 2),
            "effect": (
                "decreases AI score" if score_change < -0.05
                else "increases AI score" if score_change > 0.05
                else "little or no change"
            )
        })

    ai_supporting = sorted(
        (test for test in tests if test["score_change"] < -0.05),
        key=lambda test: test["score_change"]
    )[:4]
    human_supporting = sorted(
        (test for test in tests if test["score_change"] > 0.05),
        key=lambda test: test["score_change"],
        reverse=True
    )[:4]

    return {
        "available": True,
        "original_ai_score": round(original_score * 100, 2),
        "word_count": len(text.split()),
        "classification_threshold": 50,
        "tests": tests,
        "ai_supporting": ai_supporting,
        "human_supporting": human_supporting,
        "estimate_disclaimer": (
            "These results estimate model behaviour for this sample. "
            "They do not prove AI authorship or human authorship."
        )
    }