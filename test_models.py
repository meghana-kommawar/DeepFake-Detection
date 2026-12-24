import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn

from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

print("=" * 65)
print("DEEPFAKE MODEL VERIFICATION")
print("=" * 65)

# ==========================================
# 1. BiLSTM V3
# ==========================================

print("\nLoading BiLSTM V3...")

bilstm = tf.keras.models.load_model(
    MODEL_DIR / "text/bilstm/bilstm_best.keras",
    compile=False
)

sample_text = (
    "Yesterday, I visited my college and met my friends. "
    "We discussed our upcoming project presentation "
    "and completed the remaining work together."
)

bilstm_score = float(
    bilstm(
        tf.constant([sample_text]),
        training=False
    ).numpy().reshape(-1)[0]
)

print("BiLSTM loaded successfully!")
print(f"AI score: {bilstm_score * 100:.2f}%")

# ==========================================
# 2. DistilRoBERTa V3
# ==========================================

print("\nLoading DistilRoBERTa V3...")

distil_path = MODEL_DIR / "text/distilroberta"

tokenizer = AutoTokenizer.from_pretrained(
    str(distil_path / "encoder"),
    local_files_only=True
)

encoder = AutoModel.from_pretrained(
    str(distil_path / "encoder"),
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
        distil_path / "distilroberta_classifier.pt",
        map_location="cpu",
        weights_only=True
    )
)

classifier.eval()

inputs = tokenizer(
    sample_text,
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

    distil_score = torch.sigmoid(
        classifier(features)
    ).item()

print("DistilRoBERTa loaded successfully!")
print(f"AI score: {distil_score * 100:.2f}%")

# ==========================================
# 3. EfficientNetB0 V4
# ==========================================

print("\nLoading EfficientNetB0 V4...")

efficientnet = tf.keras.models.load_model(
    MODEL_DIR / "images/efficientnetb0/efficientnetb0_best.keras",
    compile=False
)

# Synthetic image used only to verify inference
sample_image = np.full(
    (1, 224, 224, 3),
    128,
    dtype=np.float32
)

efficientnet_score = float(
    efficientnet(
        sample_image,
        training=False
    ).numpy().reshape(-1)[0]
)

print("EfficientNetB0 loaded successfully!")
print(f"Test AI score: {efficientnet_score * 100:.2f}%")

# ==========================================
# 4. Xception
# ==========================================

print("\nLoading Xception...")

xception = tf.keras.models.load_model(
    MODEL_DIR / "images/xception/xception_best.keras",
    compile=False
)

xception_score = float(
    xception(
        sample_image,
        training=False
    ).numpy().reshape(-1)[0]
)

print("Xception loaded successfully!")
print(f"Test AI score: {xception_score * 100:.2f}%")

# ==========================================
# FINAL VERIFICATION
# ==========================================

scores = [
    bilstm_score,
    distil_score,
    efficientnet_score,
    xception_score
]

assert all(
    np.isfinite(score) and 0 <= score <= 1
    for score in scores
), "Invalid prediction score"

print("\n" + "=" * 65)
print("ALL FOUR MODELS VERIFIED SUCCESSFULLY!")
print("=" * 65)
print("Models are ready for Flask integration.")