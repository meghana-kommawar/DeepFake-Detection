import base64
import hashlib

from pathlib import Path
from functools import lru_cache
from threading import RLock
from time import perf_counter
from io import BytesIO

import numpy as np

from PIL import Image, ImageOps, UnidentifiedImageError

from .prediction_utils import (
    create_prediction,
    overall_assessment
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "images"

MODEL_LOCK = RLock()

IMAGE_SIZE = (224, 224)

MAX_IMAGE_PIXELS = 25_000_000

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "BMP",
    "WEBP"
}

MODEL_FILES = {
    "EfficientNetB0 V4": (
        MODEL_DIR
        / "efficientnetb0"
        / "efficientnetb0_best.keras"
    ),

    "Xception": (
        MODEL_DIR
        / "xception"
        / "xception_best.keras"
    )
}


class InvalidImageError(ValueError):
    pass


# ==================================================
# MODEL VERIFICATION
# ==================================================

@lru_cache(maxsize=4)
def _model_digest(path, size, modified_ns):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def model_fingerprint(model_name):

    path = MODEL_FILES[model_name]

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    stat = path.stat()

    return _model_digest(
        str(path),
        stat.st_size,
        stat.st_mtime_ns
    )


# ==================================================
# LOAD EFFICIENTNETB0
# ==================================================

@lru_cache(maxsize=1)
def load_efficientnet(fingerprint=None):

    import tensorflow as tf

    path = MODEL_FILES["EfficientNetB0 V4"]

    if not path.is_file():
        raise FileNotFoundError(
            f"EfficientNetB0 model not found: {path}"
        )

    print("Loading EfficientNetB0 V4...")

    model = tf.keras.models.load_model(
        path,
        compile=False
    )

    print("EfficientNetB0 loaded successfully!")

    return model


# ==================================================
# LOAD XCEPTION
# ==================================================

@lru_cache(maxsize=1)
def load_xception(fingerprint=None):

    import tensorflow as tf

    path = MODEL_FILES["Xception"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Xception model not found: {path}"
        )

    print("Loading Xception...")

    model = tf.keras.models.load_model(
        path,
        compile=False
    )

    print("Xception loaded successfully!")

    return model


# ==================================================
# VALIDATE AND DECODE IMAGE
# ==================================================

def decode_image(image_bytes):

    if not image_bytes:
        raise InvalidImageError(
            "Please upload an image."
        )

    try:

        with Image.open(BytesIO(image_bytes)) as image:

            if image.format not in SUPPORTED_FORMATS:

                raise InvalidImageError(
                    "Unsupported image format. "
                    "Please upload JPG, JPEG, PNG, "
                    "BMP or WEBP."
                )

            if (
                image.width * image.height
                > MAX_IMAGE_PIXELS
            ):

                raise InvalidImageError(
                    "Image resolution is too large. "
                    "Maximum allowed resolution "
                    "is 25 megapixels."
                )

            # Read the image pixels and verify decoding.

            image.load()

            # Correct image orientation.

            image = ImageOps.exif_transpose(image)

            # Convert grayscale or RGBA images to RGB.

            return image.convert("RGB")

    except InvalidImageError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError
    ) as error:

        raise InvalidImageError(
            "The uploaded image is corrupted, "
            "unsupported or cannot be opened."
        ) from error


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

def _prepare_model_input(image):

    resized = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        resized,
        dtype=np.float32
    )

    # Both saved models already contain
    # their required preprocessing layers.
    # Preserve the 0-255 pixel range.

    return np.expand_dims(
        array,
        axis=0
    )


def preprocess_image(image_bytes):

    image = decode_image(image_bytes)

    return _prepare_model_input(image)


# ==================================================
# CREATE IMAGE PREVIEW
# ==================================================

def _prepare_image_preview(image):

    preview = image.copy()

    preview.thumbnail(
        (1000, 1000),
        Image.Resampling.LANCZOS
    )

    buffer = BytesIO()

    preview.save(
        buffer,
        format="JPEG",
        quality=85,
        optimize=True
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def create_image_preview(image_bytes):

    image = decode_image(image_bytes)

    return _prepare_image_preview(image)


# ==================================================
# SAVE MODEL INPUT FOR GRAD-CAM
# ==================================================

def serialize_model_input(image):

    pixels = image[0].astype(np.uint8)

    buffer = BytesIO()

    Image.fromarray(pixels).save(
        buffer,
        format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def restore_model_input(encoded):

    raw = base64.b64decode(
        encoded,
        validate=True
    )

    with Image.open(BytesIO(raw)) as image:

        if (
            image.format != "PNG"
            or image.mode != "RGB"
            or image.size != IMAGE_SIZE
        ):

            raise ValueError(
                "Stored model input is invalid."
            )

        array = np.asarray(
            image,
            dtype=np.float32
        )

        return np.expand_dims(
            array,
            axis=0
        )


# ==================================================
# GRAD-CAM OVERLAY
# ==================================================

def create_gradcam_overlay(image, heatmap_png):

    original_array = np.clip(
        image[0],
        0,
        255
    ).astype(np.uint8)

    original_image = Image.fromarray(
        original_array
    ).convert("RGB")

    heatmap_bytes = base64.b64decode(
        heatmap_png,
        validate=True
    )

    with Image.open(
        BytesIO(heatmap_bytes)
    ) as heatmap:

        heatmap = heatmap.convert("RGB")

        heatmap = heatmap.resize(
            original_image.size,
            Image.Resampling.BILINEAR
        )

        overlay = Image.blend(
            original_image,
            heatmap,
            alpha=0.40
        )

        buffer = BytesIO()

        overlay.save(
            buffer,
            format="PNG"
        )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


# ==================================================
# EXPLAINABLE AI
# ==================================================

def generate_explanation(model, image, score):

    start = perf_counter()

    try:

        from .image_explainability import (
            explain_image_prediction
        )

        explanation = explain_image_prediction(
            model,
            image,
            score
        )

        if (
            explanation.get("available")
            and explanation.get("heatmap_png")
        ):

            try:

                explanation["overlay_png"] = (
                    create_gradcam_overlay(
                        image,
                        explanation["heatmap_png"]
                    )
                )

            except Exception as error:

                print(
                    "Grad-CAM overlay error:",
                    error
                )

                explanation["overlay_png"] = None

    except Exception as error:

        print(
            "Explainability error:",
            error
        )

        explanation = {
            "available": False,
            "reason": (
                "Feature explanation could not "
                "be generated. The original "
                "classification is still available."
            )
        }

    elapsed = round(
        perf_counter() - start,
        3
    )

    return explanation, elapsed


# ==================================================
# IMAGE PREDICTION
# ==================================================

def _predict_image_model(image, name, loader):

    start = perf_counter()

    fingerprint = model_fingerprint(name)

    model = loader(fingerprint)

    output = model(
        image,
        training=False
    )

    score = float(
        output.numpy().reshape(-1)[0]
    )

    result = create_prediction(
        name,
        score,
        "Real image",
        perf_counter() - start
    )

    # Store the original score and model information
    # for on-demand Grad-CAM.

    result["raw_ai_score"] = score

    result["model_fingerprint"] = fingerprint

    result["gradcam_status"] = "pending"

    print(
        f"{name}: "
        f"{result['prediction']} | "
        f"AI score: {result['ai_score']}%"
    )

    return result


def predict_efficientnet(image):

    return _predict_image_model(
        image,
        "EfficientNetB0 V4",
        load_efficientnet
    )


def predict_xception(image):

    return _predict_image_model(
        image,
        "Xception",
        load_xception
    )


# ==================================================
# ON-DEMAND GRAD-CAM
# ==================================================

def explain_saved_image(result, model_index):

    if (
        result.get("type") != "image"
        or not result.get("model_input_png")
    ):

        raise ValueError(
            "Original model input is unavailable. "
            "Please analyze the image again."
        )

    predictions = result.get("predictions", [])

    if not 0 <= model_index < len(predictions):
        raise ValueError("Invalid model selection.")

    prediction = predictions[model_index]

    name = prediction["model"]

    loaders = {
        "EfficientNetB0 V4": load_efficientnet,
        "Xception": load_xception
    }

    if name not in loaders:
        raise ValueError("Unsupported image model.")

    with MODEL_LOCK:

        fingerprint = model_fingerprint(name)

        if (
            prediction.get("model_fingerprint")
            != fingerprint
        ):

            raise ValueError(
                "The saved model has changed. "
                "Please analyze the image again."
            )

        image = restore_model_input(
            result["model_input_png"]
        )

        model = loaders[name](fingerprint)

        return generate_explanation(
            model,
            image,
            prediction["raw_ai_score"]
        )


# ==================================================
# COMPLETE IMAGE ANALYSIS
# ==================================================

def analyze_image(image_bytes, selection="both"):

    if selection not in {
        "both",
        "efficientnetb0",
        "xception"
    }:

        raise ValueError(
            "Invalid image model selection."
        )

    start = perf_counter()

    print("\n" + "=" * 60)
    print("IMAGE ANALYSIS STARTED")
    print("=" * 60)

    # Decode the image only once.

    original = decode_image(image_bytes)

    image = _prepare_model_input(original)

    image_preview = _prepare_image_preview(original)

    print("Image validated successfully!")

    print("Model input shape:", image.shape)

    predictions = []

    with MODEL_LOCK:

        if selection in {
            "both",
            "efficientnetb0"
        }:

            predictions.append(
                predict_efficientnet(image)
            )

        if selection in {
            "both",
            "xception"
        }:

            predictions.append(
                predict_xception(image)
            )

    final_assessment = overall_assessment(
        predictions,
        "Real image"
    )

    model_input_png = serialize_model_input(image)

    elapsed = round(
        perf_counter() - start,
        3
    )

    print("Overall assessment:", final_assessment)

    print("Prediction time:", elapsed, "seconds")

    print("IMAGE ANALYSIS COMPLETED")

    print("=" * 60)

    # Grad-CAM is not generated here.
    # It is calculated when requested from results page.

    return {
        "type": "image",

        "image_preview": image_preview,

        "model_input_png": model_input_png,

        "predictions": predictions,

        "overall": final_assessment,

        "total_time": elapsed
    }