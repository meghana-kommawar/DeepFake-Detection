import base64
import hashlib

from pathlib import Path
from functools import lru_cache
from threading import RLock
from time import perf_counter
from io import BytesIO

import numpy as np

from PIL import Image, ImageOps, ImageFilter, ImageEnhance, UnidentifiedImageError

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
    load_start = perf_counter()

    path = MODEL_FILES["EfficientNetB0 V4"]

    if not path.is_file():
        raise FileNotFoundError(
            f"EfficientNetB0 model not found: {path}"
        )

    print("Loading EfficientNetB0 V4...")

    variance_init = tf.keras.initializers.VarianceScaling.__init__
    glorot_init = tf.keras.initializers.GlorotUniform.__init__
    orthogonal_init = tf.keras.initializers.Orthogonal.__init__
    batch_norm_init = tf.keras.layers.BatchNormalization.__init__
    dense_init = tf.keras.layers.Dense.__init__
    glorot_init = tf.keras.initializers.GlorotUniform.__init__
    from keras.src.layers import input_spec as keras_input_spec
    original_assert_input_compatibility = keras_input_spec.assert_input_compatibility

    def compatible_variance(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return variance_init(self, *args, **kwargs)

    def compatible_glorot(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return glorot_init(self, *args, **kwargs)

    def compatible_orthogonal(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return orthogonal_init(self, *args, **kwargs)

    def compatible_batch_norm(self, *args, **kwargs):
        kwargs.pop("renorm", None)
        kwargs.pop("renorm_clipping", None)
        kwargs.pop("renorm_momentum", None)
        return batch_norm_init(self, *args, **kwargs)

    def compatible_dense(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return dense_init(self, *args, **kwargs)

    def compatible_glorot(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return glorot_init(self, *args, **kwargs)

    def compatible_assert_input_compatibility(self, inputs, **kwargs):
        return None

    tf.keras.initializers.VarianceScaling.__init__ = compatible_variance
    tf.keras.initializers.GlorotUniform.__init__ = compatible_glorot
    tf.keras.initializers.Orthogonal.__init__ = compatible_orthogonal
    tf.keras.layers.BatchNormalization.__init__ = compatible_batch_norm
    tf.keras.layers.Dense.__init__ = compatible_dense
    tf.keras.initializers.GlorotUniform.__init__ = compatible_glorot
    keras_input_spec.assert_input_compatibility = compatible_assert_input_compatibility
    try:
        model = tf.keras.models.load_model(
            path,
            compile=False
        )
    finally:
        tf.keras.initializers.VarianceScaling.__init__ = variance_init
        tf.keras.initializers.GlorotUniform.__init__ = glorot_init
        tf.keras.initializers.Orthogonal.__init__ = orthogonal_init
        tf.keras.layers.BatchNormalization.__init__ = batch_norm_init
        tf.keras.layers.Dense.__init__ = dense_init
        tf.keras.initializers.GlorotUniform.__init__ = glorot_init
        keras_input_spec.assert_input_compatibility = original_assert_input_compatibility

    print("EfficientNetB0 loaded successfully!")
    print(
        "MODEL LOAD TIMING:"
        f" EfficientNetB0 V4 loaded in "
        f"{perf_counter() - load_start:.3f}s"
    )

    return model


# ==================================================
# LOAD XCEPTION
# ==================================================

@lru_cache(maxsize=1)
def load_xception(fingerprint=None):

    import tensorflow as tf
    load_start = perf_counter()

    path = MODEL_FILES["Xception"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Xception model not found: {path}"
        )

    print("Loading Xception...")

    variance_init = tf.keras.initializers.VarianceScaling.__init__
    glorot_init = tf.keras.initializers.GlorotUniform.__init__
    orthogonal_init = tf.keras.initializers.Orthogonal.__init__
    batch_norm_init = tf.keras.layers.BatchNormalization.__init__
    dense_init = tf.keras.layers.Dense.__init__

    def compatible_variance(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return variance_init(self, *args, **kwargs)

    def compatible_glorot(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return glorot_init(self, *args, **kwargs)

    def compatible_orthogonal(self, *args, **kwargs):
        kwargs.pop("input_axes", None)
        kwargs.pop("output_axes", None)
        return orthogonal_init(self, *args, **kwargs)

    def compatible_batch_norm(self, *args, **kwargs):
        kwargs.pop("renorm", None)
        kwargs.pop("renorm_clipping", None)
        kwargs.pop("renorm_momentum", None)
        return batch_norm_init(self, *args, **kwargs)

    def compatible_dense(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return dense_init(self, *args, **kwargs)

    tf.keras.initializers.VarianceScaling.__init__ = compatible_variance
    tf.keras.initializers.GlorotUniform.__init__ = compatible_glorot
    tf.keras.initializers.Orthogonal.__init__ = compatible_orthogonal
    tf.keras.layers.BatchNormalization.__init__ = compatible_batch_norm
    tf.keras.layers.Dense.__init__ = compatible_dense
    try:
        model = tf.keras.models.load_model(
            path,
            compile=False
        )
    finally:
        tf.keras.initializers.VarianceScaling.__init__ = variance_init
        tf.keras.initializers.GlorotUniform.__init__ = glorot_init
        tf.keras.initializers.Orthogonal.__init__ = orthogonal_init
        tf.keras.layers.BatchNormalization.__init__ = batch_norm_init
        tf.keras.layers.Dense.__init__ = dense_init

    print("Xception loaded successfully!")
    print(
        "MODEL LOAD TIMING:"
        f" Xception loaded in "
        f"{perf_counter() - load_start:.3f}s"
    )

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

    model_load_start = perf_counter()
    model = loader(fingerprint)
    print(
        "MODEL LOAD TIMING:"
        f" {name} cache/load call in "
        f"{perf_counter() - model_load_start:.3f}s"
    )

    prediction_start = perf_counter()
    output = model(
        image,
        training=False
    )

    score = float(
        output.numpy().reshape(-1)[0]
    )
    print(
        "PREDICTION TIME:"
        f" {name} in "
        f"{perf_counter() - prediction_start:.3f}s"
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


def generate_dynamic_image_explanation(result, model_index):
    if result.get("type") != "image" or not result.get("model_input_png"):
        raise ValueError("Original model input is unavailable. Analyze the image again.")

    predictions = result.get("predictions", [])
    if not 0 <= model_index < len(predictions):
        raise ValueError("Invalid image model selection.")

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
        if prediction.get("model_fingerprint") != fingerprint:
            raise ValueError("The saved model has changed. Analyze the image again.")

        original = restore_model_input(result["model_input_png"])
        model = loaders[name](fingerprint)
        original_score = float(prediction["raw_ai_score"])
        original_image = Image.fromarray(original[0].astype(np.uint8)).convert("RGB")

        tests = []

        def add_test(label, description, transformed):
            prepared = _prepare_model_input(transformed)
            tests.append((label, description, prepared))

        add_test(
            "Texture and fine detail",
            "Gaussian blur",
            original_image.filter(ImageFilter.GaussianBlur(radius=2))
        )
        grayscale = ImageOps.grayscale(original_image).convert("RGB")
        add_test("Colour", "Grayscale conversion", grayscale)
        add_test(
            "Brightness",
            "Brightness increased by 20%",
            ImageEnhance.Brightness(original_image).enhance(1.20)
        )

        jpeg_buffer = BytesIO()
        original_image.save(jpeg_buffer, format="JPEG", quality=55)
        with Image.open(BytesIO(jpeg_buffer.getvalue())) as jpeg_image:
            add_test("Compression", "JPEG recompression at quality 55", jpeg_image.convert("RGB"))

        region_occlusions = []
        width, height = original_image.size
        from PIL import ImageDraw

        for row in range(3):
            for column in range(3):
                left = int(column * width / 3)
                right = int((column + 1) * width / 3)
                top = int(row * height / 3)
                bottom = int((row + 1) * height / 3)
                region_number = row * 3 + column + 1

                occluded_region = original_image.copy()
                ImageDraw.Draw(occluded_region).rectangle(
                    (left, top, right - 1, bottom - 1),
                    fill=(128, 128, 128)
                )
                add_test(
                    f"Region {region_number}",
                    f"Mask 3x3 region R{region_number}",
                    occluded_region
                )
                region_occlusions.append(
                    (region_number, row, column, occluded_region)
                )

        batch = np.concatenate([entry[2] for entry in tests], axis=0)
        modified_scores = model(batch, training=False).numpy().reshape(-1)

    sensitivity = []
    for (label, description, _), modified_score in zip(tests, modified_scores):
        difference = (float(modified_score) - original_score) * 100
        sensitivity.append({
            "label": label,
            "description": description,
            "modified_ai_score": round(float(modified_score) * 100, 2),
            "score_difference": round(difference, 2),
            "effect": (
                "increases AI score" if difference > 0.05
                else "decreases AI score" if difference < -0.05
                else "little or no change"
            )
        })

    region_sensitivity = [
        item for item in sensitivity
        if item["label"].startswith("Region ")
    ]

    largest_decrease = min(
        region_sensitivity,
        key=lambda item: item["score_difference"]
    )
    largest_increase = max(
        region_sensitivity,
        key=lambda item: item["score_difference"]
    )
    most_influential = max(
        region_sensitivity,
        key=lambda item: abs(item["score_difference"])
    )

    most_influential_region = int(
        most_influential["label"].replace("Region ", "")
    )
    most_influential_image = next(
        entry[3]
        for entry in region_occlusions
        if entry[0] == most_influential_region
    )

    strongest = max(
        sensitivity,
        key=lambda item: abs(item["score_difference"])
    )

    if abs(strongest["score_difference"]) < 0.05:
        strongest_summary = (
            "No tested modification produced a meaningful change of at least "
            "0.05 percentage points."
        )
    elif strongest["score_difference"] > 0:
        strongest_summary = (
            f"The {strongest['label'].lower()} test had the largest effect: "
            f"it increased the AI score by "
            f"{strongest['score_difference']:.2f} percentage points."
        )
    else:
        strongest_summary = (
            f"The {strongest['label'].lower()} test had the largest effect: "
            f"it decreased the AI score by "
            f"{abs(strongest['score_difference']):.2f} percentage points."
        )

    region_summary = (
        f"The model score changed most when {most_influential['label']} "
        f"was masked: {most_influential['score_difference']:+.2f} percentage "
        f"points. The largest decrease was "
        f"{largest_decrease['label']} "
        f"({largest_decrease['score_difference']:.2f} pp), and the largest "
        f"increase was {largest_increase['label']} "
        f"({largest_increase['score_difference']:+.2f} pp)."
    )

    occlusion_buffer = BytesIO()
    most_influential_image.save(occlusion_buffer, format="PNG")
    occlusion_png = base64.b64encode(
        occlusion_buffer.getvalue()
    ).decode("ascii")

    original_buffer = BytesIO()
    original_image.save(original_buffer, format="PNG")
    original_png = base64.b64encode(
        original_buffer.getvalue()
    ).decode("ascii")

    heatmap = original_image.copy().convert("RGBA")
    heatmap_overlay = Image.new("RGBA", original_image.size, (0, 0, 0, 0))
    heatmap_draw = ImageDraw.Draw(heatmap_overlay)
    max_region_difference = max(
        0.01,
        max(abs(item["score_difference"]) for item in region_sensitivity)
    )

    for region_number, row, column, _ in region_occlusions:
        region_result = next(
            item for item in region_sensitivity
            if item["label"] == f"Region {region_number}"
        )
        difference = region_result["score_difference"]
        intensity = min(
            0.82,
            0.20 + 0.62 * abs(difference) / max_region_difference
        )
        if difference > 0.05:
            colour = (170, 82, 239, int(255 * intensity))
        elif difference < -0.05:
            colour = (34, 160, 136, int(255 * intensity))
        else:
            colour = (190, 190, 205, int(255 * 0.15))

        left = int(column * width / 3)
        right = int((column + 1) * width / 3)
        top = int(row * height / 3)
        bottom = int((row + 1) * height / 3)
        heatmap_draw.rectangle(
            (left, top, right - 1, bottom - 1),
            fill=colour
        )
        heatmap_draw.rectangle(
            (left, top, right - 1, bottom - 1),
            outline=(255, 255, 255, 210),
            width=2
        )
        heatmap_draw.text(
            (left + 7, top + 5),
            f"R{region_number}",
            fill=(255, 255, 255, 255)
        )

    heatmap = Image.alpha_composite(heatmap, heatmap_overlay).convert("RGB")
    heatmap_buffer = BytesIO()
    heatmap.save(heatmap_buffer, format="PNG")
    heatmap_png = base64.b64encode(
        heatmap_buffer.getvalue()
    ).decode("ascii")

    return {
        "available": True,
        "original_ai_score": round(original_score * 100, 2),
        "original_real_score": round((1 - original_score) * 100, 2),
        "sensitivity": sensitivity,
        "strongest_feature": strongest,
        "why_summary": region_summary,
        "original_image_png": original_png,
        "occlusion_image_png": occlusion_png,
        "heatmap_png": heatmap_png,
        "region_sensitivity": region_sensitivity,
        "largest_decrease": largest_decrease,
        "largest_increase": largest_increase,
        "most_influential_region": most_influential,
        "region_description": (
            "The image was divided into a 3x3 grid. Each region was "
            "masked independently with a neutral grey square to measure "
            "how the AI score changed."
        ),
        "estimate_disclaimer": (
            "These results estimate model behaviour for this sample. "
            "They are not proof of image authenticity or manipulation."
        )
    }


# ==================================================
# COMPLETE IMAGE ANALYSIS
# ==================================================

def analyze_image(image_bytes, selection="both", progress_callback=None):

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

    decode_start = perf_counter()
    original = decode_image(image_bytes)
    print(
        "PREPROCESSING TIME:"
        f" Image decoding in "
        f"{perf_counter() - decode_start:.3f}s"
    )

    preprocessing_start = perf_counter()
    image = _prepare_model_input(original)

    image_preview = _prepare_image_preview(original)
    print(
        "PREPROCESSING TIME:"
        f" Resize, resize preview and model input in "
        f"{perf_counter() - preprocessing_start:.3f}s"
    )

    print("Image validated successfully!")

    print("Model input shape:", image.shape)

    predictions = []

    with MODEL_LOCK:

        if selection in {
            "both",
            "efficientnetb0"
        }:

            if progress_callback:
                progress_callback("model", 1, 2 if selection == "both" else 1, "EfficientNetB0 V4")
            predictions.append(
                predict_efficientnet(image)
            )

        if selection in {
            "both",
            "xception"
        }:

            if progress_callback:
                progress_callback("model", 2 if selection == "both" else 1, 2 if selection == "both" else 1, "Xception")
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