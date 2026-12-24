import base64
import math

from io import BytesIO

import numpy as np
from PIL import Image

import tensorflow as tf


# ==================================================
# IDENTIFY THE FINAL CLASSIFICATION LAYER
# ==================================================

def is_output_layer(layer):

    return (
        isinstance(layer, tf.keras.layers.Dense)
        and layer.units == 1
        and getattr(
            layer.activation,
            "__name__",
            ""
        ) == "sigmoid"
    )


# ==================================================
# FIND GLOBAL AVERAGE POOLING
# ==================================================

def contains_pooling(model):

    for layer in model.layers:

        if isinstance(
            layer,
            tf.keras.layers.GlobalAveragePooling2D
        ):
            return True

        if isinstance(layer, tf.keras.Model):

            if contains_pooling(layer):
                return True

    return False


# ==================================================
# FIND CLASSIFICATION OUTPUT
# ==================================================

def contains_classifier(model):

    for layer in model.layers:

        if is_output_layer(layer):

            return True

        if isinstance(layer, tf.keras.Model):

            if contains_classifier(layer):

                return True

    return False


# ==================================================
# EXTRACT INTERNAL MODEL FEATURES
# ==================================================

def trace_model(model, inputs):

    layers = model.layers

    pooling_layers = [

        layer for layer in layers

        if isinstance(
            layer,
            tf.keras.layers.GlobalAveragePooling2D
        )
    ]

    output_layers = [

        layer for layer in layers

        if is_output_layer(layer)
    ]

    nested_pooling = any(

        isinstance(layer, tf.keras.Model)
        and contains_pooling(layer)

        for layer in layers
    )

    # Build a probe for the feature map
    # or the classifier feature vector.

    if pooling_layers or (
        output_layers and not nested_pooling
    ):

        outputs = [model.outputs[0]]

        if pooling_layers:

            outputs.append(
                pooling_layers[-1].input
            )

        if output_layers:

            outputs.append(
                output_layers[-1].input
            )

        probe = tf.keras.Model(

            inputs=model.inputs,

            outputs=outputs
        )

        values = probe(
            inputs,
            training=False
        )

        score = values[0]

        index = 1

        feature_map = None

        classifier_features = None

        classifier_layer = None

        if pooling_layers:

            feature_map = values[index]

            index += 1

        if output_layers:

            classifier_features = values[index]

            classifier_layer = output_layers[-1]

        return (

            score,

            feature_map,

            classifier_features,

            classifier_layer
        )

    # Use the original model directly when
    # it contains no relevant explanation layer.

    if not contains_pooling(model) and not contains_classifier(model):

        return (

            model(
                inputs,
                training=False
            ),

            None,

            None,

            None
        )

    # Process nested encoder/classifier wrappers.

    current = inputs

    feature_map = None

    classifier_features = None

    classifier_layer = None

    for layer in layers:

        if isinstance(
            layer,
            tf.keras.layers.InputLayer
        ):

            continue

        if isinstance(
            layer,
            tf.keras.Model
        ):

            (
                current,
                fmap,
                features,
                dense

            ) = trace_model(
                layer,
                current
            )

            if fmap is not None:

                feature_map = fmap

            if features is not None:

                classifier_features = features

                classifier_layer = dense

        else:

            if is_output_layer(layer):

                classifier_features = current

                classifier_layer = layer

            current = layer(
                current,
                training=False
            )

    return (

        current,

        feature_map,

        classifier_features,

        classifier_layer
    )


# ==================================================
# CREATE GRAD-CAM HEATMAP
# ==================================================

def create_heatmap(feature_map, gradients):

    if gradients is None:

        return None

    # Average gradients for each feature channel.

    weights = tf.reduce_mean(

        gradients,

        axis=(1, 2)
    )

    # Calculate the weighted activation map.

    heatmap = tf.reduce_sum(

        feature_map
        * weights[:, None, None, :],

        axis=-1
    )

    # Keep positive influence on the AI class.

    heatmap = tf.nn.relu(heatmap)

    maximum = float(

        tf.reduce_max(
            heatmap
        ).numpy()
    )

    if not math.isfinite(maximum):

        return None

    if maximum <= 1e-10:

        return None

    # Normalize within the image.

    heatmap = heatmap / maximum

    # Resize to match the model input.

    heatmap = tf.image.resize(

        heatmap[..., None],

        (224, 224)

    ).numpy()[0, :, :, 0]

    heatmap = np.clip(
        heatmap,
        0,
        1
    )

    # Convert feature importance into colours.
    #
    # Blue   = lower positive influence
    # Yellow = intermediate positive influence
    # Red    = higher positive influence

    red = np.interp(

        heatmap,

        [0, 0.5, 1],

        [0, 255, 255]
    )

    green = np.interp(

        heatmap,

        [0, 0.5, 1],

        [0, 230, 0]
    )

    blue = np.interp(

        heatmap,

        [0, 0.5, 1],

        [180, 50, 0]
    )

    colour_image = np.stack(

        [red, green, blue],

        axis=-1

    ).astype(np.uint8)

    buffer = BytesIO()

    Image.fromarray(
        colour_image
    ).save(

        buffer,

        format="PNG"
    )

    return base64.b64encode(

        buffer.getvalue()

    ).decode("utf-8")


# ==================================================
# EXPLAIN WHY THE MODEL ASSIGNED AN AI SCORE
# ==================================================

def explain_image_prediction(
    model,
    image,
    original_score
):

    try:

        tensor = tf.convert_to_tensor(

            image,

            dtype=tf.float32
        )

        with tf.GradientTape() as tape:

            tape.watch(tensor)

            (
                output,
                feature_map,
                classifier_features,
                classifier_layer

            ) = trace_model(
                model,
                tensor
            )

            probability = tf.reshape(

                output,

                [-1]

            )[0]

            # IMPORTANT:
            # Always explain the AI-generated class.
            # This applies even when the model
            # predicts that the image is real.

            target = probability


        # ==================================================
        # VERIFY THE EXPLANATION PREDICTION
        # ==================================================

        traced_score = float(
            probability.numpy()
        )

        if not np.isclose(

            traced_score,

            original_score,

            atol=0.0001,

            rtol=0.0001

        ):

            raise ValueError(
                "Explanation prediction does not "
                "match the original prediction."
            )

        if (
            classifier_features is None
            or classifier_layer is None
        ):

            raise ValueError(
                "Classifier features could not be extracted."
            )


        # ==================================================
        # CALCULATE ACTUAL FEATURE CONTRIBUTIONS
        # ==================================================

        features = (

            classifier_features
            .numpy()
            .reshape(-1)
        )

        weights = (

            classifier_layer.kernel
            .numpy()
            .reshape(-1)
        )

        if len(features) != len(weights):

            raise ValueError(
                "Classifier feature and weight dimensions differ."
            )

        contributions = features * weights

        bias = (

            float(

                classifier_layer.bias
                .numpy()
                .reshape(-1)[0]
            )

            if classifier_layer.use_bias

            else 0.0
        )

        logit = float(

            np.sum(contributions) + bias
        )

        calculated_score = 1 / (

            1 + math.exp(

                -max(
                    -80,
                    min(80, logit)
                )
            )
        )

        # Verify that the contribution calculation
        # reconstructs the original AI score.

        if not np.isclose(

            calculated_score,

            original_score,

            atol=0.0001,

            rtol=0.0001

        ):

            raise ValueError(
                "Feature contributions do not "
                "reconstruct the original AI score."
            )


        # ==================================================
        # AI AND REAL SUPPORTING CONTRIBUTIONS
        # ==================================================

        ai_support = float(

            np.sum(
                contributions[contributions > 0]
            )
        )

        real_support = float(

            np.sum(
                contributions[contributions < 0]
            )
        )


        # Top three AI-supporting features.

        positive_indices = [

            int(i)

            for i in np.argsort(-contributions)

            if contributions[i] > 0

        ][:3]


        # Top three real-supporting features.

        negative_indices = [

            int(i)

            for i in np.argsort(contributions)

            if contributions[i] < 0

        ][:3]


        # ==================================================
        # GENERATE AI-CLASS GRAD-CAM
        # ==================================================

        heatmap_png = None

        if feature_map is not None:

            gradients = tape.gradient(

                target,

                feature_map
            )

            heatmap_png = create_heatmap(

                feature_map,

                gradients
            )


        # ==================================================
        # CLASSIFICATION REASON
        # ==================================================

        if original_score >= 0.5:

            prediction = "AI-generated"

            reason = (

                "The model classified this image as "
                "AI-generated because its AI score of "

                f"{original_score * 100:.2f}% "

                "is at or above the 50% "
                "classification threshold."
            )

        else:

            prediction = "Real image"

            reason = (

                "The model classified this image as "
                "real because its AI score of "

                f"{original_score * 100:.2f}% "

                "is below the 50% "
                "classification threshold."
            )


        # ==================================================
        # RETURN COMPLETE EXPLANATION
        # ==================================================

        return {

            "available": True,

            "target_class": "AI-generated",

            "reason": reason,

            "prediction": prediction,

            "feature_count": int(
                len(features)
            ),

            "logit": round(
                logit,
                4
            ),

            "ai_support": round(
                ai_support,
                4
            ),

            "real_support": round(
                real_support,
                4
            ),

            "bias": round(
                bias,
                4
            ),

            "top_ai_features": [

                {

                    "feature": i + 1,

                    "contribution": round(

                        float(contributions[i]),

                        4
                    )
                }

                for i in positive_indices
            ],

            "top_real_features": [

                {

                    "feature": i + 1,

                    "contribution": round(

                        float(contributions[i]),

                        4
                    )
                }

                for i in negative_indices
            ],

            "heatmap_png": heatmap_png
        }


    except Exception as error:

        print(
            "Image explainability error:",
            error
        )

        return {

            "available": False,

            "reason": (

                "Internal feature explanation "
                "is unavailable for this prediction."
            )
        }