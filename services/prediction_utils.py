import math


def create_prediction(model, score, negative_label, seconds):

    score = float(score)

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid model prediction score.")

    return {
        "model": model,
        "prediction": (
            "AI-generated" if score >= 0.5
            else negative_label
        ),
        "ai_score": round(score * 100, 2),
        "real_score": round((1 - score) * 100, 2),
        "processing_time": round(seconds, 3)
    }


def overall_assessment(predictions, negative_label, word_count=None):

    if word_count is not None and word_count < 20:
        return "Uncertain - text is too short for reliable detection."

    scores = [p["ai_score"] for p in predictions]

    if all(score >= 65 for score in scores):
        return "Likely AI-generated"

    if all(score <= 35 for score in scores):
        return f"Likely {negative_label.lower()}"

    if len(predictions) > 1:
        labels = {p["prediction"] for p in predictions}

        if len(labels) > 1:
            return "Uncertain - models disagree."

    return "Uncertain - insufficient prediction confidence."