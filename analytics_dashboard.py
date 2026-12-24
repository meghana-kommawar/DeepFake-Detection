import json
import math

from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta

from flask import Blueprint, render_template, request


COLORS = {
    "ai": "#8b5bd8",
    "real": "#169d89",
    "uncertain": "#e7ab44"
}


def get_outcome(label):

    label = str(label or "").strip().lower()

    if label.startswith(("likely ai-generated", "ai-generated")):
        return "ai"

    if label.startswith((
        "likely human-written",
        "likely real image",
        "human-written",
        "real image"
    )):
        return "real"

    return "uncertain"


def safe_number(value, maximum=None):

    try:
        value = float(value)

        if not math.isfinite(value) or value < 0:
            return None

        if maximum is not None and value > maximum:
            return None

        return value

    except (ValueError, TypeError):
        return None


def create_chart(counts, title, real_label):

    total = sum(counts.values())

    labels = {
        "ai": "Likely AI-generated",
        "real": real_label,
        "uncertain": "Uncertain"
    }

    start = 0
    segments = []
    entries = []

    for key in ("ai", "real", "uncertain"):

        count = counts[key]

        percentage = (
            count / total * 100 if total else 0
        )

        end = start + percentage

        if count:
            segments.append(
                f"{COLORS[key]} {start:.8f}% {end:.8f}%"
            )

        entries.append({
            "name": labels[key],
            "count": count,
            "percentage": percentage,
            "color": COLORS[key]
        })

        start = end

    gradient = (
        f"conic-gradient({', '.join(segments)})"
        if total else "#e9e7f0"
    )

    return {
        "title": title,
        "total": total,
        "gradient": gradient,
        "entries": entries
    }


def register_analytics(app, get_db):

    analytics = Blueprint("analytics", __name__)

    @analytics.get("/analytics")
    def dashboard():

        category = request.args.get("category", "all")
        period = request.args.get("period", "all")

        if category not in ("all", "text", "image"):
            category = "all"

        if period not in ("all", "7", "30"):
            period = "all"

        cutoff = None

        if period != "all":
            cutoff = (
                datetime.now().astimezone()
                - timedelta(days=int(period))
            )

        overall_counts = Counter()
        text_counts = Counter()
        image_counts = Counter()

        model_stats = {}

        recent = []

        with closing(get_db()) as db:

            records = db.execute("""
                SELECT id, category, result, created_at
                FROM history
                ORDER BY id DESC
            """)

            for record in records:

                kind = record["category"]

                if kind not in ("text", "image"):
                    continue

                if category != "all" and kind != category:
                    continue

                try:
                    created_at = datetime.fromisoformat(
                        record["created_at"].replace("Z", "+00:00")
                    ).astimezone()

                except (ValueError, TypeError):
                    created_at = None

                if cutoff and (
                    created_at is None or created_at < cutoff
                ):
                    continue

                try:
                    result = json.loads(record["result"])

                    if not isinstance(result, dict):
                        result = {}

                except (ValueError, TypeError):
                    result = {}

                outcome = get_outcome(
                    result.get("overall")
                )

                overall_counts[outcome] += 1

                if kind == "text":
                    text_counts[outcome] += 1
                else:
                    image_counts[outcome] += 1

                predictions = result.get("predictions", [])

                if not isinstance(predictions, list):
                    predictions = []

                for prediction in predictions:

                    if not isinstance(prediction, dict):
                        continue

                    name = prediction.get("model", "Unknown")

                    if name not in model_stats:

                        model_stats[name] = {
                            "total": 0,
                            "ai": 0,
                            "real": 0,
                            "scores": [],
                            "times": []
                        }

                    model = model_stats[name]

                    model["total"] += 1

                    prediction_type = get_outcome(
                        prediction.get("prediction")
                    )

                    if prediction_type in ("ai", "real"):
                        model[prediction_type] += 1

                    score = safe_number(
                        prediction.get("ai_score"), 100
                    )

                    seconds = safe_number(
                        prediction.get("processing_time")
                    )

                    if score is not None:
                        model["scores"].append(score)

                    if seconds is not None:
                        model["times"].append(seconds)

                if len(recent) < 6:

                    recent.append({
                        "id": record["id"],
                        "category": kind.capitalize(),
                        "overall": result.get(
                            "overall", "Unavailable"
                        ),
                        "status": outcome,
                        "created_at": record["created_at"]
                    })

        for model in model_stats.values():

            model["average_score"] = (
                sum(model["scores"]) / len(model["scores"])
                if model["scores"] else None
            )

            model["average_time"] = (
                sum(model["times"]) / len(model["times"])
                if model["times"] else None
            )

        charts = [
            create_chart(
                overall_counts,
                "Overall predictions",
                "Likely human / real"
            ),
            create_chart(
                text_counts,
                "Text detection",
                "Likely human-written"
            ),
            create_chart(
                image_counts,
                "Image detection",
                "Likely real image"
            )
        ]

        return render_template(
            "analytics.html",
            total=sum(overall_counts.values()),
            ai=overall_counts["ai"],
            real=overall_counts["real"],
            uncertain=overall_counts["uncertain"],
            text_total=sum(text_counts.values()),
            image_total=sum(image_counts.values()),
            charts=charts,
            model_stats=model_stats,
            recent=recent,
            category=category,
            period=period
        )

    app.register_blueprint(analytics)