import os
import json
import secrets
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime
from contextlib import closing
from hmac import compare_digest
from threading import RLock, Thread
from time import perf_counter

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    abort,
    jsonify
)

from PIL import Image, UnidentifiedImageError

from services.text_detector import analyze_text, explain_saved_text

from services.image_detector import (
    analyze_image,
    explain_saved_image,
    generate_dynamic_image_explanation
)

# Analytics Dashboard

from analytics_dashboard import register_analytics


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_DIR = BASE_DIR / "database"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_PATH = DATABASE_DIR / "history.db"

app = Flask(__name__)

GRADCAM_LOCK = RLock()


# ==================================================
# SECRET KEY
# ==================================================

def get_secret_key():

    configured_key = os.environ.get(
        "FLASK_SECRET_KEY"
    )

    if configured_key:

        return configured_key

    key_path = BASE_DIR / ".flask_secret_key"

    try:

        stored_key = key_path.read_text(
            encoding="utf-8"
        ).strip()

        if stored_key:

            return stored_key

    except FileNotFoundError:

        pass

    generated_key = secrets.token_hex(32)

    key_path.write_text(
        generated_key,
        encoding="utf-8"
    )

    return generated_key


app.secret_key = get_secret_key()
ANALYSIS_PROGRESS = {}
ANALYSIS_LOCK = RLock()

app.config["MAX_CONTENT_LENGTH"] = (
    12 * 1024 * 1024
)

app.config["SESSION_COOKIE_HTTPONLY"] = True

app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_db():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def init_db():

    with closing(get_db()) as db, db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                category TEXT NOT NULL,

                sample TEXT NOT NULL,

                result TEXT NOT NULL,

                created_at TEXT NOT NULL

            )
        """)


# ==================================================
# SAVE ANALYSIS HISTORY
# ==================================================

def save_history(category, sample, result):

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with closing(get_db()) as db, db:

        cursor = db.execute("""

            INSERT INTO history (

                category,

                sample,

                result,

                created_at

            )

            VALUES (?, ?, ?, ?)

        """, (

            category,

            sample,

            json.dumps(
                result,
                ensure_ascii=False
            ),

            created_at

        ))

        analysis_id = cursor.lastrowid

    return analysis_id


# ==================================================
# RETRIEVE A HISTORY RECORD
# ==================================================

def get_record(analysis_id):

    with closing(get_db()) as db:

        row = db.execute("""

            SELECT *

            FROM history

            WHERE id = ?

        """, (analysis_id,)).fetchone()

    if row is None:

        return None

    record = dict(row)

    record["result"] = json.loads(
        record["result"]
    )

    return record


# ==================================================
# CSRF TOKEN
# ==================================================

@app.context_processor
def inject_csrf_token():

    if "csrf_token" not in session:

        session["csrf_token"] = secrets.token_hex(32)

    return {

        "csrf_token": session["csrf_token"]

    }


@app.before_request
def verify_csrf_token():

    if request.method == "POST":

        expected = session.get(
            "csrf_token", ""
        )

        received = request.form.get(
            "csrf_token", ""
        )

        if not expected or not compare_digest(
            expected,
            received
        ):

            if request.endpoint in {
                "generate_gradcam",
                "generate_dynamic_explanation",
                "api_analyze_text",
                "api_analyze_image"
            }:

                return jsonify(

                    error=(
                        "Your form session expired. "
                        "Refresh the results page and try again."
                    )

                ), 403

            session["csrf_token"] = secrets.token_hex(32)

            flash(

                "Your form session expired or the page is stale. "
                "Please reopen the detection form and submit again.",

                "error"

            )

            if request.endpoint in {

                "clear_history",

                "delete_history"

            }:

                return redirect(
                    url_for("history")
                )

            return redirect(
                url_for("detect")
            )


# ==================================================
# HOME PAGE
# ==================================================

@app.get("/")
def home():

    return render_template(
        "home.html"
    )


# ==================================================
# DETECTION PAGE
# ==================================================

@app.get("/detect")
def detect():

    return render_template(
        "detect.html"
    )


# ==================================================
# TEXT DETECTION
# ==================================================

@app.post("/analyze/text")
def detect_text():

    text = request.form.get(
        "text", ""
    ).strip()

    selection = request.form.get(
        "model", "both"
    )

    if not text:

        flash(
            "Please enter text for analysis.",
            "error"
        )

        return redirect(
            url_for("detect")
        )

    if len(text) > 100_000:

        flash(
            "The entered text is too long.",
            "error"
        )

        return redirect(
            url_for("detect")
        )

    try:

        result = analyze_text(
            text,
            selection
        )

        sample = text[:160]

        if len(text) > 160:

            sample += "..."

        analysis_id = save_history(

            "text",

            sample,

            result

        )

        return redirect(

            url_for(
                "results",
                analysis_id=analysis_id
            )

        )

    except ValueError as error:

        flash(
            str(error),
            "error"
        )

    except Exception:

        app.logger.exception(
            "Text detection failed"
        )

        flash(
            "Text analysis failed. Please check the terminal.",
            "error"
        )

    return redirect(
        url_for("detect")
    )


# ==================================================
# IMAGE DETECTION
# ==================================================

@app.post("/analyze/image")
def detect_image():

    uploaded_file = request.files.get(
        "image"
    )

    selection = request.form.get(
        "model", "both"
    )

    if not uploaded_file or not uploaded_file.filename:

        flash(
            "Please upload an image.",
            "error"
        )

        return redirect(
            url_for("detect")
        )

    try:

        image_bytes = uploaded_file.read()

        result = analyze_image(

            image_bytes,

            selection

        )

        filename = Path(
            uploaded_file.filename
        ).name[:200]

        analysis_id = save_history(

            "image",

            filename,

            result

        )

        return redirect(

            url_for(
                "results",
                analysis_id=analysis_id
            )

        )

    except (

        ValueError,

        OSError,

        UnidentifiedImageError,

        Image.DecompressionBombError

    ):

        flash(

            "Please upload a valid JPG, PNG or BMP image.",

            "error"

        )

    except Exception:

        app.logger.exception(
            "Image detection failed"
        )

        flash(

            "Image analysis failed. Please check the terminal.",

            "error"

        )

    return redirect(
        url_for("detect")
    )


# ==================================================
# RESULTS PAGE
# ==================================================

@app.get("/results/<int:analysis_id>")
def results(analysis_id):

    record = get_record(
        analysis_id
    )

    if record is None:

        abort(404)

    return render_template(

        "results.html",

        record=record,

        result=record["result"]

    )


# ==================================================
# ASYNCHRONOUS ANALYSIS PROGRESS
# ==================================================

def set_analysis_progress(token, state):
    with ANALYSIS_LOCK:
        ANALYSIS_PROGRESS[token] = state


@app.post("/api/analyze/text")
def api_analyze_text():
    text = request.form.get("text", "").strip()
    selection = request.form.get("model", "both")

    if not text:
        return jsonify(error="Please enter text for analysis."), 400
    if len(text) > 100_000:
        return jsonify(error="The entered text is too long."), 400
    if selection not in {"both", "bilstm", "distilroberta"}:
        return jsonify(error="Invalid text model selection."), 400

    token = uuid.uuid4().hex
    set_analysis_progress(token, {
        "status": "running",
        "stage": "Preparing analysis",
        "current": 0,
        "total": 2 if selection == "both" else 1,
        "percent": 5
    })

    def run():
        try:
            def progress(kind, current, total, model_name):
                set_analysis_progress(token, {
                    "status": "running",
                    "stage": f"Processing Model {current}/{total}: {model_name}",
                    "current": current,
                    "total": total,
                    "percent": 15 + int((current / total) * 65)
                })

            result = analyze_text(text, selection, progress_callback=progress)
            set_analysis_progress(token, {
                "status": "running",
                "stage": "Generating Results",
                "current": 0,
                "total": 2 if selection == "both" else 1,
                "percent": 90
            })
            sample = text[:160] + ("..." if len(text) > 160 else "")
            analysis_id = save_history("text", sample, result)
            set_analysis_progress(token, {
                "status": "complete",
                "stage": "Analysis Completed",
                "current": 2 if selection == "both" else 1,
                "total": 2 if selection == "both" else 1,
                "percent": 100,
                "analysis_id": analysis_id
            })
        except Exception:
            app.logger.exception("Text API analysis failed")
            set_analysis_progress(token, {
                "status": "error",
                "stage": "Text analysis failed.",
                "percent": 100
            })

    Thread(target=run, daemon=True, name=f"text-analysis-{token[:8]}").start()
    return jsonify(token=token, accepted=True), 202


@app.post("/api/analyze/image")
def api_analyze_image():
    uploaded_file = request.files.get("image")
    selection = request.form.get("model", "both")

    if not uploaded_file or not uploaded_file.filename:
        return jsonify(error="Please upload an image."), 400
    if selection not in {"both", "efficientnetb0", "xception"}:
        return jsonify(error="Invalid image model selection."), 400

    try:
        image_bytes = uploaded_file.read()
        filename = Path(uploaded_file.filename).name[:200]
    except Exception:
        return jsonify(error="Please upload a valid image."), 400

    token = uuid.uuid4().hex
    set_analysis_progress(token, {
        "status": "running",
        "stage": "Preparing analysis",
        "current": 0,
        "total": 2 if selection == "both" else 1,
        "percent": 5
    })

    def run():
        try:
            def progress(kind, current, total, model_name):
                set_analysis_progress(token, {
                    "status": "running",
                    "stage": f"Processing Model {current}/{total}: {model_name}",
                    "current": current,
                    "total": total,
                    "percent": 15 + int((current / total) * 65)
                })

            result = analyze_image(image_bytes, selection, progress_callback=progress)
            set_analysis_progress(token, {
                "status": "running",
                "stage": "Generating Results",
                "current": 0,
                "total": 2 if selection == "both" else 1,
                "percent": 90
            })
            analysis_id = save_history("image", filename, result)
            set_analysis_progress(token, {
                "status": "complete",
                "stage": "Analysis Completed",
                "current": 2 if selection == "both" else 1,
                "total": 2 if selection == "both" else 1,
                "percent": 100,
                "analysis_id": analysis_id
            })
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            set_analysis_progress(token, {
                "status": "error",
                "stage": str(error) if str(error) else "Please upload a valid JPG, PNG or BMP image.",
                "percent": 100
            })
        except Exception:
            app.logger.exception("Image API analysis failed")
            set_analysis_progress(token, {
                "status": "error",
                "stage": "Image analysis failed.",
                "percent": 100
            })

    Thread(target=run, daemon=True, name=f"image-analysis-{token[:8]}").start()
    return jsonify(token=token, accepted=True), 202


@app.get("/api/analyze/progress/<token>")
def analysis_progress(token):
    with ANALYSIS_LOCK:
        state = dict(ANALYSIS_PROGRESS.get(token, {
            "status": "error",
            "stage": "Analysis status unavailable.",
            "percent": 100
        }))
    return jsonify(state)


# ==================================================
# ON-DEMAND DYNAMIC EXPLANATION
# ==================================================

@app.post("/results/<int:analysis_id>/explanation/<int:model_index>")
def generate_dynamic_explanation(analysis_id, model_index):
    record = get_record(analysis_id)
    if record is None:
        return jsonify(error="This history entry no longer exists."), 404

    result = record["result"]
    predictions = result.get("predictions", [])
    if not 0 <= model_index < len(predictions):
        return jsonify(error="Invalid model selection."), 400

    prediction = predictions[model_index]
    cache_key = "dynamic_text_explanation" if result.get("type") == "text" else "dynamic_image_explanation"
    if cache_key in prediction:
        return jsonify(available=True, explanation=prediction[cache_key])

    try:
        if result.get("type") == "text":
            start = perf_counter()
            explanation = explain_saved_text(result, model_index)
            explanation["explanation_time"] = round(perf_counter() - start, 3)
        elif result.get("type") == "image":
            start = perf_counter()
            explanation = generate_dynamic_image_explanation(result, model_index)
            explanation["explanation_time"] = round(perf_counter() - start, 3)
        else:
            return jsonify(error="Unsupported analysis type."), 400
    except ValueError as error:
        return jsonify(error=str(error)), 409
    except Exception:
        app.logger.exception("Dynamic explanation failed")
        return jsonify(error="Explanation generation failed. Please try again."), 500

    prediction[cache_key] = explanation
    with closing(get_db()) as db, db:
        db.execute(
            "UPDATE history SET result = ? WHERE id = ?",
            (json.dumps(result, ensure_ascii=False), analysis_id)
        )

    return jsonify(available=True, explanation=explanation)


# ==================================================
# GRAD-CAM RESPONSE
# ==================================================

def gradcam_response(prediction):

    explanation = prediction.get(
        "explanation"
    ) or {}

    available = bool(

        explanation.get("available")

        and explanation.get("target_class") == "AI-generated"

        and explanation.get("heatmap_png")

    )

    return jsonify(

        available=available,

        heatmap_png=explanation.get(
            "heatmap_png"
        ),

        overlay_png=explanation.get(
            "overlay_png"
        ),

        explanation_time=prediction.get(
            "explanation_time"
        ),

        message=(

            "Grad-CAM ready."

            if available else

            "No positive AI-class spatial heatmap was available."

        )

    )


# ==================================================
# ON-DEMAND GRAD-CAM GENERATION
# ==================================================

@app.post(
    "/results/<int:analysis_id>/gradcam/<int:model_index>"
)
def generate_gradcam(analysis_id, model_index):

    with GRADCAM_LOCK:

        record = get_record(
            analysis_id
        )

        if record is None:

            return jsonify(

                error="This history entry no longer exists."

            ), 404

        result = record["result"]

        predictions = result.get(
            "predictions", []
        )

        if (

            result.get("type") != "image"

            or not 0 <= model_index < len(predictions)

        ):

            return jsonify(

                error="Invalid image model selection."

            ), 400

        prediction = predictions[model_index]

        explanation = prediction.get(
            "explanation"
        ) or {}

        # Return previously generated Grad-CAM

        if (

            explanation.get("available")

            and explanation.get("target_class") == "AI-generated"

        ):

            if (

                explanation.get("heatmap_png")

                or prediction.get("gradcam_status") == "complete"

            ):

                return gradcam_response(
                    prediction
                )

        # Verify saved model input

        if (

            not result.get("model_input_png")

            or "raw_ai_score" not in prediction

        ):

            return jsonify(

                error=(
                    "This older result has no lossless model input. "
                    "Analyze the image again."
                )

            ), 409

        # Generate Grad-CAM

        try:

            explanation, elapsed = explain_saved_image(

                result,

                model_index

            )

        except ValueError as error:

            return jsonify(
                error=str(error)
            ), 409

        except Exception:

            app.logger.exception(
                "On-demand Grad-CAM failed"
            )

            return jsonify(

                error=(
                    "Grad-CAM generation failed. "
                    "Check the terminal and retry."
                )

            ), 500

        if (

            not explanation.get("available")

            or explanation.get("target_class") != "AI-generated"

        ):

            return jsonify(

                error=explanation.get(

                    "reason",

                    "Grad-CAM could not be generated. Try again."

                )

            ), 500

        # Store Grad-CAM in the existing history record

        prediction["explanation"] = explanation

        prediction["explanation_time"] = elapsed

        prediction["gradcam_status"] = "complete"

        with closing(get_db()) as db, db:

            cursor = db.execute(

                """
                UPDATE history

                SET result = ?

                WHERE id = ?
                """,

                (

                    json.dumps(
                        result,
                        ensure_ascii=False
                    ),

                    analysis_id

                )

            )

            if cursor.rowcount != 1:

                return jsonify(

                    error="This history entry was deleted."

                ), 404

        return gradcam_response(
            prediction
        )


# ==================================================
# RECENT HISTORY
# ==================================================

@app.get("/history")
def history():

    with closing(get_db()) as db:

        rows = db.execute("""

            SELECT *

            FROM history

            ORDER BY id DESC

            LIMIT 50

        """).fetchall()

    records = []

    for row in rows:

        record = dict(row)

        record["result"] = json.loads(
            record["result"]
        )

        records.append(
            record
        )

    return render_template(

        "history.html",

        records=records

    )


# ==================================================
# DELETE HISTORY
# ==================================================

@app.post("/history/delete/<int:analysis_id>")
def delete_history(analysis_id):

    with closing(get_db()) as db, db:

        db.execute("""

            DELETE FROM history

            WHERE id = ?

        """, (analysis_id,))

    flash(

        "History entry deleted.",

        "success"

    )

    return redirect(
        url_for("history")
    )


# ==================================================
# CLEAR ALL HISTORY
# ==================================================

@app.post("/history/clear")
def clear_history():

    with closing(get_db()) as db, db:

        db.execute(
            "DELETE FROM history"
        )

    flash(

        "Recent history cleared.",

        "success"

    )

    return redirect(
        url_for("history")
    )


# ==================================================
# UPLOAD SIZE ERROR
# ==================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(

        "Upload size exceeds the 12 MB limit.",

        "error"

    )

    return redirect(
        url_for("detect")
    )


# ==================================================
# INITIALIZE DATABASE
# ==================================================

init_db()


# ==================================================
# REGISTER ANALYTICS DASHBOARD
# ==================================================

register_analytics(
    app,
    get_db
)


# ==================================================
# START FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        use_reloader=False

    )