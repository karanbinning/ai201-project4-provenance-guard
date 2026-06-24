"""Provenance Guard — Flask API.

Endpoints
  POST /submit   classify a piece of text (rate-limited)
  POST /appeal   contest a classification -> status "under_review"
  GET  /log      most recent structured audit-log entries
  GET  /content/<id>  current status of one submission
  GET  /         service info
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import storage
from detection import llm_signal, stylometric_signal
from scoring import make_label, score

load_dotenv()

app = Flask(__name__)

# In-memory storage is fine for local dev / grading. See README for the
# rate-limit reasoning behind these specific numbers.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

storage.init_db()

MAX_TEXT_CHARS = 20_000


@app.get("/")
def index():
    return jsonify(
        {
            "service": "Provenance Guard",
            "endpoints": {
                "POST /submit": "classify text (text, creator_id)",
                "POST /appeal": "contest a classification (content_id, creator_reasoning)",
                "GET /log": "recent audit-log entries",
                "GET /content/<id>": "status of one submission",
            },
            "llm_signal_available": bool(os.environ.get("GROQ_API_KEY")),
        }
    )


@app.post("/submit")
@limiter.limit("10 per minute;100 per day")
def submit():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    creator_id = (data.get("creator_id") or "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required and non-empty."}), 400
    if not creator_id:
        return jsonify({"error": "Field 'creator_id' is required."}), 400
    if len(text) > MAX_TEXT_CHARS:
        return jsonify(
            {"error": f"Text exceeds {MAX_TEXT_CHARS} character limit."}
        ), 400

    # --- run both detection signals --------------------------------------- #
    llm = llm_signal(text)
    stylo = stylometric_signal(text)
    verdict = score(llm, stylo)
    label = make_label(verdict)

    signals_used = ["groq_llm", "stylometric"]
    content_id = storage.new_content_id()
    storage.save_classification(
        content_id=content_id,
        creator_id=creator_id,
        text=text,
        verdict=verdict,
        signals_used=signals_used,
        llm_reasoning=llm.reasoning,
        stylo_metrics=stylo.metrics,
    )

    return jsonify(
        {
            "content_id": content_id,
            "creator_id": creator_id,
            "attribution": verdict.attribution,
            "confidence": verdict.confidence,
            "ai_likelihood": verdict.ai_likelihood,
            "status": "classified",
            "label": label,
            "signals": {
                "groq_llm": {
                    "score": verdict.llm_score,
                    "available": llm.ok,
                    "reasoning": llm.reasoning,
                },
                "stylometric": {
                    "score": verdict.stylo_score,
                    "reliable": stylo.reliable,
                    "metrics": stylo.metrics,
                },
                "agreement": verdict.signal_agreement,
            },
        }
    )


@app.post("/appeal")
def appeal():
    data = request.get_json(silent=True) or {}
    content_id = (data.get("content_id") or "").strip()
    reasoning = (data.get("creator_reasoning") or "").strip()

    if not content_id:
        return jsonify({"error": "Field 'content_id' is required."}), 400
    if not reasoning:
        return jsonify(
            {"error": "Field 'creator_reasoning' is required."}
        ), 400

    result = storage.record_appeal(content_id, reasoning)
    if result is None:
        return jsonify({"error": f"Unknown content_id: {content_id}"}), 404

    return jsonify(
        {
            "message": "Appeal received. This content is now under review by a "
            "human moderator.",
            "content_id": result["content_id"],
            "status": result["status"],
            "original_attribution": result["original_attribution"],
            "original_confidence": result["original_confidence"],
            "appeal_reasoning": result["appeal_reasoning"],
            "timestamp": result["timestamp"],
        }
    )


@app.get("/content/<content_id>")
def content_status(content_id):
    content = storage.get_content(content_id)
    if content is None:
        return jsonify({"error": f"Unknown content_id: {content_id}"}), 404
    content.pop("text", None)  # don't echo the full body back
    return jsonify(content)


@app.get("/log")
def log():
    limit = request.args.get("limit", default=50, type=int)
    return jsonify({"entries": storage.get_log(limit=limit)})


@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify(
        {
            "error": "Rate limit exceeded.",
            "detail": str(e.description),
            "limit": "10 per minute; 100 per day",
        }
    ), 429


if __name__ == "__main__":
    # Default 5000; override with PORT env (macOS AirPlay Receiver also uses 5000).
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
