"""Flask web server & commercial chatbot API for NovaGear."""

from __future__ import annotations

import uuid
from typing import Any

from flask import Flask, jsonify, render_template, request

from chatbot.engine import NovaChatbotEngine
from evaluate import run_evaluation


def create_app(engine: NovaChatbotEngine | None = None) -> Flask:
    """Application factory for the NovaGear storefront and AI chatbot."""
    app = Flask(__name__)
    bot_engine = engine or NovaChatbotEngine()
    support_tickets: list[dict[str, Any]] = []

    @app.get("/")
    def index():
        return render_template("index.html", brand=bot_engine.brand)

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model": bot_engine.training_summary,
        })

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        message = str(payload.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400
        if len(message) > 1000:
            return jsonify({"error": "Message exceeds 1000 character limit."}), 400

        session_id = str(payload.get("session_id", "default"))[:64]
        result = bot_engine.respond(message, session_id=session_id)
        return jsonify(result)

    @app.post("/api/feedback")
    def feedback():
        payload = request.get_json(silent=True) or {}
        if "helpful" not in payload:
            return jsonify({"error": "Missing 'helpful' boolean field."}), 400
        helpful = bool(payload["helpful"])
        bot_engine.analytics.record_feedback(helpful)
        return jsonify({
            "recorded": True,
            "analytics": bot_engine.analytics.snapshot(),
        })

    @app.get("/api/metrics")
    def metrics():
        return jsonify({
            "training": bot_engine.training_summary,
            "analytics": bot_engine.analytics.snapshot(),
        })

    @app.get("/api/intents")
    def intents():
        items = [
            {
                "tag": tag,
                "category": data.get("category", "General"),
                "pattern_count": len(data.get("patterns", [])),
                "sample_patterns": data.get("patterns", [])[:3],
            }
            for tag, data in bot_engine.intents_by_tag.items()
        ]
        return jsonify({"intents": items})

    @app.post("/api/evaluate")
    def evaluate_endpoint():
        report = run_evaluation(retrain=False)
        return jsonify(report)

    @app.post("/api/tickets")
    def create_ticket():
        payload = request.get_json(silent=True) or {}
        email = str(payload.get("email", "")).strip()
        issue = str(payload.get("issue", "")).strip()
        name = str(payload.get("name", "Customer")).strip() or "Customer"

        if not email or "@" not in email or not issue:
            return jsonify({"error": "Please provide a valid email and issue description."}), 400

        ticket_id = f"TKT-{uuid.uuid4().hex[:6].upper()}"
        ticket = {
            "ticket_id": ticket_id,
            "name": name,
            "email": email,
            "issue": issue,
        }
        support_tickets.append(ticket)
        return jsonify({
            "created": True,
            "ticket": ticket,
            "message": f"Ticket {ticket_id} submitted! Our support team will reply to {email} shortly.",
        }), 201

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
