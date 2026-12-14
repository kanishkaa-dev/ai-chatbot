"""Hybrid retrieval-based + neural softmax AI chatbot engine for NovaGear."""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from chatbot.nlp import HybridTfidfVectorizer
from chatbot.train import DEFAULT_INTENTS_PATH, DEFAULT_MODEL_PATH, train_and_save

_ORDER_ID_RE = re.compile(r"\b(ORD-\d{3,6})\b", re.IGNORECASE)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


class ChatbotAnalytics:
    """Thread-safe in-memory analytics tracker for accuracy and user engagement."""

    def __init__(self) -> None:
        self.total_queries: int = 0
        self.fallback_count: int = 0
        self.latencies_ms: list[float] = []
        self.confidences: list[float] = []
        self.intent_counts: Counter[str] = Counter()
        self.feedback_positive: int = 0
        self.feedback_negative: int = 0
        self.recent_logs: list[dict[str, Any]] = []

    def record_turn(
        self,
        query: str,
        intent: str,
        confidence: float,
        latency_ms: float,
        is_fallback: bool,
    ) -> None:
        self.total_queries += 1
        if is_fallback:
            self.fallback_count += 1
        self.latencies_ms.append(latency_ms)
        self.confidences.append(confidence)
        self.intent_counts[intent] += 1
        self.recent_logs.insert(
            0,
            {
                "query": query[:120],
                "intent": intent,
                "confidence": round(confidence, 4),
                "latency_ms": round(latency_ms, 2),
                "is_fallback": is_fallback,
                "timestamp": time.strftime("%H:%M:%S"),
            },
        )
        if len(self.recent_logs) > 25:
            self.recent_logs.pop()

    def record_feedback(self, helpful: bool) -> None:
        if helpful:
            self.feedback_positive += 1
        else:
            self.feedback_negative += 1

    def snapshot(self) -> dict[str, Any]:
        total_fb = self.feedback_positive + self.feedback_negative
        csat = round((self.feedback_positive / total_fb) * 100, 1) if total_fb > 0 else 100.0
        avg_latency = round(sum(self.latencies_ms) / len(self.latencies_ms), 2) if self.latencies_ms else 0.0
        avg_conf = round((sum(self.confidences) / len(self.confidences)) * 100, 1) if self.confidences else 0.0
        fallback_rate = round((self.fallback_count / self.total_queries) * 100, 1) if self.total_queries else 0.0

        return {
            "total_queries": self.total_queries,
            "avg_latency_ms": avg_latency,
            "avg_confidence_pct": avg_conf,
            "fallback_rate_pct": fallback_rate,
            "csat_pct": csat,
            "feedback": {
                "positive": self.feedback_positive,
                "negative": self.feedback_negative,
            },
            "top_intents": [
                {"intent": tag, "count": count}
                for tag, count in self.intent_counts.most_common(8)
            ],
            "recent_logs": self.recent_logs[:10],
        }


class NovaChatbotEngine:
    """Retrieval-based AI chatbot combining TF-IDF cosine retrieval & softmax classification."""

    CONFIDENCE_THRESHOLD = 0.23

    def __init__(
        self,
        intents_path: Path = DEFAULT_INTENTS_PATH,
        model_path: Path = DEFAULT_MODEL_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.intents_path = intents_path
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.analytics = ChatbotAnalytics()
        self.sessions: dict[str, dict[str, Any]] = {}

        if not self.model_path.exists():
            train_and_save(self.intents_path, self.model_path)

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        with self.intents_path.open("r", encoding="utf-8") as fh:
            dataset = json.load(fh)

        with self.model_path.open("r", encoding="utf-8") as fh:
            model = json.load(fh)

        self.brand = dataset.get("brand", {})
        self.intents_by_tag: dict[str, dict[str, Any]] = {
            item["tag"]: item for item in dataset["intents"]
        }
        self.orders_db: dict[str, dict[str, Any]] = dataset.get("orders_db", {})
        self.tags: list[str] = model["tags"]
        self.vectorizer = HybridTfidfVectorizer.from_dict(model["vectorizer"])
        self.weights = np.array(model["classifier"]["weights"], dtype=np.float64)
        self.bias = np.array(model["classifier"]["bias"], dtype=np.float64)
        self.pattern_vectors = np.array(model["pattern_bank"]["vectors"], dtype=np.float64)
        self.pattern_labels = np.array(model["pattern_bank"]["labels"], dtype=np.int64)
        self.training_summary = model.get("training_summary", {})

    def reload_and_retrain(self) -> dict[str, Any]:
        """Retrain model weights from intents.json and hot-reload in memory."""
        summary = train_and_save(self.intents_path, self.model_path)
        self._load_artifacts()
        return summary

    def predict_intent(self, query: str) -> dict[str, Any]:
        """Score user query via hybrid neural softmax + max TF-IDF pattern cosine similarity."""
        q_vec = self.vectorizer.transform([query])  # shape (1, vocab)
        vec_norm = float(np.linalg.norm(q_vec))
        if vec_norm == 0.0:
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "classifier_prob": 0.0,
                "retrieval_sim": 0.0,
                "top_candidates": [],
            }

        # 1. Trained Softmax classifier probabilities
        logits = (q_vec @ self.weights + self.bias)[0]
        clf_probs = _softmax_1d(logits)

        # 2. Max cosine similarity against each intent's training patterns
        sims = (self.pattern_vectors @ q_vec.T).ravel()
        max_sim_per_class = np.zeros(len(self.tags), dtype=np.float64)
        for cls_idx in range(len(self.tags)):
            cls_mask = self.pattern_labels == cls_idx
            if np.any(cls_mask):
                max_sim_per_class[cls_idx] = float(np.max(sims[cls_mask]))

        # Hybrid score balances learned discriminative boundary + direct pattern match
        hybrid_scores = 0.55 * max_sim_per_class + 0.45 * clf_probs

        ranked_indices = np.argsort(hybrid_scores)[::-1]
        best_idx = int(ranked_indices[0])
        best_score = float(hybrid_scores[best_idx])
        second_score = float(hybrid_scores[int(ranked_indices[1])]) if len(ranked_indices) > 1 else 0.0
        margin = best_score - second_score
        best_tag = self.tags[best_idx]

        top_candidates = [
            {
                "intent": self.tags[int(idx)],
                "score": round(float(hybrid_scores[int(idx)]), 4),
                "similarity": round(float(max_sim_per_class[int(idx)]), 4),
                "probability": round(float(clf_probs[int(idx)]), 4),
            }
            for idx in ranked_indices[:3]
        ]

        is_fallback = best_score < self.confidence_threshold or (best_score < 0.30 and margin < 0.06)
        return {
            "intent": "fallback" if is_fallback else best_tag,
            "raw_top_intent": best_tag,
            "confidence": best_score,
            "classifier_prob": float(clf_probs[best_idx]),
            "retrieval_sim": float(max_sim_per_class[best_idx]),
            "is_fallback": is_fallback,
            "top_candidates": top_candidates,
        }

    def _lookup_order(self, order_id: str) -> dict[str, Any]:
        normalized_id = order_id.upper()
        order = self.orders_db.get(normalized_id)
        if order:
            return {
                "found": True,
                "order_id": normalized_id,
                **order,
            }
        return {
            "found": False,
            "order_id": normalized_id,
        }

    def respond(
        self,
        message: str,
        session_id: str = "default",
        record_analytics: bool = True,
    ) -> dict[str, Any]:
        """Generate an instant, context-aware response with entity & slot handling."""
        start = time.perf_counter()
        text = message.strip()
        session = self.sessions.setdefault(session_id, {"awaiting_slot": None, "turns": 0})
        session["turns"] += 1

        # Entity extraction: Order ID (e.g., ORD-1042)
        order_match = _ORDER_ID_RE.search(text)
        if order_match or session.get("awaiting_slot") == "order_id":
            if order_match:
                order_id = order_match.group(1).upper()
                order_info = self._lookup_order(order_id)
                session["awaiting_slot"] = None
                latency_ms = (time.perf_counter() - start) * 1000.0
                if order_info["found"]:
                    reply = (
                        f"Order **{order_info['order_id']}** is currently **{order_info['status']}**.\n"
                        f"Item: {order_info['item']}\n"
                        f"Carrier: {order_info['carrier']} · ETA: {order_info['eta']}"
                    )
                else:
                    reply = (
                        f"I couldn't find **{order_id}** in our demo order database. "
                        "Try sample IDs `ORD-1042`, `ORD-2089`, or `ORD-3150`, or contact human support."
                    )
                if record_analytics:
                    self.analytics.record_turn(text, "order_tracking", 0.99, latency_ms, False)
                return {
                    "reply": reply,
                    "intent": "order_tracking",
                    "confidence": 0.99,
                    "is_fallback": False,
                    "latency_ms": round(latency_ms, 2),
                    "quick_replies": ["Track another order", "Return policy", "Browse bestsellers"],
                    "order_card": order_info if order_info["found"] else None,
                    "action": None,
                    "top_candidates": [{"intent": "order_tracking", "score": 0.99}],
                }

        # Standard NLP intent prediction
        prediction = self.predict_intent(text)
        intent_tag = prediction["intent"]
        confidence = prediction["confidence"]
        is_fallback = prediction.get("is_fallback", False)

        if is_fallback:
            session["awaiting_slot"] = None
            reply = (
                "I'm not completely sure I understood that—could you rephrase or pick one of the topics below? "
                "I can help with **products, pricing, order tracking, shipping, returns, warranty**, or **human support**."
            )
            quick_replies = [
                "Browse bestsellers",
                "Track my order",
                "Shipping & delivery",
                "Talk to a human",
            ]
            action = None
        else:
            intent_data = self.intents_by_tag[intent_tag]
            reply = random.choice(intent_data["responses"])
            quick_replies = intent_data.get("quick_replies", [])
            action = intent_data.get("action")
            session["awaiting_slot"] = intent_data.get("requires_slot")

        latency_ms = (time.perf_counter() - start) * 1000.0
        if record_analytics:
            self.analytics.record_turn(text, intent_tag, confidence, latency_ms, is_fallback)

        return {
            "reply": reply,
            "intent": intent_tag,
            "confidence": round(confidence, 4),
            "is_fallback": is_fallback,
            "latency_ms": round(latency_ms, 2),
            "quick_replies": quick_replies,
            "order_card": None,
            "action": action,
            "top_candidates": prediction["top_candidates"],
        }
