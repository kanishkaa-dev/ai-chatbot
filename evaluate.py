"""Evaluation & optimization benchmark for the NovaGear AI Chatbot."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from chatbot.engine import NovaChatbotEngine
from chatbot.train import DEFAULT_INTENTS_PATH, DEFAULT_MODEL_PATH, train_and_save

BASE_DIR = Path(__file__).resolve().parent
TEST_QUERIES_PATH = BASE_DIR / "data" / "test_queries.json"


def run_evaluation(retrain: bool = True) -> dict[str, Any]:
    """Train (optional) and benchmark chatbot accuracy, macro F1, and latency."""
    train_summary = None
    if retrain:
        train_summary = train_and_save(DEFAULT_INTENTS_PATH, DEFAULT_MODEL_PATH)

    engine = NovaChatbotEngine(DEFAULT_INTENTS_PATH, DEFAULT_MODEL_PATH)

    with TEST_QUERIES_PATH.open("r", encoding="utf-8") as fh:
        cases = json.load(fh)["evaluation_cases"]

    correct = 0
    latencies: list[float] = []
    confidences: list[float] = []
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    failures: list[dict[str, Any]] = []

    for case in cases:
        query = case["query"]
        expected = case["expected_intent"]

        t0 = time.perf_counter()
        pred = engine.predict_intent(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        predicted = pred["intent"]
        latencies.append(elapsed_ms)
        confidences.append(pred["confidence"])

        if predicted == expected:
            correct += 1
            tp[expected] += 1
        else:
            fp[predicted] += 1
            fn[expected] += 1
            failures.append({
                "query": query,
                "expected": expected,
                "predicted": predicted,
                "confidence": round(pred["confidence"], 4),
                "top_candidates": pred["top_candidates"],
            })

    labels = sorted({c["expected_intent"] for c in cases})
    f1_scores: list[float] = []
    for label in labels:
        denom = 2 * tp[label] + fp[label] + fn[label]
        f1 = (2 * tp[label]) / denom if denom > 0 else 0.0
        f1_scores.append(f1)

    accuracy = correct / len(cases)
    macro_f1 = sum(f1_scores) / len(f1_scores)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    report = {
        "training_summary": train_summary or engine.training_summary,
        "total_cases": len(cases),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_confidence": round(sum(confidences) / len(confidences), 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "p95_latency_ms": round(sorted_lat[p95_idx], 3),
        "failures": failures,
    }
    return report


if __name__ == "__main__":
    result = run_evaluation(retrain=True)
    print(json.dumps(result, indent=2))
