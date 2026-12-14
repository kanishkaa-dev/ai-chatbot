"""Train the NovaGear retrieval-based + neural softmax intent model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from chatbot.nlp import HybridTfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INTENTS_PATH = BASE_DIR / "data" / "intents.json"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "chatbot_model.json"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def train_softmax_classifier(
    x: np.ndarray,
    y_indices: np.ndarray,
    num_classes: int,
    epochs: int = 600,
    lr: float = 0.8,
    l2_reg: float = 1e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train a regularized multinomial logistic regression classifier via gradient descent."""
    rng = np.random.default_rng(seed)
    num_samples, num_features = x.shape

    weights = rng.normal(0.0, 0.01, size=(num_features, num_classes))
    bias = np.zeros((1, num_classes), dtype=np.float64)

    one_hot = np.zeros((num_samples, num_classes), dtype=np.float64)
    one_hot[np.arange(num_samples), y_indices] = 1.0

    final_loss = 0.0
    for _ in range(epochs):
        logits = x @ weights + bias
        probs = _softmax(logits)

        ce_loss = -np.mean(np.sum(one_hot * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
        reg_loss = 0.5 * l2_reg * float(np.sum(weights * weights))
        final_loss = float(ce_loss + reg_loss)

        grad_logits = (probs - one_hot) / num_samples
        grad_w = (x.T @ grad_logits) + l2_reg * weights
        grad_b = np.sum(grad_logits, axis=0, keepdims=True)

        weights -= lr * grad_w
        bias -= lr * grad_b

    preds = np.argmax(_softmax(x @ weights + bias), axis=1)
    train_acc = float(np.mean(preds == y_indices))
    return weights, bias, final_loss, train_acc


def train_and_save(
    intents_path: Path = DEFAULT_INTENTS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Load commercial intent patterns, train the hybrid retrieval model, and save artifacts."""
    with intents_path.open("r", encoding="utf-8") as fh:
        dataset = json.load(fh)

    intents = dataset["intents"]
    tags = [item["tag"] for item in intents]
    tag_to_idx = {tag: idx for idx, tag in enumerate(tags)}

    patterns: list[str] = []
    pattern_labels: list[int] = []
    for item in intents:
        idx = tag_to_idx[item["tag"]]
        for pattern in item["patterns"]:
            patterns.append(pattern)
            pattern_labels.append(idx)

    vectorizer = HybridTfidfVectorizer().fit(patterns)
    x_patterns = vectorizer.transform(patterns)
    y_indices = np.array(pattern_labels, dtype=np.int64)

    weights, bias, final_loss, train_acc = train_softmax_classifier(
        x_patterns,
        y_indices,
        num_classes=len(tags),
    )

    model_payload = {
        "version": "1.0.0",
        "brand": dataset.get("brand", {}),
        "tags": tags,
        "vectorizer": vectorizer.to_dict(),
        "classifier": {
            "weights": weights.tolist(),
            "bias": bias.tolist(),
        },
        "pattern_bank": {
            "texts": patterns,
            "labels": pattern_labels,
            "vectors": x_patterns.tolist(),
        },
        "training_summary": {
            "num_intents": len(tags),
            "num_patterns": len(patterns),
            "vocab_size": len(vectorizer.vocabulary),
            "final_loss": round(final_loss, 5),
            "train_accuracy": round(train_acc, 4),
        },
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("w", encoding="utf-8") as fh:
        json.dump(model_payload, fh)

    return model_payload["training_summary"]


if __name__ == "__main__":
    summary = train_and_save()
    print("Trained NovaGear Chatbot Model:")
    print(json.dumps(summary, indent=2))
