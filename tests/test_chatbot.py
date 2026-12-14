"""Unit and integration tests for the NovaGear AI Chatbot."""

from __future__ import annotations

import unittest

from app import create_app
from chatbot.engine import NovaChatbotEngine
from chatbot.nlp import HybridTfidfVectorizer, extract_features, light_stem
from evaluate import run_evaluation


class TestChatbotNLPAndEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = NovaChatbotEngine()

    def test_stemmer_and_feature_extraction(self) -> None:
        self.assertEqual(light_stem("shipping"), "shipp")
        feats = extract_features("Track my shipping")
        self.assertTrue(any(f.startswith("w:") for f in feats))
        self.assertTrue(any(f.startswith("bg:") for f in feats))
        self.assertTrue(any(f.startswith("c3:") for f in feats))

    def test_vectorizer_roundtrip(self) -> None:
        vec = HybridTfidfVectorizer().fit(["free shipping", "return policy"])
        restored = HybridTfidfVectorizer.from_dict(vec.to_dict())
        mat1 = vec.transform(["free shipping"])
        mat2 = restored.transform(["free shipping"])
        self.assertEqual(mat1.shape, mat2.shape)
        self.assertAlmostEqual(float(mat1.sum()), float(mat2.sum()), places=6)

    def test_evaluation_accuracy_and_latency(self) -> None:
        report = run_evaluation(retrain=False)
        self.assertGreaterEqual(report["accuracy"], 0.90)
        self.assertGreaterEqual(report["macro_f1"], 0.90)
        self.assertLess(report["p95_latency_ms"], 25.0)

    def test_multiturn_order_tracking_slot(self) -> None:
        session_id = "test_slot_session"
        first = self.engine.respond("track my order", session_id=session_id, record_analytics=False)
        self.assertEqual(first["intent"], "order_tracking")
        self.assertIsNone(first["order_card"])

        second = self.engine.respond("ORD-1042", session_id=session_id, record_analytics=False)
        self.assertEqual(second["intent"], "order_tracking")
        self.assertIsNotNone(second["order_card"])
        self.assertTrue(second["order_card"]["found"])
        self.assertEqual(second["order_card"]["status"], "In Transit")

    def test_out_of_scope_fallback(self) -> None:
        res = self.engine.respond(
            "what is the weather on mars today",
            session_id="test_fallback",
            record_analytics=False,
        )
        self.assertTrue(res["is_fallback"])
        self.assertEqual(res["intent"], "fallback")


class TestFlaskChatbotAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(NovaChatbotEngine())
        cls.client = cls.app.test_client()

    def test_storefront_page_loads(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"NovaGear", res.data)
        self.assertIn(b"novaWidget", res.data)

    def test_chat_api_and_validation(self) -> None:
        bad = self.client.post("/api/chat", json={"message": "   "})
        self.assertEqual(bad.status_code, 400)

        ok = self.client.post("/api/chat", json={"message": "Do you offer free shipping?", "session_id": "api1"})
        self.assertEqual(ok.status_code, 200)
        payload = ok.get_json()
        self.assertEqual(payload["intent"], "shipping_delivery")
        self.assertIn("free standard shipping", payload["reply"].lower())

    def test_feedback_metrics_intents_and_evaluate(self) -> None:
        fb = self.client.post("/api/feedback", json={"helpful": True})
        self.assertEqual(fb.status_code, 200)
        self.assertTrue(fb.get_json()["recorded"])

        metrics = self.client.get("/api/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertIn("analytics", metrics.get_json())

        intents = self.client.get("/api/intents")
        self.assertEqual(intents.status_code, 200)
        self.assertGreaterEqual(len(intents.get_json()["intents"]), 10)

        ev = self.client.post("/api/evaluate")
        self.assertEqual(ev.status_code, 200)
        self.assertGreaterEqual(ev.get_json()["accuracy"], 0.90)

    def test_support_ticket_creation(self) -> None:
        res = self.client.post(
            "/api/tickets",
            json={"name": "Alex", "email": "alex@example.com", "issue": "Need bulk quote"},
        )
        self.assertEqual(res.status_code, 201)
        data = res.get_json()
        self.assertTrue(data["created"])
        self.assertTrue(data["ticket"]["ticket_id"].startswith("TKT-"))


if __name__ == "__main__":
    unittest.main()
