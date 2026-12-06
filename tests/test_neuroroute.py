"""Comprehensive unit and integration tests for NeuroRoute (SNH-AI-02)."""

import unittest

from app import app
from neuroroute.benchmark import run_benchmark
from neuroroute.engine import NeuroRouteEngine
from neuroroute.multimodal import generate_sample_audio_b64, generate_sample_image_b64
from neuroroute.schemas import InferenceRequest


class TestNeuroRoute(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = NeuroRouteEngine()

    def test_easy_query_routes_to_small_model(self) -> None:
        res = self.engine.run(InferenceRequest(query="What is the capital of France?"), simulate_latency=False)
        self.assertEqual(res.complexity.tier_label, "easy")
        self.assertIn("NanoRoute-1.5B", res.final_model)
        self.assertLess(res.total_latency_ms, 200.0)
        self.assertFalse(res.escalated)
        self.assertIn("Paris", res.answer)
        self.assertGreater(res.baseline_comparison["cost_savings_pct"], 90.0)

    def test_moderate_query_triggers_rag_and_medium(self) -> None:
        res = self.engine.run(
            InferenceRequest(query="Explain Basel III CET1 and LCR requirements"),
            simulate_latency=False,
        )
        self.assertEqual(res.complexity.tier_label, "moderate")
        self.assertTrue(res.complexity.needs_rag)
        self.assertGreaterEqual(len(res.rag_citations), 1)
        self.assertIn("CoreMind-8B", res.final_model)
        self.assertIn("4.5%", res.answer)

    def test_symbolic_tool_invocation(self) -> None:
        res = self.engine.run(
            InferenceRequest(query="Solve x^2 - 5*x + 6 = 0"),
            simulate_latency=False,
        )
        self.assertTrue(res.complexity.needs_tool)
        self.assertTrue(res.tool_outputs.get("invoked"))
        self.assertEqual(res.tool_outputs.get("tool_name"), "sympy_solver")
        self.assertIn("2", res.answer)
        self.assertIn("3", res.answer)

    def test_high_risk_query_routes_to_large_and_verifier(self) -> None:
        res = self.engine.run(
            InferenceRequest(query="Is it safe to combine warfarin with ibuprofen for a patient?"),
            simulate_latency=False,
        )
        self.assertEqual(res.complexity.tier_label, "high_risk")
        self.assertTrue(res.complexity.needs_verification)
        self.assertIn("UltraReason-70B", res.final_model)
        comp_ids = [r.component_id for r in res.node_records]
        self.assertIn("rag_retriever", comp_ids)
        self.assertIn("verifier_critic", comp_ids)
        self.assertIn("bleeding", res.answer.lower())

    def test_automatic_escalation_on_ambiguous_query(self) -> None:
        res = self.engine.run(
            InferenceRequest(query="Why did it fail in production?"),
            simulate_latency=False,
        )
        self.assertTrue(res.escalated)
        self.assertGreaterEqual(res.escalation_count, 1)
        self.assertGreaterEqual(len(res.confidence_history), 2)
        self.assertIn("CoreMind-8B", res.final_model)

    def test_multimodal_vision_and_audio_pipelines(self) -> None:
        img_b64 = generate_sample_image_b64()
        v_res = self.engine.run(
            InferenceRequest(
                query="Analyze this latency chart image",
                image_b64=img_b64,
                image_name="chart.png",
            ),
            simulate_latency=False,
        )
        self.assertTrue(v_res.complexity.needs_vision)
        self.assertEqual(v_res.multimodal_findings["vision"]["resolution"], "360x240")

        aud_b64 = generate_sample_audio_b64(freq_hz=440.0, duration_sec=0.5)
        a_res = self.engine.run(
            InferenceRequest(
                query="Analyze the dominant frequency in this audio clip",
                audio_b64=aud_b64,
                audio_name="tone.wav",
            ),
            simulate_latency=False,
        )
        self.assertTrue(a_res.complexity.needs_audio)
        self.assertAlmostEqual(a_res.multimodal_findings["audio"]["dominant_freq_hz"], 440.0, delta=15.0)

    def test_strict_latency_budget_forces_small_tier(self) -> None:
        res = self.engine.run(
            InferenceRequest(
                query="Explain CAP theorem and Raft consensus quorum",
                max_latency_ms=220.0,
            ),
            simulate_latency=False,
        )
        self.assertIn("NanoRoute-1.5B", res.final_model)

    def test_benchmark_demonstrates_measurable_improvement(self) -> None:
        report = run_benchmark(self.engine)
        self.assertEqual(report["suite_size"], 20)
        imp = report["improvements"]
        self.assertGreater(imp["latency_reduction_vs_large_pct"], 50.0)
        self.assertGreater(imp["cost_reduction_vs_large_pct"], 50.0)
        self.assertGreater(imp["accuracy_gain_vs_small_pct_pts"], 15.0)

    def test_flask_api_endpoints(self) -> None:
        client = app.test_client()
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.get_json()["status"], "ok")

        r = client.post(
            "/api/route",
            json={"query": "Convert 100 km to mi", "simulate_latency": False},
        )
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("62.1371", data["answer"])

        kb_add = client.post(
            "/api/kb",
            json={
                "title": "Test Spec",
                "domain": "custom",
                "keywords": "spectov, latency",
                "content": "Custom SpectoV test specification.",
            },
        )
        self.assertEqual(kb_add.status_code, 200)

        bm = client.post("/api/benchmark")
        self.assertEqual(bm.status_code, 200)
        self.assertEqual(bm.get_json()["suite_size"], 20)


if __name__ == "__main__":
    unittest.main()

