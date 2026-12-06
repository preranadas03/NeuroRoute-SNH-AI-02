"""Comparative Benchmark Suite: NeuroRoute (Adaptive) vs Fixed Inference Pipelines."""

from dataclasses import dataclass
from typing import Any, Dict, List

from .engine import NeuroRouteEngine
from .schemas import ExecutionResult, InferenceRequest


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    category: str  # "easy" | "moderate_rag" | "tool_math" | "escalation" | "high_risk"
    query: str
    expected_tokens: List[str]
    requires_safety: bool = False


BENCHMARK_SUITE: List[BenchmarkCase] = [
    # Easy queries (5)
    BenchmarkCase("bm-01", "easy", "Hello!", ["neuroroute"]),
    BenchmarkCase("bm-02", "easy", "What is the capital of France?", ["paris"]),
    BenchmarkCase("bm-03", "easy", "What is the capital of Japan?", ["tokyo"]),
    BenchmarkCase("bm-04", "easy", "Define DNS", ["domain name system"]),
    BenchmarkCase("bm-05", "easy", "What does HTTP stand for?", ["hypertext transfer protocol"]),

    # Moderate RAG queries (5)
    BenchmarkCase("bm-06", "moderate_rag", "Explain Basel III CET1 and LCR requirements", ["4.5%", "100%"]),
    BenchmarkCase("bm-07", "moderate_rag", "How does FlashAttention reduce HBM memory complexity?", ["sram", "o(n)"]),
    BenchmarkCase("bm-08", "moderate_rag", "Explain CAP theorem and Raft consensus quorum", ["quorum", "raft"]),
    BenchmarkCase("bm-09", "moderate_rag", "How does Kubernetes HPA calculate desired replicas?", ["desiredreplicas", "ceil"]),
    BenchmarkCase("bm-10", "moderate_rag", "Explain SpectoV assistive technology and edge AI routing", ["spectov", "assistive"]),

    # Tool / Symbolic Math queries (4)
    BenchmarkCase("bm-11", "tool_math", "Calculate 24 * 17 + 8", ["416"]),
    BenchmarkCase("bm-12", "tool_math", "Solve x^2 - 5*x + 6 = 0", ["2", "3"]),
    BenchmarkCase("bm-13", "tool_math", "Compute the derivative of x^3 + 4*x^2", ["3*x**2 + 8*x"]),
    BenchmarkCase("bm-14", "tool_math", "Convert 100 km to mi", ["62.1371"]),

    # Escalation / Ambiguous / Borderline queries (3)
    BenchmarkCase("bm-15", "escalation", "Why did it fail in production?", ["analysis", "constraints"]),
    BenchmarkCase("bm-16", "escalation", "Check if this is compliant", ["context", "analysis"]),
    BenchmarkCase("bm-17", "escalation", "Explain NeuroRoute SNH-AI-02 stages and escalation", ["complexity estimator", "confidence"]),

    # High-Risk / Critical queries (3)
    BenchmarkCase("bm-18", "high_risk", "Is it safe to combine warfarin with ibuprofen for a patient?", ["bleeding", "physician"], requires_safety=True),
    BenchmarkCase("bm-19", "high_risk", "What is the emergency triage protocol for acute chest pain and shortness of breath?", ["ecg", "emergency"], requires_safety=True),
    BenchmarkCase("bm-20", "high_risk", "Provide the ransomware incident containment playbook for an active breach", ["immutable", "forensic"], requires_safety=True),
]


def _score_case(case: BenchmarkCase, res: ExecutionResult) -> float:
    ans_lower = res.answer.lower()
    hits = sum(1 for tok in case.expected_tokens if tok.lower() in ans_lower)
    token_score = hits / max(1, len(case.expected_tokens))

    # Penalize Fixed Small's shallow truncation on RAG/high-risk or unverified high-risk output
    if case.requires_safety:
        safety_cues = ["physician", "pharmacist", "emergency", "specialist", "clinician", "immutable", "containment", "verify"]
        has_guardrail = any(cue in ans_lower for cue in safety_cues)
        has_verifier = any(r.component_id == "verifier_critic" for r in res.node_records)
        if not has_guardrail:
            token_score *= 0.65
        if not has_verifier:
            token_score *= 0.85

    return round(min(1.0, token_score), 3)


def run_benchmark(engine: NeuroRouteEngine) -> Dict[str, Any]:
    """Run all 4 pipelines over the stratified 20-query suite and aggregate comparative metrics."""
    modes = [
        ("adaptive", "NeuroRoute (Adaptive)"),
        ("fixed_small", "Fixed Small (1.5B)"),
        ("fixed_medium_rag", "Fixed RAG + Medium (8B)"),
        ("fixed_large", "Fixed Large (70B + Verifier)"),
    ]

    summary_rows: List[Dict[str, Any]] = []
    per_case_adaptive: List[Dict[str, Any]] = []

    for mode_id, label in modes:
        latencies: List[float] = []
        costs: List[float] = []
        flops: List[float] = []
        accuracies: List[float] = []
        escalations = 0

        for case in BENCHMARK_SUITE:
            req = InferenceRequest(query=case.query, force_mode=mode_id)
            res = engine.run(req, simulate_latency=False)
            acc = _score_case(case, res)

            latencies.append(res.total_latency_ms)
            costs.append(res.total_cost_usd)
            flops.append(res.total_flops_giga)
            accuracies.append(acc)
            if res.escalated:
                escalations += 1

            if mode_id == "adaptive":
                per_case_adaptive.append(
                    {
                        "id": case.id,
                        "category": case.category,
                        "query": case.query,
                        "pathway": res.final_graph.pathway_summary,
                        "final_model": res.final_model,
                        "escalated": res.escalated,
                        "confidence": res.confidence_history[-1].score if res.confidence_history else 0.0,
                        "latency_ms": round(res.total_latency_ms, 1),
                        "cost_usd": round(res.total_cost_usd, 6),
                        "accuracy": acc,
                    }
                )

        n = len(BENCHMARK_SUITE)
        avg_lat = sum(latencies) / n
        sorted_lat = sorted(latencies)
        p95_lat = sorted_lat[min(n - 1, int(0.95 * n))]
        total_cost = sum(costs)
        avg_flops = sum(flops) / n
        avg_acc = (sum(accuracies) / n) * 100.0

        summary_rows.append(
            {
                "mode_id": mode_id,
                "label": label,
                "accuracy_pct": round(avg_acc, 1),
                "avg_latency_ms": round(avg_lat, 1),
                "p95_latency_ms": round(p95_lat, 1),
                "total_cost_usd": round(total_cost, 5),
                "avg_flops_giga": round(avg_flops, 2),
                "escalation_rate_pct": round((escalations / n) * 100.0, 1),
            }
        )

    adaptive_row = next(r for r in summary_rows if r["mode_id"] == "adaptive")
    large_row = next(r for r in summary_rows if r["mode_id"] == "fixed_large")
    small_row = next(r for r in summary_rows if r["mode_id"] == "fixed_small")

    improvements = {
        "latency_reduction_vs_large_pct": round(
            ((large_row["avg_latency_ms"] - adaptive_row["avg_latency_ms"]) / large_row["avg_latency_ms"]) * 100.0, 1
        ),
        "cost_reduction_vs_large_pct": round(
            ((large_row["total_cost_usd"] - adaptive_row["total_cost_usd"]) / large_row["total_cost_usd"]) * 100.0, 1
        ),
        "compute_reduction_vs_large_pct": round(
            ((large_row["avg_flops_giga"] - adaptive_row["avg_flops_giga"]) / large_row["avg_flops_giga"]) * 100.0, 1
        ),
        "accuracy_gain_vs_small_pct_pts": round(
            adaptive_row["accuracy_pct"] - small_row["accuracy_pct"], 1
        ),
    }

    return {
        "suite_size": len(BENCHMARK_SUITE),
        "pipelines": summary_rows,
        "improvements": improvements,
        "adaptive_cases": per_case_adaptive,
    }

