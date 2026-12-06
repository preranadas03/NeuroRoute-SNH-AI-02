"""Command-line interface for running NeuroRoute queries and comparative benchmarks."""

import argparse
import json

from neuroroute.benchmark import run_benchmark
from neuroroute.engine import NeuroRouteEngine
from neuroroute.schemas import InferenceRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroRoute: Self-Optimizing AI Inference Architecture CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    q_cmd = sub.add_parser("query", help="Run a single adaptive inference query")
    q_cmd.add_argument("text", type=str, help="Query string")
    q_cmd.add_argument("--mode", default="adaptive", choices=["adaptive", "fixed_small", "fixed_medium_rag", "fixed_large"])
    q_cmd.add_argument("--json", action="store_true", help="Emit full JSON trace")

    sub.add_parser("benchmark", help="Run the 20-query comparative benchmark suite")

    args = parser.parse_args()
    engine = NeuroRouteEngine()

    if args.command == "query":
        res = engine.run(InferenceRequest(query=args.text, force_mode=args.mode), simulate_latency=False)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
            return
        print(f"Pathway      : {res.final_graph.pathway_summary}")
        print(f"Tier / Risk  : {res.complexity.tier_label} (complexity={res.complexity.overall_score}, risk={res.complexity.risk_score})")
        print(f"Final Model  : {res.final_model}")
        print(f"Escalated    : {res.escalated} (count={res.escalation_count})")
        print(f"Confidence   : {res.confidence_history[-1].score} (threshold={res.confidence_history[-1].threshold})")
        print(f"Latency/Cost : {res.total_latency_ms:.1f} ms | ${res.total_cost_usd:.6f} | {res.total_flops_giga:.2f} GFLOPs")
        print(f"Savings vs70B: {res.baseline_comparison['latency_savings_pct']}% latency, {res.baseline_comparison['cost_savings_pct']}% cost")
        print("\n--- Answer ---")
        print(res.answer)

    elif args.command == "benchmark":
        report = run_benchmark(engine)
        print(f"=== NeuroRoute Comparative Benchmark ({report['suite_size']} Queries) ===")
        for p in report["pipelines"]:
            print(
                f"{p['label']:<30} | Acc: {p['accuracy_pct']:5.1f}% | "
                f"AvgLat: {p['avg_latency_ms']:6.1f}ms | P95: {p['p95_latency_ms']:6.1f}ms | "
                f"Cost: ${p['total_cost_usd']:.5f} | FLOPs: {p['avg_flops_giga']:5.1f}G | Esc: {p['escalation_rate_pct']:4.1f}%"
            )
        print("\n=== Improvements ===")
        for k, v in report["improvements"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

