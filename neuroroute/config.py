"""Configuration profiles for NeuroRoute models, components, budgets, and routing thresholds."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ComponentProfile:
    """Cost, latency, and capability metadata for a computational component."""

    id: str
    name: str
    kind: str  # "estimator" | "preprocessor" | "retrieval" | "tool" | "model" | "verifier"
    tier: int  # 0 for non-model, 1=small, 2=medium, 3=large, 4=verifier
    base_latency_ms: float
    latency_jitter_ms: float
    cost_per_1k_tokens_usd: float
    fixed_invocation_cost_usd: float
    avg_tokens: int
    compute_flops_giga: float
    capability_summary: str


COMPONENT_PROFILES: Dict[str, ComponentProfile] = {
    "complexity_estimator": ComponentProfile(
        id="complexity_estimator",
        name="Complexity & Risk Estimator",
        kind="estimator",
        tier=0,
        base_latency_ms=8.0,
        latency_jitter_ms=3.0,
        cost_per_1k_tokens_usd=0.0,
        fixed_invocation_cost_usd=0.000005,
        avg_tokens=32,
        compute_flops_giga=0.05,
        capability_summary="Extracts lexical, semantic, domain-risk, tool, and modality signals.",
    ),
    "vision_analyzer": ComponentProfile(
        id="vision_analyzer",
        name="Vision Preprocessor (CV2/PIL)",
        kind="preprocessor",
        tier=0,
        base_latency_ms=48.0,
        latency_jitter_ms=14.0,
        cost_per_1k_tokens_usd=0.0,
        fixed_invocation_cost_usd=0.00018,
        avg_tokens=160,
        compute_flops_giga=2.4,
        capability_summary="Extracts resolution, edge density, dominant palette, contrast, and structural contours.",
    ),
    "audio_analyzer": ComponentProfile(
        id="audio_analyzer",
        name="Audio Spectral Analyzer (FFT)",
        kind="preprocessor",
        tier=0,
        base_latency_ms=42.0,
        latency_jitter_ms=12.0,
        cost_per_1k_tokens_usd=0.0,
        fixed_invocation_cost_usd=0.00015,
        avg_tokens=140,
        compute_flops_giga=1.8,
        capability_summary="Computes duration, RMS energy, zero-crossing rate, and dominant spectral bands.",
    ),
    "rag_retriever": ComponentProfile(
        id="rag_retriever",
        name="Hybrid TF-IDF / BM25 RAG",
        kind="retrieval",
        tier=0,
        base_latency_ms=65.0,
        latency_jitter_ms=20.0,
        cost_per_1k_tokens_usd=0.0,
        fixed_invocation_cost_usd=0.00012,
        avg_tokens=380,
        compute_flops_giga=0.4,
        capability_summary="Retrieves top-k grounded evidence passages with cosine/BM25 relevance scores.",
    ),
    "tool_sandbox": ComponentProfile(
        id="tool_sandbox",
        name="Symbolic & Tool Sandbox",
        kind="tool",
        tier=0,
        base_latency_ms=32.0,
        latency_jitter_ms=10.0,
        cost_per_1k_tokens_usd=0.0,
        fixed_invocation_cost_usd=0.00004,
        avg_tokens=90,
        compute_flops_giga=0.15,
        capability_summary="Executes exact SymPy math, equation solving, statistics, and unit conversions.",
    ),
    "model_small": ComponentProfile(
        id="model_small",
        name="NanoRoute-1.5B (Small)",
        kind="model",
        tier=1,
        base_latency_ms=105.0,
        latency_jitter_ms=20.0,
        cost_per_1k_tokens_usd=0.00015,
        fixed_invocation_cost_usd=0.00002,
        avg_tokens=140,
        compute_flops_giga=3.2,
        capability_summary="Ultra-fast lightweight model for greetings, simple definitions, and direct lookups.",
    ),
    "model_medium": ComponentProfile(
        id="model_medium",
        name="CoreMind-8B (Medium)",
        kind="model",
        tier=2,
        base_latency_ms=460.0,
        latency_jitter_ms=60.0,
        cost_per_1k_tokens_usd=0.0012,
        fixed_invocation_cost_usd=0.00015,
        avg_tokens=420,
        compute_flops_giga=24.0,
        capability_summary="Balanced reasoning model ideal for RAG synthesis, summaries, and structured workflows.",
    ),
    "model_large": ComponentProfile(
        id="model_large",
        name="UltraReason-70B (Large)",
        kind="model",
        tier=3,
        base_latency_ms=1520.0,
        latency_jitter_ms=180.0,
        cost_per_1k_tokens_usd=0.012,
        fixed_invocation_cost_usd=0.0012,
        avg_tokens=920,
        compute_flops_giga=180.0,
        capability_summary="High-capacity deep reasoning model for multi-step analysis, architecture, and critical tasks.",
    ),
    "verifier_critic": ComponentProfile(
        id="verifier_critic",
        name="Cross-Model Verifier Critic",
        kind="verifier",
        tier=4,
        base_latency_ms=540.0,
        latency_jitter_ms=70.0,
        cost_per_1k_tokens_usd=0.0025,
        fixed_invocation_cost_usd=0.00035,
        avg_tokens=360,
        compute_flops_giga=32.0,
        capability_summary="Audits draft outputs against RAG evidence, tool results, and policy risk invariants.",
    ),
}


@dataclass(frozen=True)
class RoutingPolicy:
    """Thresholds and budget boundaries governing dynamic routing and escalation."""

    easy_complexity_max: float = 0.34
    moderate_complexity_max: float = 0.68
    high_risk_threshold: float = 0.65
    rag_trigger_threshold: float = 0.42
    tool_trigger_threshold: float = 0.45

    # Confidence thresholds by risk level
    base_confidence_threshold: float = 0.74
    high_risk_confidence_threshold: float = 0.86

    # Budget tiers (in milliseconds and USD)
    low_budget_ms: float = 250.0
    medium_budget_ms: float = 1100.0
    high_budget_ms: float = 4000.0

    low_budget_usd: float = 0.0005
    medium_budget_usd: float = 0.0035
    high_budget_usd: float = 0.035

    max_escalations: int = 2
    simulate_realistic_latency: bool = True


DEFAULT_POLICY = RoutingPolicy()

