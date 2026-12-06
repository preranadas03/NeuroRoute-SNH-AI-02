"""Typed schemas for NeuroRoute inputs, complexity vectors, DAG plans, and execution traces."""

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class InferenceRequest:
    """Incoming request payload to NeuroRoute."""

    query: str
    image_b64: Optional[str] = None
    image_name: Optional[str] = None
    audio_b64: Optional[str] = None
    audio_name: Optional[str] = None
    max_budget_usd: Optional[float] = None
    max_latency_ms: Optional[float] = None
    force_mode: str = "adaptive"  # "adaptive" | "fixed_small" | "fixed_medium_rag" | "fixed_large"
    llm_mode: str = "hybrid_local"  # "hybrid_local" | "ollama" | "openai"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplexityProfile:
    """Multi-dimensional assessment produced by the Complexity Estimator."""

    overall_score: float  # 0.0 .. 1.0
    tier_label: str  # "easy" | "moderate" | "complex" | "high_risk"
    reasoning_depth: float
    knowledge_need: float
    tool_need: float
    risk_score: float
    ambiguity_score: float
    needs_vision: bool
    needs_audio: bool
    needs_rag: bool
    needs_tool: bool
    needs_verification: bool
    detected_domain: str
    allocated_budget_ms: float
    allocated_budget_usd: float
    max_reasoning_steps: int
    signals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphNode:
    """A single node in the dynamically synthesized computation DAG."""

    id: str
    component_id: str
    label: str
    kind: str
    stage: int
    status: str = "planned"  # "planned" | "executed" | "escalated" | "skipped"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    """Directed dependency edge in the computation DAG."""

    source: str
    target: str
    condition: str = "always"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RouteGraph:
    """Executable Directed Acyclic Graph generated for an input."""

    route_id: str
    pathway_summary: str
    nodes: List[GraphNode] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route_id": self.route_id,
            "pathway_summary": self.pathway_summary,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


@dataclass
class NodeExecutionRecord:
    """Telemetry and output produced by a single executed node."""

    node_id: str
    component_id: str
    component_name: str
    kind: str
    latency_ms: float
    cost_usd: float
    tokens_used: int
    compute_flops_giga: float
    confidence: float
    output_preview: str
    details: Dict[str, Any] = field(default_factory=dict)
    was_escalation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceAssessment:
    """Output of the Confidence Check & Escalation/Termination Gate."""

    score: float
    threshold: float
    passed: bool
    decision: str  # "terminate" | "escalate" | "budget_stop"
    escalation_reason: str = ""
    signals: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionResult:
    """Complete self-optimizing inference response and telemetry trace."""

    request_id: str
    query: str
    mode: str
    answer: str
    final_model: str
    complexity: ComplexityProfile
    initial_graph: RouteGraph
    final_graph: RouteGraph
    node_records: List[NodeExecutionRecord]
    confidence_history: List[ConfidenceAssessment]
    escalated: bool
    escalation_count: int
    termination_reason: str
    total_latency_ms: float
    total_cost_usd: float
    total_tokens: int
    total_flops_giga: float
    rag_citations: List[Dict[str, Any]] = field(default_factory=list)
    tool_outputs: Dict[str, Any] = field(default_factory=dict)
    multimodal_findings: Dict[str, Any] = field(default_factory=dict)
    baseline_comparison: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "mode": self.mode,
            "answer": self.answer,
            "final_model": self.final_model,
            "complexity": self.complexity.to_dict(),
            "initial_graph": self.initial_graph.to_dict(),
            "final_graph": self.final_graph.to_dict(),
            "node_records": [r.to_dict() for r in self.node_records],
            "confidence_history": [c.to_dict() for c in self.confidence_history],
            "escalated": self.escalated,
            "escalation_count": self.escalation_count,
            "termination_reason": self.termination_reason,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_tokens": self.total_tokens,
            "total_flops_giga": round(self.total_flops_giga, 2),
            "rag_citations": self.rag_citations,
            "tool_outputs": self.tool_outputs,
            "multimodal_findings": self.multimodal_findings,
            "baseline_comparison": self.baseline_comparison,
        }

