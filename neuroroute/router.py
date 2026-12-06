"""Dynamic Model/Tool Computation Graph (DAG) Generator using NetworkX."""

import uuid
from typing import List

import networkx as nx

from .config import COMPONENT_PROFILES
from .schemas import ComplexityProfile, GraphEdge, GraphNode, RouteGraph


class DynamicGraphGenerator:
    """Synthesizes an executable DAG tailored to each query's complexity, modality, and budget."""

    def build_initial_graph(self, profile: ComplexityProfile, mode: str = "adaptive") -> RouteGraph:
        route_id = f"route-{uuid.uuid4().hex[:8]}"
        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []

        # Fixed baseline modes for ablation and measurable comparison
        if mode == "fixed_small":
            nodes = [
                GraphNode("n_est", "complexity_estimator", "Estimator (Log Only)", "estimator", 1, reason="Telemetry"),
                GraphNode("n_small", "model_small", COMPONENT_PROFILES["model_small"].name, "model", 2, reason="Fixed small baseline"),
                GraphNode("n_gate", "confidence_gate", "Confidence Check (No Escalation)", "gate", 3, reason="Baseline telemetry"),
            ]
            edges = [
                GraphEdge("n_est", "n_small"),
                GraphEdge("n_small", "n_gate"),
            ]
            self._validate_dag(nodes, edges)
            return RouteGraph(route_id=route_id, pathway_summary="Fixed Small (NanoRoute-1.5B)", nodes=nodes, edges=edges)

        if mode == "fixed_medium_rag":
            nodes = [
                GraphNode("n_est", "complexity_estimator", "Estimator (Log Only)", "estimator", 1, reason="Telemetry"),
                GraphNode("n_rag", "rag_retriever", COMPONENT_PROFILES["rag_retriever"].name, "retrieval", 2, reason="Fixed RAG baseline"),
                GraphNode("n_med", "model_medium", COMPONENT_PROFILES["model_medium"].name, "model", 3, reason="Fixed medium baseline"),
                GraphNode("n_gate", "confidence_gate", "Confidence Check (No Escalation)", "gate", 4, reason="Baseline telemetry"),
            ]
            edges = [
                GraphEdge("n_est", "n_rag"),
                GraphEdge("n_rag", "n_med"),
                GraphEdge("n_med", "n_gate"),
            ]
            self._validate_dag(nodes, edges)
            return RouteGraph(route_id=route_id, pathway_summary="Fixed RAG + CoreMind-8B", nodes=nodes, edges=edges)

        if mode == "fixed_large":
            nodes = [
                GraphNode("n_est", "complexity_estimator", "Estimator (Log Only)", "estimator", 1, reason="Telemetry"),
                GraphNode("n_rag", "rag_retriever", COMPONENT_PROFILES["rag_retriever"].name, "retrieval", 2, reason="Always-on RAG"),
                GraphNode("n_large", "model_large", COMPONENT_PROFILES["model_large"].name, "model", 3, reason="Fixed large baseline"),
                GraphNode("n_ver", "verifier_critic", COMPONENT_PROFILES["verifier_critic"].name, "verifier", 4, reason="Always-on verification"),
                GraphNode("n_gate", "confidence_gate", "Confidence Check", "gate", 5, reason="Final audit"),
            ]
            edges = [
                GraphEdge("n_est", "n_rag"),
                GraphEdge("n_rag", "n_large"),
                GraphEdge("n_large", "n_ver"),
                GraphEdge("n_ver", "n_gate"),
            ]
            self._validate_dag(nodes, edges)
            return RouteGraph(route_id=route_id, pathway_summary="Fixed Large (RAG + UltraReason-70B + Verifier)", nodes=nodes, edges=edges)

        # Adaptive NeuroRoute DAG synthesis
        nodes.append(
            GraphNode(
                id="n_est",
                component_id="complexity_estimator",
                label=COMPONENT_PROFILES["complexity_estimator"].name,
                kind="estimator",
                stage=1,
                reason=f"tier={profile.tier_label}, score={profile.overall_score}",
            )
        )

        # Stage 2: Parallelizable preprocessors, retrieval, and symbolic tools
        stage2_ids: List[str] = []
        if profile.needs_vision:
            nodes.append(
                GraphNode(
                    id="n_vision",
                    component_id="vision_analyzer",
                    label=COMPONENT_PROFILES["vision_analyzer"].name,
                    kind="preprocessor",
                    stage=2,
                    reason="Visual payload or visual intent detected",
                )
            )
            edges.append(GraphEdge("n_est", "n_vision", condition="needs_vision"))
            stage2_ids.append("n_vision")

        if profile.needs_audio:
            nodes.append(
                GraphNode(
                    id="n_audio",
                    component_id="audio_analyzer",
                    label=COMPONENT_PROFILES["audio_analyzer"].name,
                    kind="preprocessor",
                    stage=2,
                    reason="Audio payload or acoustic intent detected",
                )
            )
            edges.append(GraphEdge("n_est", "n_audio", condition="needs_audio"))
            stage2_ids.append("n_audio")

        if profile.needs_rag:
            nodes.append(
                GraphNode(
                    id="n_rag",
                    component_id="rag_retriever",
                    label=COMPONENT_PROFILES["rag_retriever"].name,
                    kind="retrieval",
                    stage=2,
                    reason=f"Knowledge need ({profile.knowledge_need:.2f}) in {profile.detected_domain}",
                )
            )
            edges.append(GraphEdge("n_est", "n_rag", condition="needs_rag"))
            stage2_ids.append("n_rag")

        if profile.needs_tool:
            nodes.append(
                GraphNode(
                    id="n_tool",
                    component_id="tool_sandbox",
                    label=COMPONENT_PROFILES["tool_sandbox"].name,
                    kind="tool",
                    stage=2,
                    reason=f"Symbolic/numeric tool need ({profile.tool_need:.2f})",
                )
            )
            edges.append(GraphEdge("n_est", "n_tool", condition="needs_tool"))
            stage2_ids.append("n_tool")

        # Stage 3: Dynamic model tier selection respecting budget constraints
        selected_model_id = self._select_primary_model(profile)
        model_node_id = f"n_{selected_model_id}"
        nodes.append(
            GraphNode(
                id=model_node_id,
                component_id=selected_model_id,
                label=COMPONENT_PROFILES[selected_model_id].name,
                kind="model",
                stage=3,
                reason=f"Selected for {profile.tier_label} tier within ${profile.allocated_budget_usd:.4f} / {profile.allocated_budget_ms:.0f}ms budget",
            )
        )

        if stage2_ids:
            for sid in stage2_ids:
                edges.append(GraphEdge(sid, model_node_id))
        else:
            edges.append(GraphEdge("n_est", model_node_id, condition="direct_route"))

        last_node_id = model_node_id
        next_stage = 4

        # Stage 4: Cross-Model Verification for high-risk or complex synthesis
        if profile.needs_verification and profile.allocated_budget_ms >= 1200.0:
            nodes.append(
                GraphNode(
                    id="n_ver",
                    component_id="verifier_critic",
                    label=COMPONENT_PROFILES["verifier_critic"].name,
                    kind="verifier",
                    stage=next_stage,
                    reason=f"High-risk/complex verification (risk={profile.risk_score:.2f})",
                )
            )
            edges.append(GraphEdge(last_node_id, "n_ver", condition="needs_verification"))
            last_node_id = "n_ver"
            next_stage += 1

        # Final Stage: Confidence & Escalation Gate
        nodes.append(
            GraphNode(
                id="n_gate",
                component_id="confidence_gate",
                label="Confidence & Escalation Gate",
                kind="gate",
                stage=next_stage,
                reason="Verify calibrated confidence vs risk threshold",
            )
        )
        edges.append(GraphEdge(last_node_id, "n_gate"))

        self._validate_dag(nodes, edges)
        summary = self._summarize_pathway(nodes)
        return RouteGraph(route_id=route_id, pathway_summary=summary, nodes=nodes, edges=edges)

    def _select_primary_model(self, profile: ComplexityProfile) -> str:
        # Respect strict caller budget overrides first
        if profile.allocated_budget_ms <= 300.0 or profile.allocated_budget_usd <= 0.0006:
            return "model_small"

        if profile.tier_label == "easy" and not (profile.needs_rag or profile.needs_vision or profile.needs_audio):
            return "model_small"

        if profile.tier_label in {"complex", "high_risk"} and profile.allocated_budget_ms >= 1500.0:
            return "model_large"

        return "model_medium"

    def append_escalation(
        self,
        graph: RouteGraph,
        next_model_id: str,
        include_rag: bool,
        include_verifier: bool,
        escalation_index: int,
        reason: str,
    ) -> List[GraphNode]:
        """Mutate the RouteGraph in-place to add an escalation branch before the gate."""
        gate_node = next((n for n in graph.nodes if n.id == "n_gate"), None)
        base_stage = gate_node.stage if gate_node else (max((n.stage for n in graph.nodes), default=3) + 1)

        # Find source node currently feeding n_gate
        prev_sources = [e.source for e in graph.edges if e.target == "n_gate"]
        graph.edges = [e for e in graph.edges if e.target != "n_gate"]
        anchor = prev_sources[-1] if prev_sources else graph.nodes[-1].id

        added_nodes: List[GraphNode] = []
        current_stage = base_stage

        if include_rag and not any(n.component_id == "rag_retriever" for n in graph.nodes):
            rag_id = f"n_esc_rag_{escalation_index}"
            rag_node = GraphNode(
                id=rag_id,
                component_id="rag_retriever",
                label=f"[Escalated] {COMPONENT_PROFILES['rag_retriever'].name}",
                kind="retrieval",
                stage=current_stage,
                status="escalated",
                reason=reason,
            )
            graph.nodes.append(rag_node)
            added_nodes.append(rag_node)
            graph.edges.append(GraphEdge(anchor, rag_id, condition="escalation_rag"))
            anchor = rag_id
            current_stage += 1

        model_node_id = f"n_esc_{next_model_id}_{escalation_index}"
        model_node = GraphNode(
            id=model_node_id,
            component_id=next_model_id,
            label=f"[Escalated] {COMPONENT_PROFILES[next_model_id].name}",
            kind="model",
            stage=current_stage,
            status="escalated",
            reason=reason,
        )
        graph.nodes.append(model_node)
        added_nodes.append(model_node)
        graph.edges.append(GraphEdge(anchor, model_node_id, condition="confidence_escalation"))
        anchor = model_node_id
        current_stage += 1

        if include_verifier:
            ver_id = f"n_esc_ver_{escalation_index}"
            ver_node = GraphNode(
                id=ver_id,
                component_id="verifier_critic",
                label=f"[Escalated] {COMPONENT_PROFILES['verifier_critic'].name}",
                kind="verifier",
                stage=current_stage,
                status="escalated",
                reason="Cross-model verification after escalation",
            )
            graph.nodes.append(ver_node)
            added_nodes.append(ver_node)
            graph.edges.append(GraphEdge(anchor, ver_id, condition="escalation_verify"))
            anchor = ver_id
            current_stage += 1

        if gate_node:
            gate_node.stage = current_stage
            graph.edges.append(GraphEdge(anchor, gate_node.id, condition="recheck"))

        self._validate_dag(graph.nodes, graph.edges)
        graph.pathway_summary = self._summarize_pathway(graph.nodes)
        return added_nodes

    @staticmethod
    def _validate_dag(nodes: List[GraphNode], edges: List[GraphEdge]) -> None:
        g = nx.DiGraph()
        for n in nodes:
            g.add_node(n.id)
        for e in edges:
            g.add_edge(e.source, e.target)
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError("Generated computation graph is not a valid DAG.")

    @staticmethod
    def _summarize_pathway(nodes: List[GraphNode]) -> str:
        meaningful = [n.component_id for n in nodes if n.component_id not in {"complexity_estimator", "confidence_gate"}]
        pretty = {
            "vision_analyzer": "Vision",
            "audio_analyzer": "Audio",
            "rag_retriever": "RAG",
            "tool_sandbox": "SymPy-Tool",
            "model_small": "Small(1.5B)",
            "model_medium": "Medium(8B)",
            "model_large": "Large(70B)",
            "verifier_critic": "Verifier",
        }
        parts = [pretty.get(cid, cid) for cid in meaningful]
        return " -> ".join(parts) if parts else "Direct"

