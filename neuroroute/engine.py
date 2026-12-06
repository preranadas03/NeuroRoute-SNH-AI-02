"""NeuroRoute Core Orchestrator: Estimate -> Graph Gen -> Execute -> Confidence Check -> Escalate/Terminate."""

import copy
import time
import uuid
from typing import Any, Dict, List, Optional

from .confidence import ConfidenceGate
from .config import COMPONENT_PROFILES, DEFAULT_POLICY, RoutingPolicy
from .estimator import ComplexityEstimator
from .models import ModelExecutor
from .multimodal import AudioPreprocessor, VisionPreprocessor
from .rag import HybridRAGRetriever
from .router import DynamicGraphGenerator
from .schemas import (
    ConfidenceAssessment,
    ExecutionResult,
    GraphNode,
    InferenceRequest,
    NodeExecutionRecord,
    RouteGraph,
)
from .tools import SymbolicToolSandbox


class NeuroRouteEngine:
    """Self-optimizing AI inference engine with dynamic DAG routing and automatic escalation."""

    def __init__(
        self,
        policy: RoutingPolicy = DEFAULT_POLICY,
        rag: Optional[HybridRAGRetriever] = None,
    ) -> None:
        self.policy = policy
        self.estimator = ComplexityEstimator(policy)
        self.rag = rag or HybridRAGRetriever()
        self.tools = SymbolicToolSandbox()
        self.vision = VisionPreprocessor()
        self.audio = AudioPreprocessor()
        self.router = DynamicGraphGenerator()
        self.models = ModelExecutor()
        self.gate = ConfidenceGate(policy)
        self.execution_history: List[Dict[str, Any]] = []

    def run(
        self,
        request: InferenceRequest,
        simulate_latency: Optional[bool] = None,
    ) -> ExecutionResult:
        """Execute end-to-end adaptive inference for a single request."""
        request_id = f"req-{uuid.uuid4().hex[:8]}"
        do_sim = self.policy.simulate_realistic_latency if simulate_latency is None else simulate_latency

        # Stage 1: Complexity Estimation
        t_est_start = time.perf_counter()
        profile = self.estimator.estimate(request)
        est_wall_ms = (time.perf_counter() - t_est_start) * 1000.0
        est_latency = self._compute_component_latency("complexity_estimator", est_wall_ms, do_sim=False)
        est_prof = COMPONENT_PROFILES["complexity_estimator"]

        # Stage 2: Dynamic DAG Generation
        initial_graph = self.router.build_initial_graph(profile, mode=request.force_mode)
        working_graph = copy.deepcopy(initial_graph)

        records: List[NodeExecutionRecord] = [
            NodeExecutionRecord(
                node_id="n_est",
                component_id="complexity_estimator",
                component_name=est_prof.name,
                kind="estimator",
                latency_ms=round(est_latency, 2),
                cost_usd=est_prof.fixed_invocation_cost_usd,
                tokens_used=est_prof.avg_tokens,
                compute_flops_giga=est_prof.compute_flops_giga,
                confidence=1.0,
                output_preview=(
                    f"Tier={profile.tier_label} | Complexity={profile.overall_score} | "
                    f"Risk={profile.risk_score} | Domain={profile.detected_domain}"
                ),
                details=profile.to_dict(),
            )
        ]

        # Shared execution context across DAG nodes
        rag_docs: List[Dict[str, Any]] = []
        tool_result: Dict[str, Any] = {}
        vision_info: Dict[str, Any] = {}
        audio_info: Dict[str, Any] = {}
        multimodal_findings: Dict[str, Any] = {}
        draft_answer = ""
        model_confidence = 0.8
        current_model_id = "model_small"
        verifier_result: Optional[Dict[str, Any]] = None

        # Execute planned nodes (excluding estimator and gate)
        for node in working_graph.nodes:
            if node.component_id in {"complexity_estimator", "confidence_gate"}:
                node.status = "executed" if node.component_id == "complexity_estimator" else "planned"
                continue
            rec, state_updates = self._execute_node(
                node=node,
                request=request,
                profile=profile,
                rag_docs=rag_docs,
                tool_result=tool_result,
                vision_info=vision_info,
                audio_info=audio_info,
                draft_answer=draft_answer,
                source_model_id=current_model_id,
                do_sim=do_sim,
                was_escalation=False,
            )
            records.append(rec)
            node.status = "executed"

            if "rag_docs" in state_updates:
                rag_docs = state_updates["rag_docs"]
            if "tool_result" in state_updates:
                tool_result = state_updates["tool_result"]
            if "vision_info" in state_updates:
                vision_info = state_updates["vision_info"]
                multimodal_findings["vision"] = vision_info
            if "audio_info" in state_updates:
                audio_info = state_updates["audio_info"]
                multimodal_findings["audio"] = audio_info
            if "draft_answer" in state_updates:
                draft_answer = state_updates["draft_answer"]
                model_confidence = state_updates["model_confidence"]
                current_model_id = state_updates["model_id"]
            if "verifier_result" in state_updates:
                verifier_result = state_updates["verifier_result"]

        # Stage 4 & 5: Confidence Check & Automatic Escalation Loop
        confidence_history: List[ConfidenceAssessment] = []
        escalation_count = 0
        allow_escalation = request.force_mode == "adaptive"

        while True:
            total_lat = sum(r.latency_ms for r in records)
            total_cost = sum(r.cost_usd for r in records)

            assessment = self.gate.evaluate(
                profile=profile,
                model_confidence=model_confidence,
                rag_docs=rag_docs,
                tool_result=tool_result,
                verifier_result=verifier_result,
                current_model_id=current_model_id,
                escalation_count=escalation_count,
                elapsed_ms=total_lat,
                spent_usd=total_cost,
                allow_escalation=allow_escalation,
            )
            confidence_history.append(assessment)

            if assessment.decision != "escalate":
                termination_reason = (
                    "Confidence threshold satisfied — early exit."
                    if assessment.passed
                    else assessment.escalation_reason
                )
                break

            # Determine escalation target
            escalation_count += 1
            next_model_id = self._next_escalation_model(current_model_id)
            need_rag_now = not rag_docs and profile.knowledge_need >= 0.25
            need_ver_now = next_model_id == "model_large" or profile.risk_score >= 0.55

            added_nodes = self.router.append_escalation(
                graph=working_graph,
                next_model_id=next_model_id,
                include_rag=need_rag_now,
                include_verifier=need_ver_now,
                escalation_index=escalation_count,
                reason=assessment.escalation_reason,
            )

            verifier_result = None
            for esc_node in added_nodes:
                rec, state_updates = self._execute_node(
                    node=esc_node,
                    request=request,
                    profile=profile,
                    rag_docs=rag_docs,
                    tool_result=tool_result,
                    vision_info=vision_info,
                    audio_info=audio_info,
                    draft_answer=draft_answer,
                    source_model_id=current_model_id,
                    do_sim=do_sim,
                    was_escalation=True,
                )
                records.append(rec)
                esc_node.status = "executed"

                if "rag_docs" in state_updates:
                    rag_docs = state_updates["rag_docs"]
                if "draft_answer" in state_updates:
                    draft_answer = state_updates["draft_answer"]
                    model_confidence = state_updates["model_confidence"]
                    current_model_id = state_updates["model_id"]
                if "verifier_result" in state_updates:
                    verifier_result = state_updates["verifier_result"]

        # Mark final gate node executed
        for n in working_graph.nodes:
            if n.id == "n_gate":
                n.status = "executed"

        total_latency_ms = sum(r.latency_ms for r in records)
        total_cost_usd = sum(r.cost_usd for r in records)
        total_tokens = sum(r.tokens_used for r in records)
        total_flops_giga = sum(r.compute_flops_giga for r in records)

        baseline_cmp = self._compute_fixed_large_baseline_savings(
            total_latency_ms=total_latency_ms,
            total_cost_usd=total_cost_usd,
            total_flops_giga=total_flops_giga,
        )

        result = ExecutionResult(
            request_id=request_id,
            query=request.query,
            mode=request.force_mode,
            answer=draft_answer,
            final_model=COMPONENT_PROFILES[current_model_id].name,
            complexity=profile,
            initial_graph=initial_graph,
            final_graph=working_graph,
            node_records=records,
            confidence_history=confidence_history,
            escalated=escalation_count > 0,
            escalation_count=escalation_count,
            termination_reason=termination_reason,
            total_latency_ms=total_latency_ms,
            total_cost_usd=total_cost_usd,
            total_tokens=total_tokens,
            total_flops_giga=total_flops_giga,
            rag_citations=rag_docs,
            tool_outputs=tool_result,
            multimodal_findings=multimodal_findings,
            baseline_comparison=baseline_cmp,
        )

        self.execution_history.append(
            {
                "request_id": result.request_id,
                "query": result.query[:90],
                "tier": profile.tier_label,
                "pathway": working_graph.pathway_summary,
                "escalated": result.escalated,
                "confidence": confidence_history[-1].score if confidence_history else 0.0,
                "latency_ms": round(total_latency_ms, 1),
                "cost_usd": round(total_cost_usd, 6),
                "savings_pct": baseline_cmp["cost_savings_pct"],
            }
        )
        if len(self.execution_history) > 50:
            self.execution_history = self.execution_history[-50:]

        return result

    def _execute_node(
        self,
        node: GraphNode,
        request: InferenceRequest,
        profile: Any,
        rag_docs: List[Dict[str, Any]],
        tool_result: Dict[str, Any],
        vision_info: Dict[str, Any],
        audio_info: Dict[str, Any],
        draft_answer: str,
        source_model_id: str,
        do_sim: bool,
        was_escalation: bool,
    ) -> tuple[NodeExecutionRecord, Dict[str, Any]]:
        cid = node.component_id
        prof = COMPONENT_PROFILES[cid]
        t0 = time.perf_counter()
        updates: Dict[str, Any] = {}
        preview = ""
        details: Dict[str, Any] = {}
        conf = 0.9

        if cid == "vision_analyzer":
            v = self.vision.analyze(request.image_b64, request.image_name)
            updates["vision_info"] = v
            preview = v.get("summary", "")
            details = v
            conf = 0.94 if not v.get("error") else 0.5

        elif cid == "audio_analyzer":
            a = self.audio.analyze(request.audio_b64, request.audio_name)
            updates["audio_info"] = a
            preview = a.get("summary", "")
            details = a
            conf = 0.94 if not a.get("error") else 0.5

        elif cid == "rag_retriever":
            docs = self.rag.retrieve(request.query, top_k=3)
            updates["rag_docs"] = docs
            if docs:
                preview = f"Retrieved {len(docs)} passages (top: {docs[0]['id']} @ {docs[0]['score']})"
                conf = min(0.98, 0.5 + 0.5 * docs[0]["score"])
            else:
                preview = "No high-similarity passages found in KB."
                conf = 0.45
            details = {"count": len(docs), "top_ids": [d["id"] for d in docs]}

        elif cid == "tool_sandbox":
            res = self.tools.execute(request.query)
            updates["tool_result"] = res
            preview = res.get("formatted", "")
            details = res
            conf = 0.99 if res.get("invoked") else 0.6

        elif cid in {"model_small", "model_medium", "model_large"}:
            ans, m_conf, meta = self.models.run_model(
                component_id=cid,
                query=request.query,
                profile=profile,
                rag_docs=rag_docs,
                tool_result=tool_result,
                vision_info=vision_info,
                audio_info=audio_info,
                llm_mode=request.llm_mode,
            )
            updates["draft_answer"] = ans
            updates["model_confidence"] = m_conf
            updates["model_id"] = cid
            preview = ans[:160] + ("..." if len(ans) > 160 else "")
            details = meta
            conf = m_conf

        elif cid == "verifier_critic":
            ver = self.models.run_verifier(
                query=request.query,
                draft_answer=draft_answer,
                profile=profile,
                rag_docs=rag_docs,
                tool_result=tool_result,
                source_model_id=source_model_id,
            )
            updates["verifier_result"] = ver
            preview = ver.get("summary", "")
            details = ver
            conf = ver.get("agreement_score", 0.8)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        modeled_ms = self._compute_component_latency(cid, wall_ms, do_sim=do_sim)
        cost_usd = prof.fixed_invocation_cost_usd + (prof.avg_tokens / 1000.0) * prof.cost_per_1k_tokens_usd

        record = NodeExecutionRecord(
            node_id=node.id,
            component_id=cid,
            component_name=prof.name,
            kind=prof.kind,
            latency_ms=round(modeled_ms, 2),
            cost_usd=round(cost_usd, 6),
            tokens_used=prof.avg_tokens,
            compute_flops_giga=prof.compute_flops_giga,
            confidence=round(conf, 3),
            output_preview=preview,
            details=details,
            was_escalation=was_escalation,
        )
        return record, updates

    @staticmethod
    def _next_escalation_model(current_model_id: str) -> str:
        if current_model_id == "model_small":
            return "model_medium"
        return "model_large"

    @staticmethod
    def _compute_component_latency(component_id: str, wall_ms: float, do_sim: bool) -> float:
        prof = COMPONENT_PROFILES[component_id]
        # Deterministic slight variance around calibrated latency profile
        target_ms = prof.base_latency_ms + min(prof.latency_jitter_ms, wall_ms * 0.25)
        if do_sim:
            # Sleep remaining calibrated duration (scaled to feel responsive while matching realistic tier profile)
            remaining_sec = max(0.0, (target_ms - wall_ms) / 1000.0)
            if remaining_sec > 0:
                time.sleep(min(remaining_sec, 1.8))
        return max(wall_ms, target_ms)

    @staticmethod
    def _compute_fixed_large_baseline_savings(
        total_latency_ms: float,
        total_cost_usd: float,
        total_flops_giga: float,
    ) -> Dict[str, Any]:
        # Fixed Large Pipeline: RAG + UltraReason-70B + Verifier Critic
        fixed_ids = ["complexity_estimator", "rag_retriever", "model_large", "verifier_critic"]
        fixed_lat = sum(COMPONENT_PROFILES[cid].base_latency_ms for cid in fixed_ids)
        fixed_cost = sum(
            COMPONENT_PROFILES[cid].fixed_invocation_cost_usd
            + (COMPONENT_PROFILES[cid].avg_tokens / 1000.0) * COMPONENT_PROFILES[cid].cost_per_1k_tokens_usd
            for cid in fixed_ids
        )
        fixed_flops = sum(COMPONENT_PROFILES[cid].compute_flops_giga for cid in fixed_ids)

        lat_saved = ((fixed_lat - total_latency_ms) / max(1e-6, fixed_lat)) * 100.0
        cost_saved = ((fixed_cost - total_cost_usd) / max(1e-9, fixed_cost)) * 100.0
        flops_saved = ((fixed_flops - total_flops_giga) / max(1e-6, fixed_flops)) * 100.0

        return {
            "fixed_large_latency_ms": round(fixed_lat, 1),
            "fixed_large_cost_usd": round(fixed_cost, 6),
            "fixed_large_flops_giga": round(fixed_flops, 2),
            "latency_savings_pct": round(lat_saved, 1),
            "cost_savings_pct": round(cost_saved, 1),
            "compute_savings_pct": round(flops_saved, 1),
        }

