"""Multi-signal Confidence Estimator & Escalation/Termination Gate."""

from typing import Any, Dict, List, Optional

from .config import DEFAULT_POLICY, RoutingPolicy
from .schemas import ComplexityProfile, ConfidenceAssessment


class ConfidenceGate:
    """Computes calibrated confidence and decides whether to terminate or escalate."""

    def __init__(self, policy: RoutingPolicy = DEFAULT_POLICY) -> None:
        self.policy = policy

    def evaluate(
        self,
        profile: ComplexityProfile,
        model_confidence: float,
        rag_docs: List[Dict[str, Any]],
        tool_result: Dict[str, Any],
        verifier_result: Optional[Dict[str, Any]],
        current_model_id: str,
        escalation_count: int,
        elapsed_ms: float,
        spent_usd: float,
        allow_escalation: bool = True,
    ) -> ConfidenceAssessment:
        # 1. Grounding signal
        if profile.needs_rag:
            if rag_docs:
                rag_signal = min(1.0, 0.55 + 0.55 * rag_docs[0]["score"])
            else:
                rag_signal = 0.45
        else:
            rag_signal = 0.92

        # 2. Tool consistency signal
        if profile.needs_tool:
            tool_signal = 0.97 if tool_result.get("invoked") else 0.42
        else:
            tool_signal = 0.90

        # 3. Verifier signal
        if verifier_result is not None:
            ver_signal = float(verifier_result.get("agreement_score", 0.75))
            verifier_passed = bool(verifier_result.get("verified", True))
        else:
            ver_signal = 0.84 if profile.risk_score < self.policy.high_risk_threshold else 0.55
            verifier_passed = True

        # 4. Ambiguity penalty
        ambiguity_penalty = 0.14 * profile.ambiguity_score

        # Weighted calibration
        calibrated = (
            0.44 * model_confidence
            + 0.22 * rag_signal
            + 0.16 * tool_signal
            + 0.18 * ver_signal
            - ambiguity_penalty
        )
        calibrated = round(max(0.05, min(0.99, calibrated)), 3)

        threshold = (
            self.policy.high_risk_confidence_threshold
            if profile.risk_score >= self.policy.high_risk_threshold
            else self.policy.base_confidence_threshold
        )

        signals = {
            "model_self_confidence": round(model_confidence, 3),
            "rag_grounding": round(rag_signal, 3),
            "tool_consistency": round(tool_signal, 3),
            "verifier_agreement": round(ver_signal, 3),
            "ambiguity_penalty": round(ambiguity_penalty, 3),
        }

        passed = calibrated >= threshold and verifier_passed

        if passed:
            return ConfidenceAssessment(
                score=calibrated,
                threshold=threshold,
                passed=True,
                decision="terminate",
                escalation_reason="",
                signals=signals,
            )

        # Check escalation eligibility & budgets
        if not allow_escalation:
            return ConfidenceAssessment(
                score=calibrated,
                threshold=threshold,
                passed=False,
                decision="budget_stop",
                escalation_reason="Fixed baseline mode disables dynamic escalation.",
                signals=signals,
            )

        if escalation_count >= self.policy.max_escalations:
            return ConfidenceAssessment(
                score=calibrated,
                threshold=threshold,
                passed=False,
                decision="budget_stop",
                escalation_reason=f"Reached max escalation depth ({self.policy.max_escalations}).",
                signals=signals,
            )

        if current_model_id == "model_large" and verifier_result is not None:
            return ConfidenceAssessment(
                score=calibrated,
                threshold=threshold,
                passed=False,
                decision="budget_stop",
                escalation_reason="Already at highest reasoning & verification tier.",
                signals=signals,
            )

        # Only block escalation on budget if caller explicitly passed tighter caps OR we're far over budget
        budget_exhausted = (
            elapsed_ms >= profile.allocated_budget_ms * 1.45
            and spent_usd >= profile.allocated_budget_usd * 1.45
        )
        if budget_exhausted:
            return ConfidenceAssessment(
                score=calibrated,
                threshold=threshold,
                passed=False,
                decision="budget_stop",
                escalation_reason="Computational latency/cost budget ceiling reached.",
                signals=signals,
            )

        reason_parts: List[str] = []
        if calibrated < threshold:
            reason_parts.append(f"calibrated confidence {calibrated:.2f} < threshold {threshold:.2f}")
        if not verifier_passed:
            reason_parts.append("verifier critic flagged gaps")
        return ConfidenceAssessment(
            score=calibrated,
            threshold=threshold,
            passed=False,
            decision="escalate",
            escalation_reason="Automatic escalation triggered: " + "; ".join(reason_parts),
            signals=signals,
        )

