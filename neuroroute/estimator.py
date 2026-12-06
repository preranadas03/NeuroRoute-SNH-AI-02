"""Multi-dimensional Complexity, Modality, Tool-Need, and Risk Estimator."""

import re
from typing import List, Tuple

from .config import DEFAULT_POLICY, RoutingPolicy
from .schemas import ComplexityProfile, InferenceRequest


class ComplexityEstimator:
    """Fast deterministic NLP + signal-based estimator (<10ms) for adaptive routing."""

    MATH_PATTERNS = [
        r"\b(calculate|compute|solve|evaluate|integrate|differentiate|derivative|integral|factor|simplify|sum of|product of|percentage|percent|ratio|mean|median|std|variance|convert)\b",
        r"[\d\)]\s*[\+\-\*/\^=]\s*[\d\(a-zA-Z]",
        r"\b(sin|cos|tan|log|ln|sqrt|exp)\s*\(",
        r"\b\d+(\.\d+)?\s*(km|m|cm|mm|mi|ft|kg|g|lb|c|f|k|usd|ms|sec|min|hr|gb|mb)\s+(to|in|into)\s+",
    ]

    KNOWLEDGE_PATTERNS = [
        r"\b(according to|policy|regulation|protocol|guideline|standard|architecture|specification|theorem|basel|gdpr|owasp|kubernetes|raft|flashattention|spectov|neuroroute|warfarin|eu ai act|cap theorem)\b",
        r"\b(explain|compare|summarize|cite|reference|what does|how does|architecture of|difference between|best practice)\b",
    ]

    HIGH_RISK_PATTERNS = [
        r"\b(dosage|medication|prescription|warfarin|ibuprofen|chest pain|emergency|diagnose|diagnosis|medical|clinical|triage|bleeding)\b",
        r"\b(ransomware|breach|exploit|vulnerability|zero-day|containment|production outage|failover|financial audit|compliance|legal|liability|gdpr|basel)\b",
        r"\b(verify|double check|high-stakes|critical|mission-critical|safety|security audit)\b",
    ]

    MULTI_STEP_CUES = [
        r"\b(step by step|multi-step|trade-off|tradeoff|design|architect|prove|derive|analyze|evaluate|synthesize|plan|strategy|root cause)\b",
        r"\b(and also|furthermore|in addition|as well as|first.*then|compare.*and)\b",
    ]

    EASY_PATTERNS = [
        r"^(hi|hello|hey|good morning|good evening|thanks|thank you|ok|okay|ping|test)[\s\!\.\?]*$",
        r"^(what is the capital of|who is|define|what does .* stand for|what is \d+\s*[\+\-\*/]\s*\d+)\b",
    ]

    DOMAIN_KEYWORDS = {
        "healthcare": ["medical", "clinical", "warfarin", "ibuprofen", "chest pain", "patient", "dosage", "triage", "bleeding", "ecg", "symptom"],
        "finance": ["basel", "cet1", "lcr", "sharpe", "compound interest", "portfolio", "investment", "banking", "audit", "financial", "risk-weighted"],
        "cybersecurity": ["ransomware", "zero-trust", "zero trust", "owasp", "bola", "ssrf", "breach", "forensic", "vulnerability", "encryption", "jwt", "mtls"],
        "distributed_systems": ["raft", "cap theorem", "kubernetes", "hpa", "slo", "sli", "circuit breaker", "quorum", "microservices", "latency", "p99"],
        "legal_compliance": ["gdpr", "eu ai act", "compliance", "regulation", "article 17", "liability", "legal", "privacy"],
        "ai_systems": ["neuroroute", "rag", "transformer", "flashattention", "inference", "routing", "llm", "model", "spectov", "confidence", "escalation"],
        "mathematics": ["solve", "equation", "derivative", "integral", "matrix", "probability", "variance", "mean", "median", "sqrt"],
    }

    def __init__(self, policy: RoutingPolicy = DEFAULT_POLICY) -> None:
        self.policy = policy

    def estimate(self, request: InferenceRequest) -> ComplexityProfile:
        """Analyze query text, attached modalities, and explicit budgets into a ComplexityProfile."""
        raw_query = (request.query or "").strip()
        q = raw_query.lower()
        words = re.findall(r"\b\w+\b", q)
        word_count = len(words)
        sentence_count = max(1, len([s for s in re.split(r"[.!?]+", raw_query) if s.strip()]))
        clause_markers = len(re.findall(r"[,;:\(\)]|\b(and|or|because|if|when|while|although|however|therefore)\b", q))

        signals: List[str] = []

        # 1. Modality signals
        needs_vision = bool(request.image_b64) or bool(
            re.search(r"\b(image|photo|picture|screenshot|diagram|chart|xray|x-ray|scan|visual|pixel|object in)\b", q)
        )
        needs_audio = bool(request.audio_b64) or bool(
            re.search(r"\b(audio|sound|voice|speech|recording|waveform|frequency|acoustic|wav|mp3|decibel)\b", q)
        )
        if request.image_b64:
            signals.append("Attached image payload -> Vision pipeline required")
        elif needs_vision:
            signals.append("Visual reference cues detected")
        if request.audio_b64:
            signals.append("Attached audio payload -> Spectral pipeline required")
        elif needs_audio:
            signals.append("Audio reference cues detected")

        # 2. Tool / symbolic math need
        math_hits = sum(1 for pat in self.MATH_PATTERNS if re.search(pat, q))
        tool_need = min(1.0, 0.35 * math_hits)
        if re.search(r"\d+\s*[\+\-\*/\^=]\s*\d+", q) or re.search(r"\b(solve|derivative|integral|mean|median|std)\b", q):
            tool_need = max(tool_need, 0.72)
        if tool_need >= self.policy.tool_trigger_threshold:
            signals.append(f"Symbolic/numeric computation detected (tool_need={tool_need:.2f})")

        # 3. Knowledge / RAG need
        knowledge_hits = sum(1 for pat in self.KNOWLEDGE_PATTERNS if re.search(pat, q))
        domain, domain_hits = self._detect_domain(q)
        knowledge_need = min(1.0, 0.25 * knowledge_hits + 0.22 * min(3, domain_hits))
        if word_count >= 12 and domain != "general":
            knowledge_need = max(knowledge_need, 0.55)
        if knowledge_need >= self.policy.rag_trigger_threshold:
            signals.append(f"Domain knowledge grounding beneficial ({domain}, need={knowledge_need:.2f})")

        # 4. Risk & verification sensitivity
        risk_hits = sum(1 for pat in self.HIGH_RISK_PATTERNS if re.search(pat, q))
        risk_score = min(1.0, 0.36 * risk_hits)
        if domain in {"healthcare", "cybersecurity", "finance", "legal_compliance"} and word_count >= 6:
            risk_score = max(risk_score, 0.62 if risk_hits >= 1 else 0.48)
        if risk_hits >= 2 or (domain in {"healthcare", "cybersecurity"} and risk_hits >= 1):
            risk_score = max(risk_score, 0.78)
        if risk_score >= self.policy.high_risk_threshold:
            signals.append(f"High-risk / compliance-critical query (risk={risk_score:.2f})")

        # 5. Reasoning depth
        step_hits = sum(1 for pat in self.MULTI_STEP_CUES if re.search(pat, q))
        length_factor = min(1.0, word_count / 45.0)
        structural_factor = min(1.0, (sentence_count - 1) * 0.2 + clause_markers * 0.08)
        reasoning_depth = min(1.0, 0.32 * length_factor + 0.28 * structural_factor + 0.26 * min(2, step_hits) + (0.15 if needs_vision or needs_audio else 0.0))

        # Check explicit easy shortcut
        is_explicit_easy = any(re.search(pat, q) for pat in self.EASY_PATTERNS) and word_count <= 10 and risk_score < 0.35
        if is_explicit_easy and not request.image_b64 and not request.audio_b64:
            reasoning_depth = min(reasoning_depth, 0.18)
            knowledge_need = min(knowledge_need, 0.22)
            signals.append("Simple direct-response pattern matched")

        # 6. Ambiguity score (vague short queries without specifics, or conflicting asks)
        ambiguity_score = 0.15
        if word_count <= 3 and not is_explicit_easy:
            ambiguity_score = 0.52
            signals.append("Very brief prompt increases ambiguity")
        elif "?" not in raw_query and word_count > 18:
            ambiguity_score = 0.34
        if re.search(r"\b(it|this|that|something|anything|stuff|things)\b", q) and word_count < 10:
            ambiguity_score = max(ambiguity_score, 0.48)

        # 7. Overall complexity score
        overall = (
            0.34 * reasoning_depth
            + 0.22 * knowledge_need
            + 0.16 * tool_need
            + 0.28 * risk_score
            + (0.12 if (request.image_b64 or request.audio_b64) else 0.0)
        )
        overall = round(max(0.05, min(0.99, overall)), 3)

        # 8. Tier & component decisions
        needs_rag = knowledge_need >= self.policy.rag_trigger_threshold
        needs_tool = tool_need >= self.policy.tool_trigger_threshold
        needs_verification = risk_score >= self.policy.high_risk_threshold or overall >= 0.72

        if risk_score >= self.policy.high_risk_threshold:
            tier_label = "high_risk"
        elif overall <= self.policy.easy_complexity_max and not needs_rag and not needs_vision and not needs_audio:
            tier_label = "easy"
        elif overall <= self.policy.moderate_complexity_max:
            tier_label = "moderate"
        else:
            tier_label = "complex"

        # 9. Dynamic budget & reasoning step allocation
        if tier_label == "easy":
            budget_ms = self.policy.low_budget_ms
            budget_usd = self.policy.low_budget_usd
            max_steps = 1
        elif tier_label == "moderate":
            budget_ms = self.policy.medium_budget_ms
            budget_usd = self.policy.medium_budget_usd
            max_steps = 3
        else:
            budget_ms = self.policy.high_budget_ms
            budget_usd = self.policy.high_budget_usd
            max_steps = 5

        if request.max_latency_ms is not None and request.max_latency_ms > 0:
            budget_ms = min(budget_ms, float(request.max_latency_ms))
            signals.append(f"Caller latency cap applied: {budget_ms:.0f}ms")
        if request.max_budget_usd is not None and request.max_budget_usd > 0:
            budget_usd = min(budget_usd, float(request.max_budget_usd))
            signals.append(f"Caller cost cap applied: ${budget_usd:.5f}")

        return ComplexityProfile(
            overall_score=overall,
            tier_label=tier_label,
            reasoning_depth=round(reasoning_depth, 3),
            knowledge_need=round(knowledge_need, 3),
            tool_need=round(tool_need, 3),
            risk_score=round(risk_score, 3),
            ambiguity_score=round(ambiguity_score, 3),
            needs_vision=needs_vision,
            needs_audio=needs_audio,
            needs_rag=needs_rag,
            needs_tool=needs_tool,
            needs_verification=needs_verification,
            detected_domain=domain,
            allocated_budget_ms=budget_ms,
            allocated_budget_usd=budget_usd,
            max_reasoning_steps=max_steps,
            signals=signals,
        )

    def _detect_domain(self, q_lower: str) -> Tuple[str, int]:
        best_domain = "general"
        best_hits = 0
        for domain, kws in self.DOMAIN_KEYWORDS.items():
            hits = sum(1 for kw in kws if kw in q_lower)
            if hits > best_hits:
                best_hits = hits
                best_domain = domain
        return best_domain, best_hits

