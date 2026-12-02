from __future__ import annotations

from typing import Any
from app.schemas import ComplexityAssessment, ConfidenceBreakdown, ConstraintPolicy


class ConfidenceEstimator:
    """Calibrated multi-signal confidence evaluator for escalation & termination."""

    def evaluate(
        self,
        assessment: ComplexityAssessment,
        constraints: ConstraintPolicy,
        component: str,
        model_confidence_hint: float,
        rag_citations: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        verifier_passed: bool,
        answer_text: str,
    ) -> ConfidenceBreakdown:
        notes: list[str] = []

        # 1. Self-consistency / Model prior calibrated by tier vs complexity mismatch
        tier_capacity = {
            "slm-nano-4b": 0.42,
            "mid-reasoner-32b": 0.76,
            "frontier-pro-70b": 0.98,
        }.get(component, 0.75)

        gap = max(0.0, assessment.overall_complexity - tier_capacity)
        self_consistency = max(0.35, min(0.98, model_confidence_hint - 0.55 * gap))
        if gap > 0.15:
            notes.append(f"Model capacity gap detected ({component} vs complexity {assessment.overall_complexity:.2f}).")

        # 2. Grounding score from RAG citations
        if assessment.knowledge_need >= 0.35:
            if rag_citations:
                top_rrf = float(rag_citations[0].get("rrf_score", 0.05))
                grounding_score = min(0.97, 0.74 + min(0.22, top_rrf * 2.2))
                notes.append(f"Grounded with {len(rag_citations)} hybrid RAG citation(s).")
            else:
                grounding_score = 0.52
                notes.append("Knowledge need flagged but no strong KB match found.")
        else:
            grounding_score = 0.90

        # 3. Deterministic Tool Agreement
        if assessment.detected_tools:
            if tool_outputs and all(t.get("verified") for t in tool_outputs):
                tool_agreement = 0.96
                notes.append("Deterministic tool outputs verified.")
            else:
                tool_agreement = 0.58
                notes.append("Tool invocation incomplete or unverified.")
        else:
            tool_agreement = 0.90

        # 4. Risk & Safety Compliance
        if assessment.risk_flags:
            if verifier_passed:
                risk_compliance = 0.93
                notes.append("High-risk query cleared Cross-Model Verifier.")
            else:
                risk_compliance = 0.62
                notes.append("High-risk query awaits Cross-Model Verification.")
        else:
            risk_compliance = 0.95

        # Penalize obviously truncated / draft markers
        draft_penalty = 0.14 if "[SLM Draft]" in answer_text else 0.0

        overall = (
            0.38 * self_consistency
            + 0.24 * grounding_score
            + 0.20 * tool_agreement
            + 0.18 * risk_compliance
            - draft_penalty
        )
        if verifier_passed:
            overall = min(0.98, overall + 0.05)

        overall = round(max(0.05, min(0.99, overall)), 4)

        # Calibrated threshold adjusts upward for high-risk queries
        calibrated_threshold = constraints.min_confidence
        if assessment.risk_score >= 0.50:
            calibrated_threshold = max(calibrated_threshold, 0.84)

        passed = overall >= calibrated_threshold

        return ConfidenceBreakdown(
            overall_score=overall,
            self_consistency=round(self_consistency, 4),
            grounding_score=round(grounding_score, 4),
            tool_agreement=round(tool_agreement, 4),
            risk_compliance=round(risk_compliance, 4),
            calibrated_threshold=round(calibrated_threshold, 4),
            passed=passed,
            notes=notes,
        )
