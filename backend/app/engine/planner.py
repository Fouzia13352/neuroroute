from __future__ import annotations

import math
from dataclasses import dataclass, field
from app.schemas import ComplexityAssessment, ConstraintPolicy, DAGEdge, DAGNode, ExecutionDAG


MODEL_CATALOG = {
    "slm-nano-4b": {
        "label": "SLM Nano 4B (Fast Edge)",
        "latency_ms": 115.0,
        "cost_usd": 0.00018,
        "carbon_mwh": 0.09,
        "token_budget": 512,
        "base_quality": 0.74,
    },
    "mid-reasoner-32b": {
        "label": "Mid Reasoner 32B (Balanced)",
        "latency_ms": 540.0,
        "cost_usd": 0.00145,
        "carbon_mwh": 0.45,
        "token_budget": 1536,
        "base_quality": 0.87,
    },
    "frontier-pro-70b": {
        "label": "Frontier Pro 70B+ (Deep Reasoner)",
        "latency_ms": 1480.0,
        "cost_usd": 0.00720,
        "carbon_mwh": 1.65,
        "token_budget": 4096,
        "base_quality": 0.95,
    },
}

COMPONENT_COSTS = {
    "semantic-cache": {"latency_ms": 1.2, "cost_usd": 0.00000, "carbon_mwh": 0.001},
    "safety-gate": {"latency_ms": 6.0, "cost_usd": 0.00001, "carbon_mwh": 0.003},
    "complexity-estimator": {"latency_ms": 4.5, "cost_usd": 0.00001, "carbon_mwh": 0.002},
    "hybrid-rag": {"latency_ms": 48.0, "cost_usd": 0.00006, "carbon_mwh": 0.025},
    "tool-engine": {"latency_ms": 14.0, "cost_usd": 0.00002, "carbon_mwh": 0.005},
    "vision-encoder": {"latency_ms": 165.0, "cost_usd": 0.00045, "carbon_mwh": 0.140},
    "audio-asr": {"latency_ms": 190.0, "cost_usd": 0.00040, "carbon_mwh": 0.130},
    "cross-verifier": {"latency_ms": 310.0, "cost_usd": 0.00095, "carbon_mwh": 0.280},
}


@dataclass
class OnlinePolicyOptimizer:
    """Contextual multi-armed bandit that adapts routing weights from live outcomes."""

    learning_rate: float = 0.08
    exploration_alpha: float = 0.18
    arm_weights: dict[str, list[float]] = field(
        default_factory=lambda: {
            "slm-nano-4b": [0.85, -0.75, -0.35, -0.15, -0.45, -0.80],
            "mid-reasoner-32b": [0.42, 0.45, 0.50, 0.30, 0.25, 0.20],
            "frontier-pro-70b": [-0.15, 0.95, 0.35, 0.20, 0.55, 0.95],
        }
    )
    arm_pulls: dict[str, int] = field(
        default_factory=lambda: {"slm-nano-4b": 12, "mid-reasoner-32b": 10, "frontier-pro-70b": 8}
    )
    update_history: list[dict] = field(default_factory=list)

    @staticmethod
    def _features(assessment: ComplexityAssessment) -> list[float]:
        return [
            1.0,
            assessment.reasoning_depth,
            assessment.knowledge_need,
            assessment.tool_need,
            assessment.modality_need,
            assessment.risk_score,
        ]

    def score_arms(self, assessment: ComplexityAssessment) -> dict[str, float]:
        x = self._features(assessment)
        total_pulls = max(1, sum(self.arm_pulls.values()))
        scores: dict[str, float] = {}
        for arm, weights in self.arm_weights.items():
            mean = sum(w * xi for w, xi in zip(weights, x))
            pulls = max(1, self.arm_pulls[arm])
            ucb = self.exploration_alpha * math.sqrt(math.log(total_pulls + 1.0) / pulls)
            scores[arm] = round(mean + ucb, 4)
        return scores

    def update(self, arm: str, assessment: ComplexityAssessment, reward: float, reason: str) -> None:
        if arm not in self.arm_weights:
            return
        x = self._features(assessment)
        weights = self.arm_weights[arm]
        pred = sum(w * xi for w, xi in zip(weights, x))
        err = max(-1.0, min(1.0, reward - pred))
        self.arm_weights[arm] = [round(w + self.learning_rate * err * xi, 5) for w, xi in zip(weights, x)]
        self.arm_pulls[arm] += 1
        self.update_history.append(
            {
                "arm": arm,
                "reward": round(reward, 4),
                "error": round(err, 4),
                "reason": reason,
                "pulls": self.arm_pulls[arm],
            }
        )
        if len(self.update_history) > 60:
            self.update_history.pop(0)

    def snapshot(self) -> dict:
        return {
            "pulls": dict(self.arm_pulls),
            "weights": {k: list(v) for k, v in self.arm_weights.items()},
            "recent_updates": list(self.update_history[-10:]),
        }


class DAGPlanner:
    """Compiles a constraint-aware, per-query Model/Tool Execution DAG."""

    def __init__(self, optimizer: OnlinePolicyOptimizer) -> None:
        self.optimizer = optimizer

    def plan(
        self,
        assessment: ComplexityAssessment,
        constraints: ConstraintPolicy,
    ) -> ExecutionDAG:
        nodes: list[DAGNode] = []
        edges: list[DAGEdge] = []
        ucb_scores = self.optimizer.score_arms(assessment)

        # Layer 0: Entry gates
        last_gate = "estimator"
        if constraints.allow_cache:
            nodes.append(
                DAGNode(
                    id="cache",
                    kind="cache",
                    label="Semantic Cache",
                    component="semantic-cache",
                    layer=0,
                    estimated_latency_ms=COMPONENT_COSTS["semantic-cache"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["semantic-cache"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["semantic-cache"]["carbon_mwh"],
                )
            )
        nodes.append(
            DAGNode(
                id="estimator",
                kind="estimator",
                label="Complexity & Risk Estimator",
                component="complexity-estimator",
                layer=0,
                estimated_latency_ms=COMPONENT_COSTS["complexity-estimator"]["latency_ms"],
                estimated_cost_usd=COMPONENT_COSTS["complexity-estimator"]["cost_usd"],
                estimated_carbon_mwh=COMPONENT_COSTS["complexity-estimator"]["carbon_mwh"],
                status="completed",
            )
        )
        if constraints.allow_cache:
            edges.append(DAGEdge(source="cache", target="estimator", label="cache miss"))

        if assessment.injection_risk >= 0.45 or assessment.risk_score >= 0.45:
            nodes.append(
                DAGNode(
                    id="safety",
                    kind="safety_gate",
                    label="Zero-Trust Safety Gate",
                    component="safety-gate",
                    layer=0,
                    estimated_latency_ms=COMPONENT_COSTS["safety-gate"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["safety-gate"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["safety-gate"]["carbon_mwh"],
                )
            )
            edges.append(DAGEdge(source="estimator", target="safety", label="risk check"))
            last_gate = "safety"

        # If prompt injection is critical, block downstream execution immediately
        if assessment.injection_risk >= 0.50:
            return ExecutionDAG(
                strategy="safety_gate_blocked",
                nodes=nodes,
                edges=edges,
                estimated_total_latency_ms=round(sum(n.estimated_latency_ms for n in nodes), 2),
                estimated_total_cost_usd=round(sum(n.estimated_cost_usd for n in nodes), 6),
                estimated_total_carbon_mwh=round(sum(n.estimated_carbon_mwh for n in nodes), 4),
                allocated_token_budget=0,
                sla_constrained=False,
                bandit_ucb_scores=ucb_scores,
            )

        # Layer 1: Grounding, Tools & Modality Preprocessors
        context_sources: list[str] = []
        if "vision" in assessment.detected_modalities:
            nodes.append(
                DAGNode(
                    id="vision",
                    kind="vision",
                    label="Vision OCR & Scene Encoder",
                    component="vision-encoder",
                    layer=1,
                    estimated_latency_ms=COMPONENT_COSTS["vision-encoder"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["vision-encoder"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["vision-encoder"]["carbon_mwh"],
                )
            )
            edges.append(DAGEdge(source=last_gate, target="vision", label="visual payload"))
            context_sources.append("vision")

        if "audio" in assessment.detected_modalities:
            nodes.append(
                DAGNode(
                    id="audio",
                    kind="audio",
                    label="Audio ASR & Diarizer",
                    component="audio-asr",
                    layer=1,
                    estimated_latency_ms=COMPONENT_COSTS["audio-asr"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["audio-asr"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["audio-asr"]["carbon_mwh"],
                )
            )
            edges.append(DAGEdge(source=last_gate, target="audio", label="audio stream"))
            context_sources.append("audio")

        needs_rag = assessment.knowledge_need >= 0.35 or assessment.risk_score >= 0.45
        if needs_rag:
            nodes.append(
                DAGNode(
                    id="rag",
                    kind="rag",
                    label="Hybrid BM25+Vector RAG",
                    component="hybrid-rag",
                    layer=1,
                    estimated_latency_ms=COMPONENT_COSTS["hybrid-rag"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["hybrid-rag"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["hybrid-rag"]["carbon_mwh"],
                )
            )
            edges.append(DAGEdge(source=last_gate, target="rag", label="grounding query"))
            context_sources.append("rag")

        if assessment.detected_tools:
            nodes.append(
                DAGNode(
                    id="tools",
                    kind="tool",
                    label=f"Tool Sandbox ({', '.join(assessment.detected_tools)})",
                    component="tool-engine",
                    layer=1,
                    estimated_latency_ms=COMPONENT_COSTS["tool-engine"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["tool-engine"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["tool-engine"]["carbon_mwh"],
                    metadata={"tools": assessment.detected_tools},
                )
            )
            edges.append(DAGEdge(source=last_gate, target="tools", label="tool dispatch"))
            context_sources.append("tools")

        # Layer 2: Model Selection via Tier + Bandit + Hard SLA Constraint
        chosen_model = max(ucb_scores, key=lambda k: ucb_scores[k])
        # Enforce domain safety & tier invariants while letting bandit break ties in middle zones
        if assessment.tier in ("trivial", "easy") and not needs_rag and not assessment.detected_tools:
            chosen_model = "slm-nano-4b"
        elif assessment.tier == "high_risk" or (assessment.tier == "complex" and assessment.reasoning_depth >= 0.65):
            chosen_model = "frontier-pro-70b"
        elif assessment.tier == "moderate" and chosen_model == "slm-nano-4b":
            chosen_model = "mid-reasoner-32b"

        needs_verifier = (
            constraints.force_verification
            or assessment.risk_score >= 0.48
            or assessment.tier == "high_risk"
        )

        # Hard SLA & Budget Constrained Pareto Downgrade
        sla_constrained = False
        overhead_latency = sum(n.estimated_latency_ms for n in nodes)
        overhead_cost = sum(n.estimated_cost_usd for n in nodes)
        overhead_carbon = sum(n.estimated_carbon_mwh for n in nodes)

        def fits_sla(model_name: str, with_verifier: bool) -> bool:
            m = MODEL_CATALOG[model_name]
            v_lat = COMPONENT_COSTS["cross-verifier"]["latency_ms"] if with_verifier else 0.0
            v_cost = COMPONENT_COSTS["cross-verifier"]["cost_usd"] if with_verifier else 0.0
            v_carb = COMPONENT_COSTS["cross-verifier"]["carbon_mwh"] if with_verifier else 0.0
            return (
                (overhead_latency + m["latency_ms"] + v_lat) <= constraints.max_latency_ms
                and (overhead_cost + m["cost_usd"] + v_cost) <= constraints.max_cost_usd
                and (overhead_carbon + m["carbon_mwh"] + v_carb) <= constraints.max_carbon_mwh
            )

        if constraints.strict_sla and not fits_sla(chosen_model, needs_verifier):
            sla_constrained = True
            fallback_order = ["frontier-pro-70b", "mid-reasoner-32b", "slm-nano-4b"]
            start_idx = fallback_order.index(chosen_model)
            resolved = False
            for candidate in fallback_order[start_idx:]:
                if fits_sla(candidate, needs_verifier):
                    chosen_model = candidate
                    resolved = True
                    break
            if not resolved and needs_verifier:
                # Try dropping verifier only if not forcing verification, else pick smallest model
                for candidate in fallback_order[start_idx:]:
                    if fits_sla(candidate, False):
                        chosen_model = candidate
                        needs_verifier = False
                        resolved = True
                        break
            if not resolved:
                chosen_model = "slm-nano-4b"
                needs_verifier = False

        model_spec = MODEL_CATALOG[chosen_model]
        nodes.append(
            DAGNode(
                id="primary_model",
                kind="model",
                label=model_spec["label"],
                component=chosen_model,
                layer=2,
                estimated_latency_ms=model_spec["latency_ms"],
                estimated_cost_usd=model_spec["cost_usd"],
                estimated_carbon_mwh=model_spec["carbon_mwh"],
                metadata={"token_budget": model_spec["token_budget"]},
            )
        )

        if context_sources:
            for src in context_sources:
                edges.append(DAGEdge(source=src, target="primary_model", label="context feed"))
        else:
            edges.append(DAGEdge(source=last_gate, target="primary_model", label="direct route"))

        # Layer 3: Cross-Model Verifier (upfront or conditional escalation edge)
        if needs_verifier:
            nodes.append(
                DAGNode(
                    id="verifier",
                    kind="verifier",
                    label="Cross-Model Critic Verifier",
                    component="cross-verifier",
                    layer=3,
                    estimated_latency_ms=COMPONENT_COSTS["cross-verifier"]["latency_ms"],
                    estimated_cost_usd=COMPONENT_COSTS["cross-verifier"]["cost_usd"],
                    estimated_carbon_mwh=COMPONENT_COSTS["cross-verifier"]["carbon_mwh"],
                )
            )
            edges.append(DAGEdge(source="primary_model", target="verifier", label="audit & verify"))

        # Determine human-readable strategy name
        if sla_constrained:
            strategy = "sla_constrained_fallback"
        elif assessment.tier == "high_risk" or (needs_verifier and chosen_model == "frontier-pro-70b"):
            strategy = "high_risk_consensus_dag"
        elif context_sources and ("vision" in context_sources or "audio" in context_sources):
            strategy = "multimodal_pipeline"
        elif "tools" in context_sources and chosen_model != "slm-nano-4b":
            strategy = "tool_verified_reasoner"
        elif "rag" in context_sources:
            strategy = "rag_augmented_mid"
        elif chosen_model == "slm-nano-4b":
            strategy = "fast_slm_direct"
        else:
            strategy = "adaptive_mid_reasoner"

        est_latency = round(sum(n.estimated_latency_ms for n in nodes), 2)
        est_cost = round(sum(n.estimated_cost_usd for n in nodes), 6)
        est_carbon = round(sum(n.estimated_carbon_mwh for n in nodes), 4)

        return ExecutionDAG(
            strategy=strategy,
            nodes=nodes,
            edges=edges,
            estimated_total_latency_ms=est_latency,
            estimated_total_cost_usd=est_cost,
            estimated_total_carbon_mwh=est_carbon,
            allocated_token_budget=model_spec["token_budget"],
            sla_constrained=sla_constrained,
            bandit_ucb_scores=ucb_scores,
        )
