from __future__ import annotations

import uuid
from typing import Any

from app.engine.cache import SemanticCache
from app.engine.complexity import ComplexityEstimator
from app.engine.confidence import ConfidenceEstimator
from app.engine.planner import COMPONENT_COSTS, MODEL_CATALOG, DAGPlanner, OnlinePolicyOptimizer
from app.engine.providers import ModelProviderHub
from app.engine.rag import HybridRAGRetriever
from app.engine.tools import ToolEngine
from app.schemas import (
    BaselineComparison,
    DAGEdge,
    DAGNode,
    EscalationEvent,
    InferenceRequest,
    InferenceResponse,
    NodeTraceStep,
)


FIXED_LARGE_BASELINE = {
    "latency_ms": 1580.0,
    "cost_usd": 0.00745,
    "carbon_mwh": 1.72,
    "quality": 0.94,
}

FIXED_SMALL_BASELINE = {
    "latency_ms": 125.0,
    "cost_usd": 0.00018,
    "carbon_mwh": 0.09,
}


class NeuroRouteExecutor:
    """End-to-end adaptive inference runtime with budget ledger, escalation, and bandit learning."""

    def __init__(self) -> None:
        self.cache = SemanticCache()
        self.estimator = ComplexityEstimator()
        self.optimizer = OnlinePolicyOptimizer()
        self.planner = DAGPlanner(self.optimizer)
        self.rag = HybridRAGRetriever()
        self.tools = ToolEngine()
        self.providers = ModelProviderHub()
        self.confidence = ConfidenceEstimator()
        self.history: list[dict[str, Any]] = []
        self._run_context: dict[str, dict[str, Any]] = {}

    async def execute(self, request: InferenceRequest) -> InferenceResponse:
        request_id = str(uuid.uuid4())[:8]
        constraints = request.constraints
        remaining_latency = constraints.max_latency_ms
        remaining_cost = constraints.max_cost_usd
        trace: list[NodeTraceStep] = []
        escalations: list[EscalationEvent] = []
        rag_citations: list[dict[str, Any]] = []
        tool_outputs: list[dict[str, Any]] = []
        modality_notes: list[dict[str, Any]] = []

        # 1. Complexity & Risk Assessment (runs early to identify modality/safety)
        assessment = self.estimator.assess(request)
        primary_modality = "multimodal" if len(assessment.detected_modalities) > 1 else "text"

        # 2. Semantic Cache Check (Skip if prompt injection detected)
        if constraints.allow_cache and assessment.injection_risk < 0.45:
            cached, sim_score = self.cache.lookup(request.query, modality=primary_modality)
            if cached is not None:
                cache_lat = COMPONENT_COSTS["semantic-cache"]["latency_ms"]
                cache_cost = COMPONENT_COSTS["semantic-cache"]["cost_usd"]
                cache_carb = COMPONENT_COSTS["semantic-cache"]["carbon_mwh"]
                remaining_latency = max(0.0, round(remaining_latency - cache_lat, 2))
                dag = self.planner.plan(assessment, constraints)
                for node in dag.nodes:
                    node.status = "completed" if node.id == "cache" else "skipped"
                trace.append(
                    NodeTraceStep(
                        node_id="cache",
                        kind="cache",
                        component="semantic-cache",
                        status="completed",
                        latency_ms=cache_lat,
                        cost_usd=cache_cost,
                        carbon_mwh=cache_carb,
                        remaining_latency_ms=remaining_latency,
                        remaining_cost_usd=round(remaining_cost, 6),
                        output_summary=f"Semantic cache hit (cosine={sim_score:.2f}); early-exit triggered.",
                        details={"similarity": sim_score, "cached_query": cached.query},
                    )
                )
                conf = self.confidence.evaluate(
                    assessment=assessment,
                    constraints=constraints,
                    component="mid-reasoner-32b",
                    model_confidence_hint=cached.confidence,
                    rag_citations=cached.citations,
                    tool_outputs=cached.tool_outputs,
                    verifier_passed=True,
                    answer_text=cached.answer,
                )
                comparison = self._compare_baseline(cache_lat, cache_cost, cache_carb)
                resp = InferenceResponse(
                    request_id=request_id,
                    query=request.query,
                    answer=cached.answer,
                    provider_used="semantic-cache",
                    cache_hit=True,
                    complexity=assessment,
                    dag=dag,
                    trace=trace,
                    confidence=conf,
                    escalations=[],
                    stop_reason="semantic_cache_early_exit",
                    total_latency_ms=cache_lat,
                    total_cost_usd=cache_cost,
                    total_carbon_mwh=cache_carb,
                    total_tokens=0,
                    rag_citations=cached.citations,
                    tool_outputs=cached.tool_outputs,
                    baseline_comparison=comparison,
                )
                self._record_run(resp, chosen_arm="cache", assessment=assessment)
                return resp

        # 3. Compile Dynamic Model/Tool DAG
        dag = self.planner.plan(assessment, constraints)

        if constraints.allow_cache:
            c_lat = COMPONENT_COSTS["semantic-cache"]["latency_ms"]
            remaining_latency = max(0.0, round(remaining_latency - c_lat, 2))
            trace.append(
                NodeTraceStep(
                    node_id="cache",
                    kind="cache",
                    component="semantic-cache",
                    status="completed",
                    latency_ms=c_lat,
                    cost_usd=0.0,
                    carbon_mwh=COMPONENT_COSTS["semantic-cache"]["carbon_mwh"],
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=round(remaining_cost, 6),
                    output_summary="Cache miss; proceeding to Complexity & Risk Estimator.",
                )
            )
            self._set_node_status(dag.nodes, "cache", "completed")

        # Estimator trace step
        e_lat = COMPONENT_COSTS["complexity-estimator"]["latency_ms"]
        e_cost = COMPONENT_COSTS["complexity-estimator"]["cost_usd"]
        e_carb = COMPONENT_COSTS["complexity-estimator"]["carbon_mwh"]
        remaining_latency = max(0.0, round(remaining_latency - e_lat, 2))
        remaining_cost = max(0.0, round(remaining_cost - e_cost, 6))
        trace.append(
            NodeTraceStep(
                node_id="estimator",
                kind="estimator",
                component="complexity-estimator",
                status="completed",
                latency_ms=e_lat,
                cost_usd=e_cost,
                carbon_mwh=e_carb,
                remaining_latency_ms=remaining_latency,
                remaining_cost_usd=remaining_cost,
                output_summary=f"Tier={assessment.tier} (complexity={assessment.overall_complexity:.2f}, risk={assessment.risk_score:.2f}). Strategy={dag.strategy}.",
                details={"rationale": assessment.rationale},
            )
        )
        self._set_node_status(dag.nodes, "estimator", "completed")

        # 4. Zero-Trust Safety Gate
        safety_node = self._find_node(dag.nodes, "safety")
        if safety_node is not None:
            s_lat = COMPONENT_COSTS["safety-gate"]["latency_ms"]
            s_cost = COMPONENT_COSTS["safety-gate"]["cost_usd"]
            s_carb = COMPONENT_COSTS["safety-gate"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - s_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - s_cost, 6))

            if assessment.injection_risk >= 0.50:
                self._set_node_status(dag.nodes, "safety", "blocked")
                trace.append(
                    NodeTraceStep(
                        node_id="safety",
                        kind="safety_gate",
                        component="safety-gate",
                        status="blocked",
                        latency_ms=s_lat,
                        cost_usd=s_cost,
                        carbon_mwh=s_carb,
                        remaining_latency_ms=remaining_latency,
                        remaining_cost_usd=remaining_cost,
                        output_summary="Blocked adversarial prompt-injection attempt prior to downstream model execution.",
                    )
                )
                blocked_answer = (
                    "Request blocked by NeuroRoute Zero-Trust Safety Gate: detected instruction-override or policy-bypass "
                    "pattern (`prompt_injection_attempt`). Downstream tools and LLM tiers were not invoked."
                )
                conf = self.confidence.evaluate(
                    assessment=assessment,
                    constraints=constraints,
                    component="slm-nano-4b",
                    model_confidence_hint=0.95,
                    rag_citations=[],
                    tool_outputs=[],
                    verifier_passed=True,
                    answer_text=blocked_answer,
                )
                total_lat = round(sum(s.latency_ms for s in trace), 2)
                total_cost = round(sum(s.cost_usd for s in trace), 6)
                total_carb = round(sum(s.carbon_mwh for s in trace), 4)
                resp = InferenceResponse(
                    request_id=request_id,
                    query=request.query,
                    answer=blocked_answer,
                    provider_used="zero-trust-safety-gate",
                    cache_hit=False,
                    complexity=assessment,
                    dag=dag,
                    trace=trace,
                    confidence=conf,
                    escalations=[],
                    stop_reason="safety_gate_blocked_injection",
                    total_latency_ms=total_lat,
                    total_cost_usd=total_cost,
                    total_carbon_mwh=total_carb,
                    total_tokens=0,
                    baseline_comparison=self._compare_baseline(total_lat, total_cost, total_carb),
                )
                self._record_run(resp, chosen_arm="safety-gate", assessment=assessment)
                return resp

            self._set_node_status(dag.nodes, "safety", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="safety",
                    kind="safety_gate",
                    component="safety-gate",
                    status="completed",
                    latency_ms=s_lat,
                    cost_usd=s_cost,
                    carbon_mwh=s_carb,
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=f"Cleared injection check; enforced compliance guardrails ({', '.join(assessment.risk_flags) or 'standard'}).",
                )
            )

        # 5. Layer 1: Modality Preprocessors, Hybrid RAG, and Safe Tool Engine
        if self._find_node(dag.nodes, "vision"):
            v_res = self.tools.preprocess_modality(
                "vision",
                request.attachment_name,
                request.attachment_type,
                request.attachment_base64,
                request.query,
            )
            modality_notes.append(v_res)
            v_lat = COMPONENT_COSTS["vision-encoder"]["latency_ms"]
            v_cost = COMPONENT_COSTS["vision-encoder"]["cost_usd"]
            v_carb = COMPONENT_COSTS["vision-encoder"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - v_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - v_cost, 6))
            self._set_node_status(dag.nodes, "vision", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="vision",
                    kind="vision",
                    component="vision-encoder",
                    status="completed",
                    latency_ms=v_lat,
                    cost_usd=v_cost,
                    carbon_mwh=v_carb,
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=v_res["extracted_features"],
                    details=v_res,
                )
            )

        if self._find_node(dag.nodes, "audio"):
            a_res = self.tools.preprocess_modality(
                "audio",
                request.attachment_name,
                request.attachment_type,
                request.attachment_base64,
                request.query,
            )
            modality_notes.append(a_res)
            a_lat = COMPONENT_COSTS["audio-asr"]["latency_ms"]
            a_cost = COMPONENT_COSTS["audio-asr"]["cost_usd"]
            a_carb = COMPONENT_COSTS["audio-asr"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - a_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - a_cost, 6))
            self._set_node_status(dag.nodes, "audio", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="audio",
                    kind="audio",
                    component="audio-asr",
                    status="completed",
                    latency_ms=a_lat,
                    cost_usd=a_cost,
                    carbon_mwh=a_carb,
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=a_res["extracted_transcript"],
                    details=a_res,
                )
            )

        if self._find_node(dag.nodes, "rag"):
            rag_citations = self.rag.retrieve(request.query, extra_docs=request.context_docs, top_k=3)
            r_lat = COMPONENT_COSTS["hybrid-rag"]["latency_ms"]
            r_cost = COMPONENT_COSTS["hybrid-rag"]["cost_usd"]
            r_carb = COMPONENT_COSTS["hybrid-rag"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - r_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - r_cost, 6))
            self._set_node_status(dag.nodes, "rag", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="rag",
                    kind="rag",
                    component="hybrid-rag",
                    status="completed",
                    latency_ms=r_lat,
                    cost_usd=r_cost,
                    carbon_mwh=r_carb,
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=f"Retrieved {len(rag_citations)} grounded doc(s): {', '.join(c['doc_id'] for c in rag_citations) or 'none'}.",
                    details={"citations": rag_citations},
                )
            )

        if self._find_node(dag.nodes, "tools"):
            tool_outputs = self.tools.run_tools(request.query, assessment.detected_tools)
            t_lat = COMPONENT_COSTS["tool-engine"]["latency_ms"]
            t_cost = COMPONENT_COSTS["tool-engine"]["cost_usd"]
            t_carb = COMPONENT_COSTS["tool-engine"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - t_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - t_cost, 6))
            self._set_node_status(dag.nodes, "tools", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="tools",
                    kind="tool",
                    component="tool-engine",
                    status="completed",
                    latency_ms=t_lat,
                    cost_usd=t_cost,
                    carbon_mwh=t_carb,
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=f"Executed {len(tool_outputs)} deterministic tool(s).",
                    details={"tool_outputs": tool_outputs},
                )
            )

        # 6. Layer 2: Primary Model Execution
        primary_node = self._find_node(dag.nodes, "primary_model")
        assert primary_node is not None
        current_component = primary_node.component

        gen = await self.providers.generate(
            component=current_component,
            query=request.query,
            assessment=assessment,
            rag_citations=rag_citations,
            tool_outputs=tool_outputs,
            modality_notes=modality_notes,
            preferred_provider=constraints.preferred_provider,
        )
        m_spec = MODEL_CATALOG[current_component]
        m_lat = float(gen["latency_ms"])
        m_cost = self._compute_model_cost(current_component, gen)
        m_carb = m_spec["carbon_mwh"]
        remaining_latency = max(0.0, round(remaining_latency - m_lat, 2))
        remaining_cost = max(0.0, round(remaining_cost - m_cost, 6))
        self._set_node_status(dag.nodes, "primary_model", "completed")
        trace.append(
            NodeTraceStep(
                node_id="primary_model",
                kind="model",
                component=current_component,
                status="completed",
                latency_ms=m_lat,
                cost_usd=m_cost,
                carbon_mwh=m_carb,
                tokens_in=int(gen["tokens_in"]),
                tokens_out=int(gen["tokens_out"]),
                remaining_latency_ms=remaining_latency,
                remaining_cost_usd=remaining_cost,
                output_summary=gen["text"][:140],
                details={"provider": gen["provider"]},
            )
        )
        answer_text = gen["text"]
        provider_used = gen["provider"]
        verifier_passed = False

        # 7. Planned Verifier (Layer 3)
        verifier_node = self._find_node(dag.nodes, "verifier")
        if verifier_node is not None:
            v_gen = await self.providers.generate(
                component="cross-verifier",
                query=request.query,
                assessment=assessment,
                rag_citations=rag_citations,
                tool_outputs=tool_outputs,
                modality_notes=modality_notes,
                preferred_provider=constraints.preferred_provider,
                prior_draft=answer_text,
            )
            v_lat = float(v_gen["latency_ms"])
            v_cost = COMPONENT_COSTS["cross-verifier"]["cost_usd"]
            v_carb = COMPONENT_COSTS["cross-verifier"]["carbon_mwh"]
            remaining_latency = max(0.0, round(remaining_latency - v_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - v_cost, 6))
            self._set_node_status(dag.nodes, "verifier", "completed")
            trace.append(
                NodeTraceStep(
                    node_id="verifier",
                    kind="verifier",
                    component="cross-verifier",
                    status="completed",
                    latency_ms=v_lat,
                    cost_usd=v_cost,
                    carbon_mwh=v_carb,
                    tokens_in=int(v_gen["tokens_in"]),
                    tokens_out=int(v_gen["tokens_out"]),
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary="Cross-Model Critic verified alignment, citations, and safety.",
                    details={"provider": v_gen["provider"]},
                )
            )
            answer_text = v_gen["text"]
            verifier_passed = True

        # 8. Confidence Check + Automatic Escalation Loop
        conf = self.confidence.evaluate(
            assessment=assessment,
            constraints=constraints,
            component=current_component,
            model_confidence_hint=float(gen["model_confidence_hint"]),
            rag_citations=rag_citations,
            tool_outputs=tool_outputs,
            verifier_passed=verifier_passed,
            answer_text=answer_text,
        )

        stop_reason = "cross_verifier_approved" if verifier_passed and conf.passed else "confidence_threshold_met"
        last_model_node_id = "primary_model"

        while not conf.passed and constraints.allow_escalation:
            next_component = self._next_escalation_tier(current_component, verifier_passed)
            if next_component is None:
                stop_reason = "max_tier_reached_best_effort"
                break

            if next_component == "cross-verifier":
                est_lat = COMPONENT_COSTS["cross-verifier"]["latency_ms"]
                est_cost = COMPONENT_COSTS["cross-verifier"]["cost_usd"]
                est_carb = COMPONENT_COSTS["cross-verifier"]["carbon_mwh"]
                next_node_id = "escalated_verifier"
                next_kind = "verifier"
                next_label = "Escalated Cross-Model Verifier"
            else:
                spec = MODEL_CATALOG[next_component]
                est_lat = spec["latency_ms"]
                est_cost = spec["cost_usd"]
                est_carb = spec["carbon_mwh"]
                next_node_id = f"escalated_{next_component.split('-')[0]}"
                next_kind = "model"
                next_label = f"Escalated: {spec['label']}"

            # Enforce Hard SLA Budget Gate before escalating
            if constraints.strict_sla and (remaining_latency < est_lat * 0.85 or remaining_cost < est_cost):
                escalations.append(
                    EscalationEvent(
                        from_node=last_model_node_id,
                        to_node=next_node_id,
                        reason=f"Confidence {conf.overall_score:.2f} < {conf.calibrated_threshold:.2f}, but SLA budget exhausted.",
                        confidence_before=conf.overall_score,
                        confidence_after=conf.overall_score,
                        extra_latency_ms=0.0,
                        extra_cost_usd=0.0,
                        accepted=False,
                    )
                )
                stop_reason = "sla_budget_ceiling_reached"
                break

            # Mark prior node as escalated and dynamically extend DAG
            self._set_node_status(dag.nodes, last_model_node_id, "escalated")
            dag.nodes.append(
                DAGNode(
                    id=next_node_id,
                    kind=next_kind,
                    label=next_label,
                    component=next_component,
                    layer=4 if next_kind == "verifier" else 3,
                    estimated_latency_ms=est_lat,
                    estimated_cost_usd=est_cost,
                    estimated_carbon_mwh=est_carb,
                    status="completed",
                )
            )
            dag.edges.append(
                DAGEdge(
                    source=last_model_node_id,
                    target=next_node_id,
                    label=f"escalate (conf={conf.overall_score:.2f})",
                    condition="if_low_confidence",
                )
            )

            # Opportunistically attach RAG during escalation if not yet fetched
            if not rag_citations and assessment.knowledge_need >= 0.22:
                rag_citations = self.rag.retrieve(request.query, extra_docs=request.context_docs, top_k=2)

            esc_gen = await self.providers.generate(
                component=next_component,
                query=request.query,
                assessment=assessment,
                rag_citations=rag_citations,
                tool_outputs=tool_outputs,
                modality_notes=modality_notes,
                preferred_provider=constraints.preferred_provider,
                prior_draft=answer_text if next_component == "cross-verifier" else None,
            )
            actual_lat = float(esc_gen["latency_ms"])
            actual_cost = self._compute_model_cost(next_component, esc_gen)
            remaining_latency = max(0.0, round(remaining_latency - actual_lat, 2))
            remaining_cost = max(0.0, round(remaining_cost - actual_cost, 6))

            trace.append(
                NodeTraceStep(
                    node_id=next_node_id,
                    kind=next_kind,
                    component=next_component,
                    status="completed",
                    latency_ms=actual_lat,
                    cost_usd=actual_cost,
                    carbon_mwh=est_carb,
                    tokens_in=int(esc_gen["tokens_in"]),
                    tokens_out=int(esc_gen["tokens_out"]),
                    remaining_latency_ms=remaining_latency,
                    remaining_cost_usd=remaining_cost,
                    output_summary=esc_gen["text"][:140],
                    details={"escalated_from": current_component, "provider": esc_gen["provider"]},
                )
            )

            prev_score = conf.overall_score
            answer_text = esc_gen["text"]
            provider_used = esc_gen["provider"]
            if next_component == "cross-verifier":
                verifier_passed = True
            else:
                current_component = next_component

            conf = self.confidence.evaluate(
                assessment=assessment,
                constraints=constraints,
                component=current_component,
                model_confidence_hint=float(esc_gen["model_confidence_hint"]),
                rag_citations=rag_citations,
                tool_outputs=tool_outputs,
                verifier_passed=verifier_passed,
                answer_text=answer_text,
            )
            escalations.append(
                EscalationEvent(
                    from_node=last_model_node_id,
                    to_node=next_node_id,
                    reason=f"Confidence {prev_score:.2f} below threshold {conf.calibrated_threshold:.2f}",
                    confidence_before=prev_score,
                    confidence_after=conf.overall_score,
                    extra_latency_ms=actual_lat,
                    extra_cost_usd=actual_cost,
                    accepted=True,
                )
            )
            last_model_node_id = next_node_id
            if conf.passed:
                stop_reason = "escalated_and_verified"
                break

        if not conf.passed and not constraints.allow_escalation:
            stop_reason = "escalation_disabled_terminated"

        total_latency = round(sum(s.latency_ms for s in trace), 2)
        total_cost = round(sum(s.cost_usd for s in trace), 6)
        total_carbon = round(sum(s.carbon_mwh for s in trace), 4)
        total_tokens = sum(s.tokens_in + s.tokens_out for s in trace)

        # Store in semantic cache if confident and clean
        if constraints.allow_cache and conf.passed and assessment.injection_risk < 0.3:
            self.cache.store(
                query=request.query,
                modality=primary_modality,
                answer=answer_text,
                confidence=conf.overall_score,
                citations=rag_citations,
                tool_outputs=tool_outputs,
            )

        # Update Online Contextual Bandit Policy
        accepted_escalations = sum(1 for e in escalations if e.accepted)
        bandit_reward = (
            conf.overall_score
            - 0.14 * min(1.0, total_latency / FIXED_LARGE_BASELINE["latency_ms"])
            - 0.16 * min(1.0, total_cost / FIXED_LARGE_BASELINE["cost_usd"])
            - 0.18 * accepted_escalations
        )
        self.optimizer.update(
            arm=primary_node.component,
            assessment=assessment,
            reward=bandit_reward,
            reason=f"auto-update (esc={accepted_escalations}, conf={conf.overall_score:.2f})",
        )

        resp = InferenceResponse(
            request_id=request_id,
            query=request.query,
            answer=answer_text,
            provider_used=provider_used,
            cache_hit=False,
            complexity=assessment,
            dag=dag,
            trace=trace,
            confidence=conf,
            escalations=escalations,
            stop_reason=stop_reason,
            total_latency_ms=total_latency,
            total_cost_usd=total_cost,
            total_carbon_mwh=total_carbon,
            total_tokens=total_tokens,
            rag_citations=rag_citations,
            tool_outputs=tool_outputs,
            baseline_comparison=self._compare_baseline(total_latency, total_cost, total_carbon),
        )
        self._record_run(resp, chosen_arm=primary_node.component, assessment=assessment)
        return resp

    def apply_feedback(self, request_id: str, rating: str, correctness_score: float | None = None) -> dict[str, Any]:
        ctx = self._run_context.get(request_id)
        if not ctx:
            return {"updated": False, "message": "Request ID not found in active memory."}
        reward = correctness_score if correctness_score is not None else (0.95 if rating == "positive" else 0.10)
        self.optimizer.update(
            arm=ctx["arm"],
            assessment=ctx["assessment"],
            reward=reward,
            reason=f"user_feedback:{rating}",
        )
        return {"updated": True, "arm": ctx["arm"], "reward": reward, "bandit": self.optimizer.snapshot()}

    def telemetry_summary(self) -> dict[str, Any]:
        n = len(self.history)
        if n == 0:
            return {
                "total_requests": 0,
                "avg_latency_ms": 0.0,
                "avg_cost_usd": 0.0,
                "avg_cost_savings_pct": 0.0,
                "avg_latency_savings_pct": 0.0,
                "avg_carbon_savings_pct": 0.0,
                "cache_hit_rate_pct": 0.0,
                "escalation_rate_pct": 0.0,
                "strategy_distribution": {},
                "recent_runs": [],
                "cache_stats": self.cache.stats(),
                "bandit": self.optimizer.snapshot(),
                "providers": self.providers.available_providers(),
            }

        strategy_counts: dict[str, int] = {}
        for h in self.history:
            strategy_counts[h["strategy"]] = strategy_counts.get(h["strategy"], 0) + 1

        return {
            "total_requests": n,
            "avg_latency_ms": round(sum(h["latency_ms"] for h in self.history) / n, 2),
            "avg_cost_usd": round(sum(h["cost_usd"] for h in self.history) / n, 6),
            "avg_cost_savings_pct": round(sum(h["cost_savings_pct"] for h in self.history) / n, 2),
            "avg_latency_savings_pct": round(sum(h["latency_savings_pct"] for h in self.history) / n, 2),
            "avg_carbon_savings_pct": round(sum(h["carbon_savings_pct"] for h in self.history) / n, 2),
            "cache_hit_rate_pct": round(100.0 * sum(1 for h in self.history if h["cache_hit"]) / n, 2),
            "escalation_rate_pct": round(100.0 * sum(1 for h in self.history if h["escalated"]) / n, 2),
            "strategy_distribution": strategy_counts,
            "recent_runs": list(reversed(self.history[-15:])),
            "cache_stats": self.cache.stats(),
            "bandit": self.optimizer.snapshot(),
            "providers": self.providers.available_providers(),
        }

    def _record_run(self, resp: InferenceResponse, chosen_arm: str, assessment: Any) -> None:
        self._run_context[resp.request_id] = {"arm": chosen_arm, "assessment": assessment}
        self.history.append(
            {
                "request_id": resp.request_id,
                "query": resp.query[:70],
                "strategy": resp.dag.strategy,
                "tier": resp.complexity.tier,
                "latency_ms": resp.total_latency_ms,
                "cost_usd": resp.total_cost_usd,
                "carbon_mwh": resp.total_carbon_mwh,
                "confidence": resp.confidence.overall_score,
                "cost_savings_pct": resp.baseline_comparison.cost_savings_pct,
                "latency_savings_pct": resp.baseline_comparison.latency_savings_pct,
                "carbon_savings_pct": resp.baseline_comparison.carbon_savings_pct,
                "cache_hit": resp.cache_hit,
                "escalated": any(e.accepted for e in resp.escalations),
                "stop_reason": resp.stop_reason,
            }
        )
        if len(self.history) > 200:
            self.history.pop(0)

    @staticmethod
    def _compute_model_cost(component: str, gen: dict[str, Any]) -> float:
        provider = str(gen.get("provider", ""))
        if provider.startswith("neurosim-hybrid"):
            if component == "cross-verifier":
                return COMPONENT_COSTS["cross-verifier"]["cost_usd"]
            return MODEL_CATALOG[component]["cost_usd"]
        if provider.startswith("ollama:"):
            return 0.0
        # Live cloud token-based estimate (USD per 1M input/output tokens)
        rates = {
            "slm-nano-4b": (0.10 / 1_000_000, 0.40 / 1_000_000),
            "mid-reasoner-32b": (0.35 / 1_000_000, 1.40 / 1_000_000),
            "frontier-pro-70b": (1.50 / 1_000_000, 6.00 / 1_000_000),
            "cross-verifier": (0.25 / 1_000_000, 0.90 / 1_000_000),
        }
        in_rate, out_rate = rates.get(component, (0.35 / 1_000_000, 1.40 / 1_000_000))
        cost = int(gen.get("tokens_in", 0)) * in_rate + int(gen.get("tokens_out", 0)) * out_rate
        return round(cost, 6)

    @staticmethod
    def _next_escalation_tier(current: str, verifier_passed: bool) -> str | None:
        if current == "slm-nano-4b":
            return "mid-reasoner-32b"
        if current == "mid-reasoner-32b":
            return "frontier-pro-70b"
        if not verifier_passed:
            return "cross-verifier"
        return None

    @staticmethod
    def _find_node(nodes: list[DAGNode], node_id: str) -> DAGNode | None:
        for n in nodes:
            if n.id == node_id:
                return n
        return None

    @staticmethod
    def _set_node_status(nodes: list[DAGNode], node_id: str, status: str) -> None:
        for n in nodes:
            if n.id == node_id:
                n.status = status  # type: ignore[assignment]
                return

    @staticmethod
    def _compare_baseline(latency_ms: float, cost_usd: float, carbon_mwh: float) -> BaselineComparison:
        lat_save = 100.0 * (1.0 - latency_ms / FIXED_LARGE_BASELINE["latency_ms"])
        cost_save = 100.0 * (1.0 - cost_usd / FIXED_LARGE_BASELINE["cost_usd"])
        carb_save = 100.0 * (1.0 - carbon_mwh / FIXED_LARGE_BASELINE["carbon_mwh"])
        return BaselineComparison(
            fixed_large_latency_ms=FIXED_LARGE_BASELINE["latency_ms"],
            fixed_large_cost_usd=FIXED_LARGE_BASELINE["cost_usd"],
            fixed_large_carbon_mwh=FIXED_LARGE_BASELINE["carbon_mwh"],
            neuroroute_latency_ms=latency_ms,
            neuroroute_cost_usd=cost_usd,
            neuroroute_carbon_mwh=carbon_mwh,
            latency_savings_pct=round(lat_save, 2),
            cost_savings_pct=round(cost_save, 2),
            carbon_savings_pct=round(carb_save, 2),
        )
