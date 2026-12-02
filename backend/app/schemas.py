from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


ModalityType = Literal["auto", "text", "vision", "audio", "multimodal"]
ProviderChoice = Literal["auto", "simulator", "gemini", "openai", "groq", "ollama"]
ComplexityTier = Literal["trivial", "easy", "moderate", "complex", "high_risk"]
NodeKind = Literal[
    "cache",
    "safety_gate",
    "estimator",
    "rag",
    "tool",
    "vision",
    "audio",
    "model",
    "verifier",
    "synthesizer",
]
NodeStatus = Literal["planned", "running", "completed", "skipped", "escalated", "blocked"]


class ConstraintPolicy(BaseModel):
    max_latency_ms: float = Field(default=3000.0, ge=50.0, le=30000.0)
    max_cost_usd: float = Field(default=0.025, ge=0.0001, le=1.0)
    min_confidence: float = Field(default=0.78, ge=0.3, le=0.99)
    max_carbon_mwh: float = Field(default=3.0, ge=0.05, le=50.0)
    strict_sla: bool = True
    allow_cache: bool = True
    allow_escalation: bool = True
    force_verification: bool = False
    preferred_provider: ProviderChoice = "auto"


class InferenceRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000)
    modality: ModalityType = "auto"
    attachment_name: Optional[str] = None
    attachment_type: Optional[str] = None
    attachment_base64: Optional[str] = None
    constraints: ConstraintPolicy = Field(default_factory=ConstraintPolicy)
    context_docs: list[str] = Field(default_factory=list)


class ComplexityAssessment(BaseModel):
    reasoning_depth: float
    knowledge_need: float
    tool_need: float
    modality_need: float
    risk_score: float
    injection_risk: float
    overall_complexity: float
    tier: ComplexityTier
    detected_modalities: list[str]
    detected_tools: list[str]
    risk_flags: list[str]
    rationale: list[str]


class DAGNode(BaseModel):
    id: str
    kind: NodeKind
    label: str
    component: str
    layer: int
    estimated_latency_ms: float
    estimated_cost_usd: float
    estimated_carbon_mwh: float
    status: NodeStatus = "planned"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DAGEdge(BaseModel):
    source: str
    target: str
    label: str = "flow"
    condition: str = "always"


class ExecutionDAG(BaseModel):
    strategy: str
    nodes: list[DAGNode]
    edges: list[DAGEdge]
    estimated_total_latency_ms: float
    estimated_total_cost_usd: float
    estimated_total_carbon_mwh: float
    allocated_token_budget: int
    sla_constrained: bool = False
    bandit_ucb_scores: dict[str, float] = Field(default_factory=dict)


class NodeTraceStep(BaseModel):
    node_id: str
    kind: NodeKind
    component: str
    status: NodeStatus
    latency_ms: float
    cost_usd: float
    carbon_mwh: float
    tokens_in: int = 0
    tokens_out: int = 0
    remaining_latency_ms: float
    remaining_cost_usd: float
    output_summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    overall_score: float
    self_consistency: float
    grounding_score: float
    tool_agreement: float
    risk_compliance: float
    calibrated_threshold: float
    passed: bool
    notes: list[str]


class EscalationEvent(BaseModel):
    from_node: str
    to_node: str
    reason: str
    confidence_before: float
    confidence_after: float
    extra_latency_ms: float
    extra_cost_usd: float
    accepted: bool


class BaselineComparison(BaseModel):
    fixed_large_latency_ms: float
    fixed_large_cost_usd: float
    fixed_large_carbon_mwh: float
    neuroroute_latency_ms: float
    neuroroute_cost_usd: float
    neuroroute_carbon_mwh: float
    latency_savings_pct: float
    cost_savings_pct: float
    carbon_savings_pct: float


class InferenceResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    provider_used: str
    cache_hit: bool
    complexity: ComplexityAssessment
    dag: ExecutionDAG
    trace: list[NodeTraceStep]
    confidence: ConfidenceBreakdown
    escalations: list[EscalationEvent]
    stop_reason: str
    total_latency_ms: float
    total_cost_usd: float
    total_carbon_mwh: float
    total_tokens: int
    rag_citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    baseline_comparison: BaselineComparison


class FeedbackRequest(BaseModel):
    request_id: str
    rating: Literal["positive", "negative"]
    correctness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    comment: Optional[str] = None


class BenchmarkItemResult(BaseModel):
    case_id: str
    category: str
    query: str
    strategy: str
    neuroroute_latency_ms: float
    fixed_large_latency_ms: float
    neuroroute_cost_usd: float
    fixed_large_cost_usd: float
    neuroroute_confidence: float
    quality_score: float
    fixed_small_quality: float
    escalated: bool
    cache_hit: bool


class BenchmarkReport(BaseModel):
    total_cases: int
    neuroroute_avg_latency_ms: float
    fixed_large_avg_latency_ms: float
    latency_reduction_pct: float
    neuroroute_total_cost_usd: float
    fixed_large_total_cost_usd: float
    cost_reduction_pct: float
    carbon_reduction_pct: float
    neuroroute_avg_quality: float
    fixed_small_avg_quality: float
    fixed_large_avg_quality: float
    quality_delta_vs_small_pct: float
    escalation_rate_pct: float
    cache_hit_rate_pct: float
    sla_compliance_pct: float
    results: list[BenchmarkItemResult]
