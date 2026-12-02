export type ModalityType = "auto" | "text" | "vision" | "audio" | "multimodal";
export type ProviderChoice = "auto" | "simulator" | "gemini" | "openai" | "groq" | "ollama";

export interface ConstraintPolicy {
  max_latency_ms: number;
  max_cost_usd: number;
  min_confidence: number;
  max_carbon_mwh: number;
  strict_sla: boolean;
  allow_cache: boolean;
  allow_escalation: boolean;
  force_verification: boolean;
  preferred_provider: ProviderChoice;
}

export interface ComplexityAssessment {
  reasoning_depth: number;
  knowledge_need: number;
  tool_need: number;
  modality_need: number;
  risk_score: number;
  injection_risk: number;
  overall_complexity: number;
  tier: "trivial" | "easy" | "moderate" | "complex" | "high_risk";
  detected_modalities: string[];
  detected_tools: string[];
  risk_flags: string[];
  rationale: string[];
}

export interface DAGNode {
  id: string;
  kind: string;
  label: string;
  component: string;
  layer: number;
  estimated_latency_ms: number;
  estimated_cost_usd: number;
  estimated_carbon_mwh: number;
  status: "planned" | "running" | "completed" | "skipped" | "escalated" | "blocked";
  metadata: Record<string, unknown>;
}

export interface DAGEdge {
  source: string;
  target: string;
  label: string;
  condition: string;
}

export interface ExecutionDAG {
  strategy: string;
  nodes: DAGNode[];
  edges: DAGEdge[];
  estimated_total_latency_ms: number;
  estimated_total_cost_usd: number;
  estimated_total_carbon_mwh: number;
  allocated_token_budget: number;
  sla_constrained: boolean;
  bandit_ucb_scores: Record<string, number>;
}

export interface NodeTraceStep {
  node_id: string;
  kind: string;
  component: string;
  status: string;
  latency_ms: number;
  cost_usd: number;
  carbon_mwh: number;
  tokens_in: number;
  tokens_out: number;
  remaining_latency_ms: number;
  remaining_cost_usd: number;
  output_summary: string;
  details: Record<string, unknown>;
}

export interface ConfidenceBreakdown {
  overall_score: number;
  self_consistency: number;
  grounding_score: number;
  tool_agreement: number;
  risk_compliance: number;
  calibrated_threshold: number;
  passed: boolean;
  notes: string[];
}

export interface EscalationEvent {
  from_node: string;
  to_node: string;
  reason: string;
  confidence_before: number;
  confidence_after: number;
  extra_latency_ms: number;
  extra_cost_usd: number;
  accepted: boolean;
}

export interface BaselineComparison {
  fixed_large_latency_ms: number;
  fixed_large_cost_usd: number;
  fixed_large_carbon_mwh: number;
  neuroroute_latency_ms: number;
  neuroroute_cost_usd: number;
  neuroroute_carbon_mwh: number;
  latency_savings_pct: number;
  cost_savings_pct: number;
  carbon_savings_pct: number;
}

export interface InferenceResponse {
  request_id: string;
  query: string;
  answer: string;
  provider_used: string;
  cache_hit: boolean;
  complexity: ComplexityAssessment;
  dag: ExecutionDAG;
  trace: NodeTraceStep[];
  confidence: ConfidenceBreakdown;
  escalations: EscalationEvent[];
  stop_reason: string;
  total_latency_ms: number;
  total_cost_usd: number;
  total_carbon_mwh: number;
  total_tokens: number;
  rag_citations: Array<{
    doc_id: string;
    domain: string;
    title: string;
    snippet: string;
    rrf_score: number;
  }>;
  tool_outputs: Array<Record<string, unknown>>;
  baseline_comparison: BaselineComparison;
}

export interface PresetScenario {
  id: string;
  title: string;
  badge: string;
  query: string;
  modality: ModalityType;
  attachment_name?: string;
  attachment_type?: string;
  constraints: Partial<ConstraintPolicy>;
}

export interface BenchmarkItemResult {
  case_id: string;
  category: string;
  query: string;
  strategy: string;
  neuroroute_latency_ms: number;
  fixed_large_latency_ms: number;
  neuroroute_cost_usd: number;
  fixed_large_cost_usd: number;
  neuroroute_confidence: number;
  quality_score: number;
  fixed_small_quality: number;
  escalated: boolean;
  cache_hit: boolean;
}

export interface BenchmarkReport {
  total_cases: number;
  neuroroute_avg_latency_ms: number;
  fixed_large_avg_latency_ms: number;
  latency_reduction_pct: number;
  neuroroute_total_cost_usd: number;
  fixed_large_total_cost_usd: number;
  cost_reduction_pct: number;
  carbon_reduction_pct: number;
  neuroroute_avg_quality: number;
  fixed_small_avg_quality: number;
  fixed_large_avg_quality: number;
  quality_delta_vs_small_pct: number;
  escalation_rate_pct: number;
  cache_hit_rate_pct: number;
  sla_compliance_pct: number;
  results: BenchmarkItemResult[];
}
