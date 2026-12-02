"use client";

import React, { useEffect, useState } from "react";
import DagVisualizer from "@/components/DagVisualizer";
import ParetoDashboard from "@/components/ParetoDashboard";
import {
  BenchmarkReport,
  ConstraintPolicy,
  InferenceResponse,
  ModalityType,
  PresetScenario,
  ProviderChoice,
} from "@/lib/types";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  Gauge,
  Send,
  ShieldCheck,
  Sliders,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Wrench,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const DEFAULT_CONSTRAINTS: ConstraintPolicy = {
  max_latency_ms: 3500,
  max_cost_usd: 0.025,
  min_confidence: 0.78,
  max_carbon_mwh: 3.0,
  strict_sla: true,
  allow_cache: true,
  allow_escalation: true,
  force_verification: false,
  preferred_provider: "auto",
};

export default function HomePage() {
  const [query, setQuery] = useState("What is the capital of France?");
  const [modality, setModality] = useState<ModalityType>("auto");
  const [attachmentName, setAttachmentName] = useState("");
  const [constraints, setConstraints] = useState<ConstraintPolicy>(DEFAULT_CONSTRAINTS);
  const [presets, setPresets] = useState<PresetScenario[]>([]);
  const [result, setResult] = useState<InferenceResponse | null>(null);
  const [telemetry, setTelemetry] = useState<any>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<string | null>(null);

  const loadPresetsAndTelemetry = async () => {
    try {
      const [pRes, tRes] = await Promise.all([
        fetch(`${API_BASE}/api/presets`),
        fetch(`${API_BASE}/api/telemetry`),
      ]);
      if (pRes.ok) {
        const pData = await pRes.json();
        setPresets(pData.presets || []);
      }
      if (tRes.ok) {
        setTelemetry(await tRes.json());
      }
    } catch {
      // Backend might still be starting
    }
  };

  useEffect(() => {
    loadPresetsAndTelemetry();
  }, []);

  const runInference = async (override?: {
    query: string;
    modality?: ModalityType;
    attachment_name?: string;
    attachment_type?: string;
    constraints?: ConstraintPolicy;
  }) => {
    setLoading(true);
    setErrorMsg(null);
    setFeedbackSent(null);
    try {
      const payload = {
        query: override?.query ?? query,
        modality: override?.modality ?? modality,
        attachment_name: override?.attachment_name ?? (attachmentName || undefined),
        attachment_type: override?.attachment_type,
        constraints: override?.constraints ?? constraints,
      };
      const resp = await fetch(`${API_BASE}/api/infer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw new Error(`API error ${resp.status}`);
      }
      const data: InferenceResponse = await resp.json();
      setResult(data);
      const tRes = await fetch(`${API_BASE}/api/telemetry`);
      if (tRes.ok) setTelemetry(await tRes.json());
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? `${err.message} — Make sure FastAPI backend is running on ${API_BASE}`
          : "Request failed"
      );
    } finally {
      setLoading(false);
    }
  };

  const applyPreset = (p: PresetScenario) => {
    const merged: ConstraintPolicy = {
      ...DEFAULT_CONSTRAINTS,
      ...p.constraints,
      preferred_provider: constraints.preferred_provider,
    };
    setQuery(p.query);
    setModality(p.modality);
    setAttachmentName(p.attachment_name ?? "");
    setConstraints(merged);
    runInference({
      query: p.query,
      modality: p.modality,
      attachment_name: p.attachment_name,
      attachment_type: p.attachment_type,
      constraints: merged,
    });
  };

  const handleFeedback = async (rating: "positive" | "negative") => {
    if (!result) return;
    try {
      const res = await fetch(`${API_BASE}/api/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: result.request_id, rating }),
      });
      if (res.ok) {
        setFeedbackSent(rating);
        const tRes = await fetch(`${API_BASE}/api/telemetry`);
        if (tRes.ok) setTelemetry(await tRes.json());
      }
    } catch {
      // ignore
    }
  };

  const handleBenchmark = async () => {
    setBenchmarkLoading(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`${API_BASE}/api/benchmark?provider=simulator`);
      if (!res.ok) throw new Error(`Benchmark failed (${res.status})`);
      setBenchmark(await res.json());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Benchmark error");
    } finally {
      setBenchmarkLoading(false);
    }
  };

  return (
    <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 shadow-lg shadow-cyan-500/25">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
                NeuroRoute <span className="font-normal text-cyan-400">· SNH-AI-02</span>
              </h1>
              <p className="text-xs text-slate-400">
                Self-Optimizing AI Inference Architecture · Dynamic Per-Query DAG + SLA Pareto Optimizer + LinUCB Bandit
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-300">
            6+ Computational Components
          </span>
          <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-cyan-300">
            Zero-Trust Safety Gate
          </span>
          <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-violet-300">
            Online Contextual Bandit
          </span>
        </div>
      </header>

      {/* Preset Scenario Pills */}
      <section className="mb-6">
        <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
          One-Click Judge Demo Scenarios
        </div>
        <div className="flex flex-wrap gap-2">
          {presets.map((p) => (
            <button
              key={p.id}
              onClick={() => applyPreset(p)}
              className="group flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2 text-left text-xs transition hover:border-cyan-500/50 hover:bg-slate-900"
            >
              <span className="font-medium text-slate-200 group-hover:text-cyan-200">
                {p.title}
              </span>
              <span className="rounded-md bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                {p.badge}
              </span>
            </button>
          ))}
        </div>
      </section>

      {/* Main Prompt + SLA Constraints Grid */}
      <section className="mb-6 grid gap-5 lg:grid-cols-12">
        {/* Query Box */}
        <div className="rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5 lg:col-span-7">
          <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
            Inference Input & Modality
          </label>
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            rows={4}
            placeholder="Enter a simple fact, math calculation, RAG policy question, high-risk medical/finance prompt, or prompt injection..."
            className="w-full rounded-xl border border-slate-800 bg-slate-900/80 p-3 text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />

          <div className="mt-3 flex flex-wrap items-center gap-3">
            <select
              value={modality}
              onChange={(e) => setModality(e.target.value as ModalityType)}
              className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
            >
              <option value="auto">Modality: Auto-Detect</option>
              <option value="text">Text Only</option>
              <option value="vision">Vision / Image</option>
              <option value="audio">Audio / Voice</option>
              <option value="multimodal">Multimodal (Vision + Audio)</option>
            </select>

            <input
              type="text"
              value={attachmentName}
              onChange={(e) => setAttachmentName(e.target.value)}
              placeholder="Optional attachment (e.g. xray.png, call.wav)"
              className="flex-1 rounded-lg border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 placeholder-slate-500"
            />

            <button
              onClick={() => runInference()}
              disabled={loading || !query.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-5 py-2 text-xs font-semibold text-white shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              {loading ? "Routing DAG..." : "Route & Execute"}
            </button>
          </div>

          {errorMsg && (
            <div className="mt-3 flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              {errorMsg}
            </div>
          )}
        </div>

        {/* SLA & Policy Constraints Panel */}
        <div className="rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5 lg:col-span-5">
          <div className="mb-3 flex items-center justify-between">
            <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Sliders className="h-3.5 w-3.5 text-cyan-400" />
              Hard SLA & Optimization Constraints
            </span>
            <select
              value={constraints.preferred_provider}
              onChange={(e) =>
                setConstraints({
                  ...constraints,
                  preferred_provider: e.target.value as ProviderChoice,
                })
              }
              className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-[11px] text-cyan-300"
            >
              <option value="auto">Provider: Auto (Live or NeuroSim)</option>
              <option value="simulator">NeuroSim Engine</option>
              <option value="gemini">Google Gemini</option>
              <option value="groq">Groq</option>
              <option value="openai">OpenAI</option>
            </select>
          </div>

          <div className="space-y-3 text-xs">
            <div>
              <div className="flex justify-between text-slate-300">
                <span>Max Latency SLA</span>
                <span className="font-mono text-cyan-300">{constraints.max_latency_ms} ms</span>
              </div>
              <input
                type="range"
                min={200}
                max={6000}
                step={100}
                value={constraints.max_latency_ms}
                onChange={(e) =>
                  setConstraints({ ...constraints, max_latency_ms: Number(e.target.value) })
                }
                className="mt-1 w-full accent-cyan-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300">
                <span>Max Cost Budget</span>
                <span className="font-mono text-emerald-300">${constraints.max_cost_usd.toFixed(4)}</span>
              </div>
              <input
                type="range"
                min={0.0005}
                max={0.05}
                step={0.0005}
                value={constraints.max_cost_usd}
                onChange={(e) =>
                  setConstraints({ ...constraints, max_cost_usd: Number(e.target.value) })
                }
                className="mt-1 w-full accent-emerald-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300">
                <span>Min Confidence Threshold</span>
                <span className="font-mono text-violet-300">{(constraints.min_confidence * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.95}
                step={0.01}
                value={constraints.min_confidence}
                onChange={(e) =>
                  setConstraints({ ...constraints, min_confidence: Number(e.target.value) })
                }
                className="mt-1 w-full accent-violet-400"
              />
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={constraints.strict_sla}
                  onChange={(e) => setConstraints({ ...constraints, strict_sla: e.target.checked })}
                  className="accent-cyan-400"
                />
                Strict SLA Cap
              </label>
              <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={constraints.allow_escalation}
                  onChange={(e) =>
                    setConstraints({ ...constraints, allow_escalation: e.target.checked })
                  }
                  className="accent-amber-400"
                />
                Auto-Escalation
              </label>
              <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={constraints.allow_cache}
                  onChange={(e) => setConstraints({ ...constraints, allow_cache: e.target.checked })}
                  className="accent-emerald-400"
                />
                Semantic Cache
              </label>
              <label className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 px-2.5 py-1.5 text-slate-300">
                <input
                  type="checkbox"
                  checked={constraints.force_verification}
                  onChange={(e) =>
                    setConstraints({ ...constraints, force_verification: e.target.checked })
                  }
                  className="accent-violet-400"
                />
                Force Verifier
              </label>
            </div>
          </div>
        </div>
      </section>

      {/* Dynamic Execution DAG Visualizer */}
      <section className="mb-6">
        <DagVisualizer dag={result?.dag ?? null} trace={result?.trace ?? []} />
      </section>

      {/* Results, Confidence Breakdown, and Baseline Savings */}
      {result && (
        <section className="mb-6 grid gap-5 lg:grid-cols-12">
          {/* Output + Citations + Tools */}
          <div className="space-y-4 rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2">
                <FileText className="h-4 w-4 text-cyan-400" />
                <span className="text-sm font-semibold text-slate-100">Synthesized Output</span>
                <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                  {result.provider_used}
                </span>
                {result.cache_hit && (
                  <span className="rounded-md bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                    CACHE HIT
                  </span>
                )}
              </div>

              <div className="flex items-center gap-2">
                <span className="text-[11px] text-slate-400">Train Bandit:</span>
                <button
                  onClick={() => handleFeedback("positive")}
                  className={`rounded-lg border p-1.5 transition ${
                    feedbackSent === "positive"
                      ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:text-emerald-300"
                  }`}
                  title="Good routing & quality"
                >
                  <ThumbsUp className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => handleFeedback("negative")}
                  className={`rounded-lg border p-1.5 transition ${
                    feedbackSent === "negative"
                      ? "border-rose-500 bg-rose-500/20 text-rose-300"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:text-rose-300"
                  }`}
                  title="Needs stronger model / different route"
                >
                  <ThumbsDown className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="whitespace-pre-wrap rounded-xl border border-slate-800/80 bg-slate-900/50 p-4 text-sm leading-relaxed text-slate-200">
              {result.answer}
            </div>

            {/* Complexity Rationale */}
            <div className="rounded-xl border border-slate-800/70 bg-slate-900/40 p-3">
              <div className="mb-1.5 flex items-center gap-2 text-xs font-semibold text-slate-300">
                <Activity className="h-3.5 w-3.5 text-violet-400" />
                Complexity Estimator Breakdown (Tier: {result.complexity.tier})
              </div>
              <div className="grid grid-cols-5 gap-2 text-center font-mono text-[11px]">
                <div className="rounded bg-slate-950/70 p-1.5">
                  <div className="text-slate-500">Reason</div>
                  <div className="text-cyan-300">{result.complexity.reasoning_depth.toFixed(2)}</div>
                </div>
                <div className="rounded bg-slate-950/70 p-1.5">
                  <div className="text-slate-500">RAG</div>
                  <div className="text-sky-300">{result.complexity.knowledge_need.toFixed(2)}</div>
                </div>
                <div className="rounded bg-slate-950/70 p-1.5">
                  <div className="text-slate-500">Tool</div>
                  <div className="text-amber-300">{result.complexity.tool_need.toFixed(2)}</div>
                </div>
                <div className="rounded bg-slate-950/70 p-1.5">
                  <div className="text-slate-500">Modal</div>
                  <div className="text-fuchsia-300">{result.complexity.modality_need.toFixed(2)}</div>
                </div>
                <div className="rounded bg-slate-950/70 p-1.5">
                  <div className="text-slate-500">Risk</div>
                  <div className="text-rose-300">{result.complexity.risk_score.toFixed(2)}</div>
                </div>
              </div>
              <ul className="mt-2 list-disc pl-4 text-[11px] text-slate-400">
                {result.complexity.rationale.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>

            {/* RAG & Tool Evidence */}
            {(result.rag_citations.length > 0 || result.tool_outputs.length > 0) && (
              <div className="grid gap-3 md:grid-cols-2">
                {result.rag_citations.length > 0 && (
                  <div className="rounded-xl border border-sky-500/25 bg-sky-950/15 p-3">
                    <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-sky-300">
                      <Database className="h-3.5 w-3.5" /> Hybrid RAG Citations
                    </div>
                    <div className="space-y-1.5 text-[11px] text-slate-300">
                      {result.rag_citations.map((c) => (
                        <div key={c.doc_id} className="rounded bg-slate-950/60 p-2">
                          <div className="font-mono text-sky-300">
                            {c.doc_id} · RRF {c.rrf_score}
                          </div>
                          <div className="text-slate-400">{c.title}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {result.tool_outputs.length > 0 && (
                  <div className="rounded-xl border border-amber-500/25 bg-amber-950/15 p-3">
                    <div className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                      <Wrench className="h-3.5 w-3.5" /> Deterministic Tool Ledger
                    </div>
                    <pre className="overflow-x-auto rounded bg-slate-950/60 p-2 font-mono text-[11px] text-amber-200">
                      {JSON.stringify(result.tool_outputs, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right Column: Confidence, Escalation & Fixed Baseline Savings */}
          <div className="space-y-4 lg:col-span-5">
            {/* Savings vs Fixed Pipeline */}
            <div className="rounded-2xl border border-emerald-500/30 bg-slate-950/80 p-5">
              <div className="mb-3 flex items-center justify-between">
                <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
                  <Gauge className="h-4 w-4" /> NeuroRoute vs Fixed 70B
                </span>
                <span className="rounded-full bg-slate-900 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                  {result.stop_reason}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">Latency</div>
                  <div className="font-mono text-base font-bold text-cyan-300">
                    {result.total_latency_ms}ms
                  </div>
                  <div className="text-[11px] text-emerald-400">
                    {result.baseline_comparison.latency_savings_pct >= 0 ? "-" : "+"}
                    {Math.abs(result.baseline_comparison.latency_savings_pct).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">Cost</div>
                  <div className="font-mono text-base font-bold text-emerald-300">
                    ${result.total_cost_usd.toFixed(5)}
                  </div>
                  <div className="text-[11px] text-emerald-400">
                    {result.baseline_comparison.cost_savings_pct >= 0 ? "-" : "+"}
                    {Math.abs(result.baseline_comparison.cost_savings_pct).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5">
                  <div className="text-[11px] text-slate-400">Energy</div>
                  <div className="font-mono text-base font-bold text-lime-300">
                    {result.total_carbon_mwh.toFixed(3)} mWh
                  </div>
                  <div className="text-[11px] text-emerald-400">
                    {result.baseline_comparison.carbon_savings_pct >= 0 ? "-" : "+"}
                    {Math.abs(result.baseline_comparison.carbon_savings_pct).toFixed(1)}%
                  </div>
                </div>
              </div>
            </div>

            {/* Confidence Meter */}
            <div className="rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5">
              <div className="mb-3 flex items-center justify-between">
                <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  <ShieldCheck className="h-4 w-4 text-cyan-400" />
                  Multi-Signal Confidence Gate
                </span>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                    result.confidence.passed
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-amber-500/20 text-amber-300"
                  }`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {(result.confidence.overall_score * 100).toFixed(1)}% (min{" "}
                  {(result.confidence.calibrated_threshold * 100).toFixed(0)}%)
                </span>
              </div>

              <div className="space-y-2 text-xs">
                {[
                  ["Self-Consistency", result.confidence.self_consistency, "bg-cyan-400"],
                  ["RAG Grounding", result.confidence.grounding_score, "bg-sky-400"],
                  ["Tool Agreement", result.confidence.tool_agreement, "bg-amber-400"],
                  ["Risk Compliance", result.confidence.risk_compliance, "bg-emerald-400"],
                ].map(([label, val, color]) => (
                  <div key={String(label)}>
                    <div className="mb-0.5 flex justify-between text-slate-400">
                      <span>{label}</span>
                      <span className="font-mono text-slate-200">
                        {(Number(val) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full ${color}`}
                        style={{ width: `${Math.round(Number(val) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Escalation History */}
            {result.escalations.length > 0 && (
              <div className="rounded-2xl border border-amber-500/35 bg-amber-950/15 p-4">
                <div className="mb-2 text-xs font-semibold text-amber-300">
                  Automatic Escalation Trace
                </div>
                <div className="space-y-2 text-xs">
                  {result.escalations.map((esc, i) => (
                    <div key={i} className="rounded-lg border border-amber-500/20 bg-slate-950/70 p-2.5">
                      <div className="font-mono text-amber-200">
                        {esc.from_node} → {esc.to_node}{" "}
                        {esc.accepted ? "(Escalated)" : "(Capped by SLA)"}
                      </div>
                      <div className="mt-0.5 text-slate-400">{esc.reason}</div>
                      <div className="mt-1 font-mono text-[11px] text-slate-300">
                        Conf: {(esc.confidence_before * 100).toFixed(0)}% →{" "}
                        {(esc.confidence_after * 100).toFixed(0)}% · +${esc.extra_cost_usd.toFixed(5)}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* Telemetry & 16-Case Pareto Benchmark */}
      <ParetoDashboard
        telemetry={telemetry}
        benchmark={benchmark}
        benchmarkLoading={benchmarkLoading}
        onRunBenchmark={handleBenchmark}
      />
    </main>
  );
}
