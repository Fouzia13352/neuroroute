"use client";

import React from "react";
import { ExecutionDAG, DAGNode, NodeTraceStep } from "@/lib/types";
import {
  Activity,
  Brain,
  CheckCircle2,
  Database,
  Eye,
  Mic,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  Zap,
  ArrowUpRight,
} from "lucide-react";

interface Props {
  dag: ExecutionDAG | null;
  trace: NodeTraceStep[];
}

const NODE_STYLES: Record<
  string,
  { border: string; bg: string; badge: string; text: string }
> = {
  completed: {
    border: "border-emerald-500/60",
    bg: "bg-emerald-950/35",
    badge: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    text: "text-emerald-300",
  },
  escalated: {
    border: "border-amber-500/70",
    bg: "bg-amber-950/35",
    badge: "bg-amber-500/20 text-amber-300 border-amber-500/40",
    text: "text-amber-300",
  },
  blocked: {
    border: "border-rose-500/80",
    bg: "bg-rose-950/45",
    badge: "bg-rose-500/20 text-rose-300 border-rose-500/40",
    text: "text-rose-300",
  },
  skipped: {
    border: "border-slate-700/60",
    bg: "bg-slate-900/40 opacity-50",
    badge: "bg-slate-800 text-slate-400 border-slate-700",
    text: "text-slate-400",
  },
  planned: {
    border: "border-cyan-500/50",
    bg: "bg-slate-900/70",
    badge: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
    text: "text-cyan-300",
  },
  running: {
    border: "border-cyan-400 animate-pulse",
    bg: "bg-cyan-950/40",
    badge: "bg-cyan-500/25 text-cyan-200 border-cyan-400/50",
    text: "text-cyan-200",
  },
};

function getNodeIcon(kind: string) {
  switch (kind) {
    case "cache":
      return <Zap className="h-4 w-4 text-cyan-400" />;
    case "estimator":
      return <Activity className="h-4 w-4 text-violet-400" />;
    case "safety_gate":
      return <ShieldAlert className="h-4 w-4 text-rose-400" />;
    case "rag":
      return <Database className="h-4 w-4 text-sky-400" />;
    case "tool":
      return <Wrench className="h-4 w-4 text-amber-400" />;
    case "vision":
      return <Eye className="h-4 w-4 text-fuchsia-400" />;
    case "audio":
      return <Mic className="h-4 w-4 text-pink-400" />;
    case "verifier":
      return <ShieldCheck className="h-4 w-4 text-emerald-400" />;
    default:
      return <Brain className="h-4 w-4 text-cyan-300" />;
  }
}

export default function DagVisualizer({ dag, trace }: Props) {
  if (!dag) {
    return (
      <div className="rounded-2xl border border-slate-800/80 bg-slate-950/60 p-8 text-center text-slate-400">
        <Sparkles className="mx-auto mb-3 h-8 w-8 text-cyan-400/70" />
        <p className="text-sm font-medium text-slate-300">
          Dynamic Execution DAG will compile here per input
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Run any scenario or custom prompt to watch NeuroRoute assemble models, RAG, tools, modality encoders, and verifiers in real time.
        </p>
      </div>
    );
  }

  // Group nodes by layer
  const layersMap = new Map<number, DAGNode[]>();
  for (const node of dag.nodes) {
    const arr = layersMap.get(node.layer) ?? [];
    arr.push(node);
    layersMap.set(node.layer, arr);
  }
  const layers = Array.from(layersMap.entries()).sort((a, b) => a[0] - b[0]);

  const traceByNode = new Map<string, NodeTraceStep>();
  for (const t of trace) {
    traceByNode.set(t.node_id, t);
  }

  const layerNames: Record<number, string> = {
    0: "L0 · Entry & Risk Gates",
    1: "L1 · Modality, RAG & Tools",
    2: "L2 · Primary Inference Tier",
    3: "L3 · Verification / Escalation",
    4: "L4 · Final Audit",
  };

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5 shadow-xl shadow-black/30">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              Compiled Execution DAG
            </span>
            <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 text-xs font-medium text-cyan-300">
              {dag.strategy}
            </span>
            {dag.sla_constrained && (
              <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300">
                SLA Pareto Constrained
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Token Budget Allocated: <span className="font-mono text-slate-200">{dag.allocated_token_budget}</span> · Est. Cost:{" "}
            <span className="font-mono text-slate-200">${dag.estimated_total_cost_usd.toFixed(5)}</span> · Est. Latency:{" "}
            <span className="font-mono text-slate-200">{dag.estimated_total_latency_ms.toFixed(1)} ms</span>
          </p>
        </div>

        {/* Live Bandit UCB Scores */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-slate-500">Bandit UCB:</span>
          {Object.entries(dag.bandit_ucb_scores).map(([arm, score]) => (
            <span
              key={arm}
              className="rounded-md border border-slate-800 bg-slate-900/90 px-2 py-0.5 font-mono text-[11px] text-slate-300"
            >
              {arm.replace("-4b", "").replace("-32b", "").replace("-70b", "")}: {score.toFixed(2)}
            </span>
          ))}
        </div>
      </div>

      {/* Layered DAG Grid */}
      <div className="grid gap-4 md:grid-cols-4">
        {layers.map(([layerNum, nodes]) => (
          <div key={layerNum} className="flex flex-col gap-2.5 rounded-xl border border-slate-800/60 bg-slate-900/35 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              {layerNames[layerNum] ?? `Layer ${layerNum}`}
            </div>
            {nodes.map((node) => {
              const style = NODE_STYLES[node.status] ?? NODE_STYLES.planned;
              const step = traceByNode.get(node.id);
              return (
                <div
                  key={node.id}
                  className={`relative rounded-xl border p-3 transition-all ${style.border} ${style.bg}`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {getNodeIcon(node.kind)}
                      <div>
                        <div className="text-xs font-semibold text-slate-100">{node.label}</div>
                        <div className="font-mono text-[10px] text-slate-400">{node.component}</div>
                      </div>
                    </div>
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${style.badge}`}>
                      {node.status}
                    </span>
                  </div>

                  <div className="mt-2.5 flex items-center justify-between text-[11px] font-mono text-slate-300">
                    <span>{(step?.latency_ms ?? node.estimated_latency_ms).toFixed(1)} ms</span>
                    <span>${(step?.cost_usd ?? node.estimated_cost_usd).toFixed(5)}</span>
                    <span>{(step?.carbon_mwh ?? node.estimated_carbon_mwh).toFixed(3)} mWh</span>
                  </div>

                  {step && (
                    <p className="mt-2 line-clamp-2 border-t border-slate-800/70 pt-1.5 text-[11px] text-slate-400">
                      {step.output_summary}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        ))}
      </div>

      {/* Dynamic Edges Strip */}
      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800/70 pt-3">
        <span className="text-[11px] font-medium text-slate-500">Active Graph Edges:</span>
        {dag.edges.map((edge, idx) => {
          const isEscalation = edge.condition === "if_low_confidence";
          return (
            <span
              key={`${edge.source}-${edge.target}-${idx}`}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 text-[11px] ${
                isEscalation
                  ? "border-amber-500/50 bg-amber-500/10 text-amber-300"
                  : "border-slate-800 bg-slate-900/80 text-slate-300"
              }`}
            >
              <span className="font-mono">{edge.source}</span>
              <ArrowUpRight className="h-3 w-3 opacity-70" />
              <span className="font-mono">{edge.target}</span>
              <span className="text-slate-500">({edge.label})</span>
            </span>
          );
        })}
        <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-emerald-400">
          <CheckCircle2 className="h-3.5 w-3.5" /> DAG Verified
        </span>
      </div>
    </div>
  );
}
