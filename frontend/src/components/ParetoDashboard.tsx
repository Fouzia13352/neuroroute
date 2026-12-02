"use client";

import React from "react";
import { BenchmarkReport } from "@/lib/types";
import { BarChart3, Leaf, Play, TrendingDown, Zap, Award } from "lucide-react";

interface TelemetrySummary {
  total_requests: number;
  avg_latency_ms: number;
  avg_cost_usd: number;
  avg_cost_savings_pct: number;
  avg_latency_savings_pct: number;
  avg_carbon_savings_pct: number;
  cache_hit_rate_pct: number;
  escalation_rate_pct: number;
  strategy_distribution: Record<string, number>;
  bandit: {
    pulls: Record<string, number>;
    recent_updates: Array<{
      arm: string;
      reward: number;
      error: number;
      reason: string;
      pulls: number;
    }>;
  };
}

interface Props {
  telemetry: TelemetrySummary | null;
  benchmark: BenchmarkReport | null;
  benchmarkLoading: boolean;
  onRunBenchmark: () => void;
}

export default function ParetoDashboard({
  telemetry,
  benchmark,
  benchmarkLoading,
  onRunBenchmark,
}: Props) {
  return (
    <div className="space-y-6">
      {/* Live Session Telemetry */}
      <div className="rounded-2xl border border-slate-800/90 bg-slate-950/75 p-5 shadow-xl shadow-black/30">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
              <BarChart3 className="h-5 w-5 text-cyan-400" />
              Self-Optimizing Telemetry & Bandit Policy State
            </h2>
            <p className="text-xs text-slate-400">
              Live session savings compared against a fixed 70B frontier pipeline + online LinUCB routing weights
            </p>
          </div>
          <button
            onClick={onRunBenchmark}
            disabled={benchmarkLoading}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {benchmarkLoading ? "Running 16-Case Suite..." : "Run 16-Case Pareto Benchmark"}
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
            <div className="text-[11px] text-slate-400">Session Queries</div>
            <div className="mt-1 font-mono text-xl font-bold text-slate-100">
              {telemetry?.total_requests ?? 0}
            </div>
          </div>
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-950/20 p-3">
            <div className="flex items-center gap-1 text-[11px] text-emerald-300">
              <TrendingDown className="h-3.5 w-3.5" /> Avg Cost Saved
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-emerald-300">
              {(telemetry?.avg_cost_savings_pct ?? 0).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-cyan-500/25 bg-cyan-950/20 p-3">
            <div className="flex items-center gap-1 text-[11px] text-cyan-300">
              <Zap className="h-3.5 w-3.5" /> Avg Latency Saved
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-cyan-300">
              {(telemetry?.avg_latency_savings_pct ?? 0).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-lime-500/25 bg-lime-950/20 p-3">
            <div className="flex items-center gap-1 text-[11px] text-lime-300">
              <Leaf className="h-3.5 w-3.5" /> Energy / CO2 Saved
            </div>
            <div className="mt-1 font-mono text-xl font-bold text-lime-300">
              {(telemetry?.avg_carbon_savings_pct ?? 0).toFixed(1)}%
            </div>
          </div>
          <div className="rounded-xl border border-amber-500/25 bg-amber-950/20 p-3">
            <div className="text-[11px] text-amber-300">Cache / Escalation</div>
            <div className="mt-1 font-mono text-sm font-bold text-amber-200">
              {(telemetry?.cache_hit_rate_pct ?? 0).toFixed(0)}% hit ·{" "}
              {(telemetry?.escalation_rate_pct ?? 0).toFixed(0)}% esc
            </div>
          </div>
        </div>

        {/* Bandit Pulls & Recent Learning Updates */}
        {telemetry && (
          <div className="mt-4 grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-slate-800/80 bg-slate-900/45 p-3">
              <div className="mb-2 text-xs font-semibold text-slate-300">
                Contextual Bandit Arm Pulls & Strategy Mix
              </div>
              <div className="space-y-2">
                {Object.entries(telemetry.bandit.pulls).map(([arm, count]) => (
                  <div key={arm} className="flex items-center justify-between text-xs">
                    <span className="font-mono text-slate-300">{arm}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-cyan-300">
                      {count} pulls
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800/80 bg-slate-900/45 p-3">
              <div className="mb-2 text-xs font-semibold text-slate-300">
                Online Policy Weight Updates (Self-Optimization Log)
              </div>
              {telemetry.bandit.recent_updates.length === 0 ? (
                <p className="text-xs text-slate-500">
                  Run queries or click 👍/👎 feedback to observe online weight updates.
                </p>
              ) : (
                <div className="max-h-28 space-y-1 overflow-y-auto pr-1 text-[11px]">
                  {telemetry.bandit.recent_updates
                    .slice()
                    .reverse()
                    .map((u, idx) => (
                      <div key={idx} className="flex items-center justify-between rounded bg-slate-950/70 px-2 py-1">
                        <span className="font-mono text-cyan-300">{u.arm}</span>
                        <span className="text-slate-400">{u.reason}</span>
                        <span className="font-mono text-emerald-300">r={u.reward.toFixed(2)}</span>
                      </div>
                    ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Automated 16-Case Benchmark Report */}
      {benchmark && (
        <div className="rounded-2xl border border-cyan-500/30 bg-slate-950/85 p-5 shadow-xl shadow-cyan-950/20">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-base font-semibold text-cyan-200">
                <Award className="h-5 w-5 text-amber-400" />
                Fixed Pipeline vs. NeuroRoute — 16-Case Benchmark Proof
              </h3>
              <p className="text-xs text-slate-400">
                Across Easy, Tool-Math, RAG-Policy, Multimodal, High-Risk Medical/Finance, and Prompt-Injection cases
              </p>
            </div>
            <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300">
              SLA Compliance: {benchmark.sla_compliance_pct}%
            </span>
          </div>

          <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-4">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/25 p-3">
              <div className="text-[11px] text-emerald-300">Cost Reduction vs Fixed-70B</div>
              <div className="font-mono text-2xl font-bold text-emerald-300">
                -{benchmark.cost_reduction_pct}%
              </div>
              <div className="text-[11px] text-slate-400">
                ${benchmark.neuroroute_total_cost_usd.toFixed(4)} vs ${benchmark.fixed_large_total_cost_usd.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/25 p-3">
              <div className="text-[11px] text-cyan-300">Latency Reduction vs Fixed-70B</div>
              <div className="font-mono text-2xl font-bold text-cyan-300">
                -{benchmark.latency_reduction_pct}%
              </div>
              <div className="text-[11px] text-slate-400">
                {benchmark.neuroroute_avg_latency_ms} ms vs {benchmark.fixed_large_avg_latency_ms} ms avg
              </div>
            </div>
            <div className="rounded-xl border border-violet-500/30 bg-violet-950/25 p-3">
              <div className="text-[11px] text-violet-300">Quality Gain vs Fixed-Small</div>
              <div className="font-mono text-2xl font-bold text-violet-300">
                +{benchmark.quality_delta_vs_small_pct}%
              </div>
              <div className="text-[11px] text-slate-400">
                {(benchmark.neuroroute_avg_quality * 100).toFixed(1)}% vs {(benchmark.fixed_small_avg_quality * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-xl border border-lime-500/30 bg-lime-950/25 p-3">
              <div className="text-[11px] text-lime-300">Carbon & Cache Impact</div>
              <div className="font-mono text-2xl font-bold text-lime-300">
                -{benchmark.carbon_reduction_pct}% CO2
              </div>
              <div className="text-[11px] text-slate-400">
                Escalations: {benchmark.escalation_rate_pct}% · Cache: {benchmark.cache_hit_rate_pct}%
              </div>
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-900/90 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Case</th>
                  <th className="px-3 py-2">Category</th>
                  <th className="px-3 py-2">Dynamic Strategy</th>
                  <th className="px-3 py-2">Latency (NR / Fixed)</th>
                  <th className="px-3 py-2">Cost (NR / Fixed)</th>
                  <th className="px-3 py-2">Quality</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {benchmark.results.map((r) => (
                  <tr key={r.case_id} className="hover:bg-slate-900/40">
                    <td className="px-3 py-2 font-mono text-slate-300">{r.case_id}</td>
                    <td className="px-3 py-2 text-slate-200">{r.category}</td>
                    <td className="px-3 py-2">
                      <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                        {r.strategy}
                      </span>
                      {r.cache_hit && (
                        <span className="ml-1 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                          CACHE
                        </span>
                      )}
                      {r.escalated && (
                        <span className="ml-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                          ESC
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-300">
                      <span className="text-cyan-300">{r.neuroroute_latency_ms}ms</span>{" "}
                      <span className="text-slate-500">/ {r.fixed_large_latency_ms}ms</span>
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-300">
                      <span className="text-emerald-300">${r.neuroroute_cost_usd.toFixed(5)}</span>{" "}
                      <span className="text-slate-500">/ ${r.fixed_large_cost_usd.toFixed(5)}</span>
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-200">
                      {(r.quality_score * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
