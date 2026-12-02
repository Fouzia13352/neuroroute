# NeuroRoute (SNH-AI-02) — Hackathon PPT & 3-Minute Demo Playbook

Use this structure for your **online submission PPT** and **live/recorded 3-minute demo**.

---

## Recommended 8-Slide PPT Structure

### Slide 1 — Title & Hook
- **Title**: **NeuroRoute: Self-Optimizing AI Inference Architecture** (`SNH-AI-02`)
- **Tagline**: *Stop paying 70B frontier compute for 4B queries — compile a custom AI execution DAG per prompt.*
- **Key Metric Highlight**: **~70%+ Cost Reduction · ~60%+ Latency Reduction · Zero Quality Drop**

### Slide 2 — The Problem with Fixed Pipelines
- Today's systems force every query through `Input → Monolithic LLM → Output`.
- Simple queries waste 10x–20x latency, USD cost, and energy.
- Complex/high-risk queries hallucinate when run without RAG, deterministic tools, or verification.

### Slide 3 — NeuroRoute Architecture (Show Mermaid Diagram)
- **Stage 1 (L0)**: Semantic Cache → 6-Dimension Complexity & Risk Estimator → Zero-Trust Safety Gate.
- **Stage 2 (L1)**: Conditional Multimodal Encoders (Vision/Audio), Hybrid BM25+Vector RAG, Safe AST/Code Tools.
- **Stage 3 (L2/L3)**: Dynamic Model Tier (`4B` / `32B` / `70B`) + Multi-Signal Confidence Gate + Automatic Escalation.

### Slide 4 — Our 5 Extra Differentiators (Why We Stand Out)
1. **Hard SLA & Budget Pareto Planner**: Enforces strict `max_latency_ms`, `max_cost_usd`, and `max_carbon_mwh` via real-time budget ledger + graceful fallback.
2. **True Self-Optimization (Online LinUCB Contextual Bandit)**: Routing weights adapt automatically from verification failures and user feedback.
3. **Zero-Trust Prompt-Injection Gate**: Blocks adversarial inputs at L0 with `0` downstream LLM tokens.
4. **Calibrated Multi-Signal Confidence**: Combines self-consistency, RAG grounding score, deterministic tool verification, and compliance checks.
5. **Green AI Telemetry**: Tracks mWh energy & CO2 savings per query alongside USD cost.

### Slide 5 — Computational Routing Matrix (Examples)
- **Cache Hit**: Repeated/paraphrased query → `~1.2 ms`, `$0.00000`
- **Easy Query**: `"What is the capital of France?"` → `4B SLM`, `~115 ms`, `97% cheaper`
- **Tool + RAG Query**: Financial ROI / GDPR Article 22 → `AST Calculator + Hybrid RAG + 32B`, `~590 ms`
- **High-Risk Medical**: Acute chest pain triage → `Safety Gate + RAG + 70B + Cross-Verifier`
- **Tight SLA (400 ms)**: Complex prompt under strict cap → `Pareto SLA Fallback`

### Slide 6 — Live System Screenshots / Dashboard Walkthrough
- Insert screenshot of the **NeuroRoute Live DAG Visualizer**, **Confidence Breakdown**, and **Bandit Policy Log**.

### Slide 7 — Measurable Benchmark Results (16-Case Suite)
- Paste exact numbers from the **Run 16-Case Pareto Benchmark** table in the UI (Latency %, Cost %, Carbon %, Quality vs Fixed-Small, SLA Compliance %).

### Slide 8 — Future Scope & GitHub Repo
- Real-time vLLM / TensorRT-LLM speculative decoding integration, multi-tenant enterprise SLA policies, and Kubernetes autoscaling.
- Include your GitHub link and live demo video link.

---

## 3-Minute Recorded Demo Script (Exact Click Sequence)

1. **0:00–0:30 (Problem + UI Overview)**: Introduce NeuroRoute (`SNH-AI-02`) and show the 3 panels: Prompt & SLA Sliders, Live DAG Visualizer, and Pareto Telemetry.
2. **0:30–1:00 (Easy Query + Cache Hit)**:
   - Click **"Easy Query (SLM Fast Path)"** → show `fast_slm_direct` (`~115 ms`, `>97%` cost saved).
   - Click **"Route & Execute"** again → show **`semantic_cache_early_exit`** (`1.2 ms`, `$0.00000`).
3. **1:00–1:35 (Tool + RAG + High-Risk Consensus)**:
   - Click **"Tool-Verified Financial Calculation"** → show AST calculator exact math + compliance check.
   - Click **"High-Risk Clinical Consensus DAG"** → show `Safety Gate + RAG + Frontier 70B + Cross-Verifier`.
4. **1:35–2:15 (Extra Constraints Wow Moment)**:
   - Click **"Tight SLA Budget Cap (400ms)"** → show `sla_constrained_fallback` proving hard latency enforcement!
   - Click **"Zero-Trust Prompt Injection Defense"** → show immediate L0 block (`0` tokens spent).
   - Click **`👍` (Train Bandit)** → point out the live LinUCB weight update in the log!
5. **2:15–3:00 (16-Case Benchmark Proof)**:
   - Click **"Run 16-Case Pareto Benchmark"** → highlight the exact Cost %, Latency %, Carbon % reduction and Quality retention vs Fixed Pipelines.
