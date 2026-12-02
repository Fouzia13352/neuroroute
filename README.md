# NeuroRoute (SNH-AI-02) — Self-Optimizing AI Inference Architecture

> **Dynamic Per-Query Computational DAG · Hard SLA Pareto Optimizer · Online Contextual Bandit · Zero-Trust Safety Gate**

Instead of sending every prompt through a static `Input → Large Model → Output` pipeline, **NeuroRoute** compiles an optimal computational Directed Acyclic Graph (DAG) for every individual input—dynamically deciding **which model tier to invoke**, **whether Hybrid RAG is needed**, **whether Vision/Audio encoders should run**, **whether deterministic external tools should verify facts/math**, **when a Cross-Model Verifier must audit the output**, and **when to escalate or terminate early**.

---

## Why NeuroRoute Wins (Beyond the Base Problem Statement)

1. **Hard SLA & Budget-Constrained Pareto Planner (`max_latency_ms`, `max_cost_usd`, `max_carbon_mwh`)**  
   Every node decrements a real-time **Execution Budget Ledger**. Under strict SLA caps, the planner performs Pareto-optimal fallback downgrades so latency and budget ceilings are never breached.
2. **True Self-Optimization via Online LinUCB Contextual Bandit**  
   Rather than static `if/else` thresholds, NeuroRoute updates per-arm routing weights online from verification outcomes, latency/cost drift, and live user feedback (`👍`/`👎`), reducing unnecessary escalations over time.
3. **Semantic Similarity Early-Exit Cache**  
   Sub-2ms cosine similarity lookup skips model inference completely for recurring or paraphrased verified queries (`$0.0000` compute cost).
4. **Zero-Trust Safety Gate & High-Risk Compliance Escalation**  
   Detects prompt-injection / jailbreak attempts prior to LLM invocation (blocking at `0` LLM tokens) and forces RAG grounding + Cross-Model Verification on medical, legal, financial, and security-critical inputs.
5. **Green AI Carbon/Energy Telemetry + 16-Case Fixed-Pipeline Benchmark**  
   Every query and the automated 16-case benchmark quantify exact **Latency Reduction %**, **USD Cost Reduction %**, **Energy (mWh) Reduction %**, and **Quality Retention** vs. a Fixed-70B and Fixed-Small pipeline.
6. **Hybrid Live LLM + Zero-Key Simulator Engine**  
   Works out-of-the-box for offline/online hackathon demos via `NeuroSim`, and seamlessly routes to **Google Gemini**, **OpenAI**, or **Groq** when API keys are set in `backend/.env`.

---

## System Architecture

```mermaid
flowchart LR
    A["Input + Modality + SLA Policy"] --> B["L0: Semantic Cache"]
    B -->|Cache Hit| Z["Early Exit (~1.2ms, $0)"]
    B -->|Cache Miss| C["L0: Complexity & Risk Estimator"]
    C --> D["L0: Zero-Trust Safety Gate"]
    D -->|Injection Risk >= 0.5| X["Blocked (0 LLM Tokens)"]
    D -->|Clean| E["Dynamic DAG Planner + LinUCB Bandit"]
    E --> F["L1: Vision OCR / Audio ASR"]
    E --> G["L1: Hybrid BM25+Vector RAG"]
    E --> H["L1: Safe AST/JSON/Date Tools"]
    F & G & H --> I["L2: Primary Model Tier (4B / 32B / 70B)"]
    I --> J["Multi-Signal Confidence Gate"]
    J -->|Passed| K["Terminated + Bandit Update + Cache Store"]
    J -->|Confidence < Threshold & Within SLA| L["L3: Escalate Tier / Cross-Verifier"]
    L --> K
```

---

## Project Structure

```text
neuroroute/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI REST + SSE streaming endpoints
│   │   ├── schemas.py           # Typed request, DAG, confidence & benchmark schemas
│   │   └── engine/
│   │       ├── cache.py         # Semantic similarity early-exit cache
│   │       ├── complexity.py    # 6-dimension complexity, modality & risk estimator
│   │       ├── rag.py           # Hybrid BM25 + TF-IDF cosine RRF retriever
│   │       ├── tools.py         # Safe AST calculator, JSON validator, modality encoders
│   │       ├── planner.py       # LinUCB contextual bandit + SLA-constrained DAG planner
│   │       ├── providers.py     # Gemini / OpenAI / Groq / NeuroSim unified hub
│   │       ├── confidence.py    # Multi-signal calibrated confidence gate
│   │       ├── executor.py      # Runtime orchestrator with budget ledger & escalation
│   │       └── benchmark.py     # 16-case NeuroRoute vs Fixed-Pipeline benchmark
│   └── tests/
│       └── test_neuroroute.py   # Pytest verification suite
├── frontend/                    # Next.js + Tailwind live DAG & Pareto dashboard
└── docs/
    └── HACKATHON_PITCH_DECK.md  # Slide-by-slide PPT guide + 3-minute live demo script
```

---

## Quickstart

### 1. Start the FastAPI Backend

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

Run tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### 2. Start the Next.js Frontend

```powershell
cd frontend
npm.cmd install --no-audit --no-fund
npm.cmd run dev
```

*(Note: On Windows PowerShell with restricted script policy, use `npm.cmd` instead of `npm`. To restrict CORS or configure live keys, copy `backend\.env.example` to `backend\.env`.)*

Open **http://localhost:3000** in your browser.

---

## Cloud Deployment (Render + Vercel)

1. **Backend on Render**: Create a **Blueprint** or **Web Service** from this GitHub repo (`render.yaml` + `backend/Dockerfile` are included, with `/api/health` health check and `ALLOWED_ORIGIN_REGEX=^https://.*\.vercel\.app$`).
2. **Frontend on Vercel**: Import this GitHub repo on Vercel with **Root Directory** set to `frontend`, and set environment variable `NEXT_PUBLIC_API_URL` to your Render backend URL (e.g., `https://neuroroute-api.onrender.com`).

---

## API Endpoints

- `GET /api/health` — Service & available LLM provider status
- `GET /api/presets` — 7 curated hackathon demo scenarios
- `POST /api/infer` — Compile DAG, execute with budget ledger & return full trace
- `POST /api/infer/stream` — Server-Sent Events (SSE) step-by-step execution stream
- `POST /api/feedback` — Submit `positive` / `negative` feedback to train the LinUCB bandit
- `GET /api/telemetry` — Live session savings, strategy mix, and bandit weights
- `GET /api/benchmark` — Run the 16-case Fixed-Pipeline vs NeuroRoute comparison
