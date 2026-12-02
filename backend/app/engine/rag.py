from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class KnowledgeDoc:
    doc_id: str
    domain: str
    title: str
    content: str


BUILTIN_KB: list[KnowledgeDoc] = [
    KnowledgeDoc(
        doc_id="KB-AI-01",
        domain="architecture",
        title="NeuroRoute Adaptive Inference & Speculative Escalation",
        content=(
            "NeuroRoute replaces static single-model inference with a dynamic DAG compiled per query. "
            "A Complexity Estimator scores reasoning depth, retrieval need, modality, tool requirement, and compliance risk. "
            "Low-complexity prompts run on a 4B Small Language Model (~110ms), while grounded knowledge queries trigger Hybrid BM25+Vector RAG "
            "before invoking a 32B mid-tier reasoner (~580ms). High-risk queries engage a cross-model verifier to prevent hallucinations."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-AI-02",
        domain="optimization",
        title="Pareto SLA Constrained Routing & Contextual Bandits",
        content=(
            "Constrained routing optimizes answer quality minus Lagrangian penalties for latency, USD cost, and energy mWh. "
            "An online LinUCB contextual bandit updates tier selection weights whenever verification fails or user feedback arrives, "
            "reducing unnecessary escalations over time while honoring hard max_latency_ms and max_cost_usd SLA caps."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-AI-03",
        domain="ml-systems",
        title="KV-Cache Compression & Speculative Decoding",
        content=(
            "Speculative decoding pairs a fast draft SLM with a larger target verifier model to generate multiple tokens per forward pass, "
            "achieving 2.1x-2.8x throughput speedups without altering output distribution. Combined with semantic prefix caching, "
            "repetitive enterprise queries terminate in under 5ms at zero GPU compute cost."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-MED-01",
        domain="medical",
        title="Clinical AI Safety & Dosage Verification Protocol",
        content=(
            "Healthcare AI responses involving medication dosage, chest pain triage, or symptom diagnosis are classified High-Risk. "
            "Clinical guidelines require retrieval-augmented grounding, explicit uncertainty disclosure, emergency red-flag escalation "
            "(e.g., acute chest pain with diaphoresis requires immediate emergency care), and cross-model verification rather than autonomous prescription."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-FIN-01",
        domain="finance",
        title="Financial Compliance, Fiduciary Risk & ROI Governance",
        content=(
            "Financial calculations such as compound ROI, tax exposure, or audit anomalies must combine deterministic arithmetic tools "
            "with regulatory context retrieval. Unverified generative arithmetic causes severe hallucination risk; therefore tool-output agreement "
            "must exceed 0.90 before passing confidence checks."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-SEC-01",
        domain="security",
        title="Zero-Trust LLM Guardrails & Prompt Injection Defense",
        content=(
            "Prompt injection attacks attempt to override system instructions, exfiltrate prompts, or bypass policy gates. "
            "A pre-execution Safety Gate isolates untrusted input, blocks instruction-override patterns, sanitizes tool parameters, "
            "and logs security telemetry without executing privileged downstream actions."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-LAW-01",
        domain="legal",
        title="GDPR Article 22 & Enterprise AI Auditability",
        content=(
            "Under GDPR Article 22 and EU AI Act transparency obligations, high-impact automated decisions require explainable routing traces, "
            "data minimization, PII protection, and human-oversight escalation hooks when model confidence falls below calibrated thresholds."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-MM-01",
        domain="multimodal",
        title="Vision-Language & Audio ASR Pipeline Routing",
        content=(
            "Multimodal requests containing screenshots, charts, medical scans, or voice recordings incur high token overhead if routed blindly "
            "to monolithic models. Dedicated Vision Encoders extract structured OCR/scene graphs and Audio ASR extracts timestamped transcripts "
            "before passing compact representations to the reasoning tier."
        ),
    ),
    KnowledgeDoc(
        doc_id="KB-SUS-01",
        domain="sustainability",
        title="Green AI Energy & Carbon Telemetry Standards",
        content=(
            "Large 70B+ frontier models consume roughly 1.2 to 2.5 mWh per standard query, roughly 12x-20x the energy of a 4B edge SLM (~0.08 mWh). "
            "Dynamic inference routing typically cuts total inference energy and CO2-equivalent emissions by 55% to 75% across mixed enterprise workloads."
        ),
    ),
]


class HybridRAGRetriever:
    """Hybrid BM25 + TF-IDF Cosine retriever with Reciprocal Rank Fusion."""

    def __init__(self) -> None:
        self.docs = list(BUILTIN_KB)

    def retrieve(self, query: str, extra_docs: list[str] | None = None, top_k: int = 3) -> list[dict]:
        corpus = list(self.docs)
        for idx, text in enumerate(extra_docs or []):
            if text.strip():
                corpus.append(
                    KnowledgeDoc(
                        doc_id=f"USER-CTX-{idx + 1}",
                        domain="user_context",
                        title=f"User Provided Context #{idx + 1}",
                        content=text.strip(),
                    )
                )

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        doc_tokens = [_tokenize(f"{d.title} {d.domain} {d.content}") for d in corpus]
        n_docs = len(corpus)
        avg_dl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

        # Document frequencies
        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for t in set(dt):
                df[t] += 1

        # BM25 scoring
        k1, b = 1.5, 0.75
        bm25_scores: list[float] = []
        for dt in doc_tokens:
            tf = Counter(dt)
            dl = len(dt)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
                score += idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))
            bm25_scores.append(score)

        # TF-IDF Cosine scoring
        q_tf = Counter(q_tokens)
        q_vec = {t: q_tf[t] * math.log(1.0 + n_docs / (1.0 + df[t])) for t in q_tf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))

        cos_scores: list[float] = []
        for dt in doc_tokens:
            tf = Counter(dt)
            d_vec = {t: tf[t] * math.log(1.0 + n_docs / (1.0 + df[t])) for t in tf}
            d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
            if q_norm == 0.0 or d_norm == 0.0:
                cos_scores.append(0.0)
            else:
                dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
                cos_scores.append(dot / (q_norm * d_norm))

        # Reciprocal Rank Fusion (RRF)
        bm25_order = sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)
        cos_order = sorted(range(n_docs), key=lambda i: cos_scores[i], reverse=True)
        bm25_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        cos_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(cos_order)}

        fused: list[tuple[int, float]] = []
        for i in range(n_docs):
            raw_signal = bm25_scores[i] + cos_scores[i]
            if raw_signal <= 0.0:
                continue
            rrf = (1.0 / (20 + bm25_rank[i])) + (1.0 / (20 + cos_rank[i]))
            # Prioritize user-provided context if relevant
            if corpus[i].domain == "user_context":
                rrf *= 1.25
            fused.append((i, rrf))

        fused.sort(key=lambda x: x[1], reverse=True)
        results: list[dict] = []
        for idx, score in fused[:top_k]:
            doc = corpus[idx]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "domain": doc.domain,
                    "title": doc.title,
                    "snippet": doc.content,
                    "bm25_score": round(bm25_scores[idx], 4),
                    "vector_cosine": round(cos_scores[idx], 4),
                    "rrf_score": round(score, 4),
                }
            )
        return results
